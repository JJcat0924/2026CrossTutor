"""Core bandit components for a contextual tutoring agent.

This module contains a compact implementation of a neural contextual bandit
policy with several extension points (state encoding, course encoding,
confidence aggregation and reward composition).  The exact feature
extraction and logging choices are left to the user; see the demo modules
`feature_blocks_demo.py` and `course_config_demo.py` for example usage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------------------------------------------------------
# 3-D learner modeling
# ---------------------------------------------------------------------------


@dataclass
class LearnerRawState:
    """Raw signals for 3-D learner modeling.

    Attributes
    ----------
    x_grade : np.ndarray
        Explicit performance signals (e.g., normalized quiz scores).
    x_seq : np.ndarray
        Latent behavioral sequence features (e.g., dwell time, rewatch counts).
    x_interact : np.ndarray
        Affective / interaction features (e.g., engagement, frustration).
    load : float
        Estimated cognitive load at current step (for personalized exploration).
    load_max : float
        Maximum reference cognitive load used for normalization.
    motivation : float
        Estimated motivation level.
    motivation_threshold : float
        Reference threshold for low motivation.
    grades_history : List[float]
        Historical grade / reward sequence used to compute variability.
    """

    x_grade: np.ndarray
    x_seq: np.ndarray
    x_interact: np.ndarray
    load: float = 0.0
    load_max: float = 1.0
    motivation: float = 1.0
    motivation_threshold: float = 1.0
    grades_history: Optional[List[float]] = None


class ThreeDLearnerModel:
    """Three-view state encoder with time-dependent fusion weights."""

    def __init__(self, T: float = 100.0):
        self.T = T

    def _phi_dom(self, x_grade: np.ndarray) -> np.ndarray:
        # In the paper this could be a small network; here we keep it identity.
        return np.asarray(x_grade, dtype=float)

    def _phi_lat(self, x_seq: np.ndarray) -> np.ndarray:
        return np.asarray(x_seq, dtype=float)

    def _phi_emo(self, x_interact: np.ndarray) -> np.ndarray:
        return np.asarray(x_interact, dtype=float)

    def _fusion_weights(self, t: int) -> Tuple[float, float, float]:
        # t is current learning step, T is horizon / scale.
        x = float(t) / max(self.T, 1e-6)
        w1 = 0.5 - 0.2 * math.tanh(x)
        w2 = 0.3 + 0.1 * math.tanh(x)
        w3 = 0.2 + 0.1 * math.tanh(x)
        return w1, w2, w3

    def forward(self, state: LearnerRawState, t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (f_dom, f_lat, f_emo, f_base)."""
        f_dom = self._phi_dom(state.x_grade)
        f_lat = self._phi_lat(state.x_seq)
        f_emo = self._phi_emo(state.x_interact)
        w1, w2, w3 = self._fusion_weights(t)
        # Align dimensions by simple broadcasting; assume all vectors are 1D.
        f_base = w1 * f_dom + w2 * f_lat + w3 * f_emo
        return f_dom, f_lat, f_emo, f_base


# ---------------------------------------------------------------------------
# Course feature encoding
# ---------------------------------------------------------------------------


@dataclass
class CourseMeta:
    """Lightweight container for course-level information."""

    course_type: str  # e.g., 'STEM', 'Arts', 'Mixed'
    feature_vector: np.ndarray


class CourseFeatureEncoder:
    """Generic encoder interface for course features.

    Actual encoding logic (e.g., mapping meta-data to vectors) is expected to
    be implemented externally; see `course_config_demo.py` for a minimal
    example.
    """

    def encode(self, meta: CourseMeta) -> np.ndarray:
        return np.asarray(meta.feature_vector, dtype=float)


# ---------------------------------------------------------------------------
# Course-adaptive network architectures
# ---------------------------------------------------------------------------


class CourseAdaptiveNetwork(nn.Module):
    """Neural reward predictor with course-dependent architecture."""

    def __init__(self, input_dim: int, n_arms: int, course_type: str):
        super().__init__()
        self.n_arms = n_arms
        self.course_type = course_type.lower()

        if self.course_type == 'stem':
            hidden_sizes = [64, 64, 64, 64]
            self.loss_fn = nn.HuberLoss()
        elif self.course_type == 'arts':
            hidden_sizes = [96, 96]
            self.loss_fn = nn.MSELoss()
        else:  # mixed / practical
            hidden_sizes = [80, 80, 80]
            self.loss_fn = nn.MSELoss()

        layers: List[nn.Module] = []
        last_dim = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        layers.append(nn.Linear(last_dim, n_arms))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Hierarchical confidence sharing (global / course / individual)
# ---------------------------------------------------------------------------


class HierarchicalConfidence:
    """Aggregate confidence signals over multiple levels (global / course / individual)."""

    def __init__(self, n_arms: int, alpha: float = 0.01):
        self.n_arms = n_arms
        self.alpha = alpha
        self.lambda_g = 1.0
        self.lambda_c = np.ones(n_arms, dtype=float)
        self.lambda_i = np.ones(n_arms, dtype=float)

    def weights(self, t: int) -> Tuple[float, float, float]:
        w_g = 0.3 * math.exp(-self.alpha * float(t))
        w_c = 0.3
        w_i = 1.0 - w_g - w_c
        return w_g, w_c, w_i

    def combined(self, t: int) -> np.ndarray:
        w_g, w_c, w_i = self.weights(t)
        return w_g * self.lambda_g + w_c * self.lambda_c + w_i * self.lambda_i

    def update(self, arm: int, reward: float):
        """Simple exponential moving-average style update.

        The paper leaves the exact update rule open; here we use a light-weight
        EMA to keep lambda values in a reasonable range.
        """
        beta = 0.1
        self.lambda_g = (1 - beta) * self.lambda_g + beta * reward
        self.lambda_c[arm] = (1 - beta) * self.lambda_c[arm] + beta * reward
        self.lambda_i[arm] = (1 - beta) * self.lambda_i[arm] + beta * reward


# ---------------------------------------------------------------------------
# Reward design and personalized exploration
# ---------------------------------------------------------------------------


class RewardConfig:
    """Configuration for scalar reward aggregation.

    The actual weights and penalty terms can be adjusted without touching the
    bandit core.  This is a light-weight parametrization of the reward space.
    """

    def __init__(
        self,
        w_eng: float = 1.0,
        w_grade: float = 1.0,
        w_exp: float = 1.0,
        lambda_load: float = 1.0,
        lambda_motiv: float = 1.0,
    ) -> None:
        self.w_eng = w_eng
        self.w_grade = w_grade
        self.w_exp = w_exp
        self.lambda_load = lambda_load
        self.lambda_motiv = lambda_motiv


def multi_objective_reward(
    f_dom: np.ndarray,
    f_lat: np.ndarray,
    f_emo: np.ndarray,
    cfg: RewardConfig,
    cognitive_load: float = 0.0,
    load_threshold: float = 1.0,
    motivation: float = 1.0,
    motivation_threshold: float = 0.0,
) -> float:
    """Aggregate multiple reward components into a single scalar."""
    # For simplicity, use mean over feature dimensions.
    f_dom_scalar = float(np.mean(f_dom)) if f_dom.size > 0 else 0.0
    f_lat_scalar = float(np.mean(f_lat)) if f_lat.size > 0 else 0.0
    f_emo_scalar = float(np.mean(f_emo)) if f_emo.size > 0 else 0.0

    base = (
        cfg.w_eng * f_emo_scalar
        + cfg.w_grade * f_dom_scalar
        + cfg.w_exp * f_lat_scalar
    )

    penalty = 0.0
    if cognitive_load > load_threshold:
        penalty += cfg.lambda_load
    if motivation < motivation_threshold:
        penalty += cfg.lambda_motiv

    return base - penalty


class ExplorationConfig:
    """Configuration for state-dependent exploration scaling."""

    def __init__(self, w_load: float = 0.3, w_motiv: float = 0.2, w_var: float = 0.3) -> None:
        self.w_load = w_load
        self.w_motiv = w_motiv
        self.w_var = w_var


def personalized_confidence_scale(state: LearnerRawState, cfg: ExplorationConfig) -> float:
    """Compute an exploration scaling factor based on learner state."""
    load = state.load
    load_max = max(state.load_max, 1e-6)
    motiv = state.motivation
    theta_motiv = max(state.motivation_threshold, 1e-6)
    grades = np.asarray(state.grades_history or [0.0], dtype=float)

    term_load = 1.0 - cfg.w_load * (load / load_max)
    term_motiv = 1.0 + cfg.w_motiv * (theta_motiv - motiv) / theta_motiv
    term_var = 1.0 + cfg.w_var * float(np.std(grades))
    return term_load * term_motiv * term_var


# ---------------------------------------------------------------------------
# TutorBandit main class
# ---------------------------------------------------------------------------


class TutorBandit:
    """Neural contextual bandit policy with pluggable components."""

    def __init__(
        self,
        n_arms: int,
        course_meta: CourseMeta,
        learner_model: Optional[ThreeDLearnerModel] = None,
        alpha_ucb: float = 1.0,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ) -> None:
        self.n_arms = n_arms
        self.course_meta = course_meta
        self.alpha_ucb = alpha_ucb
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.course_encoder = CourseFeatureEncoder()
        self.learner_model = learner_model or ThreeDLearnerModel()
        self.reward_cfg = RewardConfig()
        self.explore_cfg = ExplorationConfig()

        # Learner feature dimensionality is inferred lazily at first call
        # to `build_enhanced_context`.
        self._input_dim: Optional[int] = None
        self.network: Optional[CourseAdaptiveNetwork] = None
        self.optimizer: Optional[optim.Optimizer] = None

        self.hier_conf = HierarchicalConfidence(n_arms=n_arms)
        self.t = 0
        self.arm_counts = np.zeros(n_arms, dtype=float)

    # ----------------------- context construction -----------------------

    def build_enhanced_context(self, learner_state: LearnerRawState, t: int) -> np.ndarray:
        f_dom, f_lat, f_emo, f_base = self.learner_model.forward(learner_state, t)
        f_course = self.course_encoder.encode(self.course_meta)
        x_enh = np.concatenate([f_base, f_course], axis=0)

        # Lazy initialization of network once input dim is known.
        if self._input_dim is None:
            self._input_dim = x_enh.shape[0]
            self._init_network()
        return x_enh

    def _init_network(self) -> None:
        assert self._input_dim is not None
        self.network = CourseAdaptiveNetwork(
            input_dim=self._input_dim, n_arms=self.n_arms, course_type=self.course_meta.course_type
        ).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=1e-3)

    # ---------------------------- API ---------------------------------

    def select_action(self, learner_state: LearnerRawState, t: Optional[int] = None) -> int:
        """Select an arm using NeuralUCB + hierarchical / personalized exploration.

        Parameters
        ----------
        learner_state : LearnerRawState
            Current learner signals.
        t : int, optional
            Current interaction step. If None, internal counter is used.
        """
        if t is None:
            t = self.t

        x_enh = self.build_enhanced_context(learner_state, t)
        x_tensor = torch.as_tensor(x_enh, dtype=torch.float32, device=self.device).unsqueeze(0)

        assert self.network is not None
        with torch.no_grad():
            preds = self.network(x_tensor).cpu().numpy().flatten()

        bonus_ucb = self.alpha_ucb * np.sqrt(np.log(t + 1.0 + 1e-6) / (self.arm_counts + 1.0))
        lambda_a = self.hier_conf.combined(t)
        eta = personalized_confidence_scale(learner_state, self.explore_cfg)
        scores = preds + eta * lambda_a * bonus_ucb
        arm = int(np.argmax(scores))
        return arm

    def update(
        self,
        learner_state: LearnerRawState,
        chosen_arm: int,
        reward_components: Tuple[float, float, float],
        t: Optional[int] = None,
        n_epochs: int = 5,
    ) -> float:
        """Update network and confidence statistics with a single transition.

        Parameters
        ----------
        learner_state : LearnerRawState
            Current learner raw state.
        chosen_arm : int
            Index of the selected arm.
        reward_components : (R_eng, R_grade, R_exp)
            Components used in the multi-objective reward.
        t : int, optional
            Current time step (if None, internal counter is used).
        n_epochs : int
            Number of gradient steps for this update.

        Returns
        -------
        float
            Scalar reward used for bandit learning.
        """
        if t is None:
            t = self.t

        f_dom, f_lat, f_emo, f_base = self.learner_model.forward(learner_state, t)
        R_eng, R_grade, R_exp = reward_components

        # Pass reward components via configuration object rather than explicit
        # coefficients, to keep the bandit interface lightweight.
        self.reward_cfg.w_eng = R_eng
        self.reward_cfg.w_grade = R_grade
        self.reward_cfg.w_exp = R_exp

        r = multi_objective_reward(
            f_dom,
            f_lat,
            f_emo,
            cfg=self.reward_cfg,
            cognitive_load=learner_state.load,
            load_threshold=learner_state.load_max,
            motivation=learner_state.motivation,
            motivation_threshold=learner_state.motivation_threshold,
        )

        x_enh = self.build_enhanced_context(learner_state, t)
        x_tensor = torch.as_tensor(x_enh, dtype=torch.float32, device=self.device).unsqueeze(0)
        y_tensor = torch.as_tensor([r], dtype=torch.float32, device=self.device)

        assert self.network is not None and self.optimizer is not None
        self.network.train()
        for _ in range(n_epochs):
            preds = self.network(x_tensor)
            pred_reward = preds[:, chosen_arm]
            loss = self.network.loss_fn(pred_reward, y_tensor)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Update counts and confidence statistics
        self.arm_counts[chosen_arm] += 1
        self.hier_conf.update(chosen_arm, r)
        self.t += 1
        return r


__all__ = [
    "LearnerRawState",
    "ThreeDLearnerModel",
    "CourseMeta",
    "CourseFeatureEncoder",
    "CourseAdaptiveNetwork",
    "HierarchicalConfidence",
    "RewardConfig",
    "ExplorationConfig",
    "TutorBandit",
]
