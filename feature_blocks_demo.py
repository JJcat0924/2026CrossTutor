"""Demo feature extraction blocks for CrossTutor.

This file intentionally contains only sketch-level implementations.
The purpose is to show how raw platform logs *could* be mapped to the
explicit / latent / affective views that the bandit core expects.

In a real deployment, these blocks should be replaced with data- and
platform-specific code. We deliberately avoid tying the code to any
particular dataset to keep the released implementation lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class GradeFeatureDemo:
    """Example encoder for explicit (performance) features.

    This demo simply aggregates per-item scores into a fixed-length
    vector [mean, std, min, max].  In practice, one may include richer
    statistics such as moving averages across units, difficulty-aware
    normalization, etc.
    """

    def encode(self, scores: List[float]) -> np.ndarray:
        arr = np.asarray(scores, dtype=float) if scores else np.zeros(1)
        return np.array([
            float(arr.mean()),
            float(arr.std()),
            float(arr.min()),
            float(arr.max()),
        ], dtype=float)


@dataclass
class SequenceFeatureDemo:
    """Example encoder for latent behavioral sequences.

    Here we assume a sequence of interaction events (e.g., dwell time,
    revisit counts). The demo aggregates simple statistics; in a real
    system one might use an RNN/Transformer or handcrafted patterns.
    """

    def encode(self, events: List[Dict]) -> np.ndarray:
        if not events:
            return np.zeros(4, dtype=float)
        dwells = np.array([e.get("dwell", 0.0) for e in events], dtype=float)
        revisits = np.array([e.get("revisit", 0.0) for e in events], dtype=float)
        return np.array([
            float(dwells.mean()),
            float(dwells.std()),
            float(revisits.mean()),
            float(revisits.std()),
        ], dtype=float)


@dataclass
class AffectiveFeatureDemo:
    """Example encoder for affective / interaction features.

    We illustrate a very simple scheme: given token-level or turn-level
    emotion scores (e.g., from an external model), we collapse them to
    [mean, std] for valence and arousal. Users are expected to plug in
    their own affect/emotion recognizers.
    """

    def encode(self, emotion_scores: List[Dict]) -> np.ndarray:
        if not emotion_scores:
            return np.zeros(4, dtype=float)
        val = np.array([e.get("valence", 0.0) for e in emotion_scores], dtype=float)
        aro = np.array([e.get("arousal", 0.0) for e in emotion_scores], dtype=float)
        return np.array([
            float(val.mean()),
            float(val.std()),
            float(aro.mean()),
            float(aro.std()),
        ], dtype=float)


__all__ = [
    "GradeFeatureDemo",
    "SequenceFeatureDemo",
    "AffectiveFeatureDemo",
]
