# CrossTutor Bandit Skeleton

This repository contains a lightweight, anonymized implementation of the
contextual bandit core used in our cross-scenario tutoring framework.

The goal is **not** to provide a full, end-to-end system, but rather a
compact reference skeleton that illustrates how a neural contextual bandit
can be combined with higher-level components such as learner state encoders
and course-aware modules.

## Overview

The main ingredients are:

- `TutorBandit.py` – core bandit policy with pluggable submodules
  - three-view state encoder with time-dependent fusion
  - generic course feature encoder and course-adaptive prediction head
  - hierarchical confidence aggregation (global / course / individual)
  - configurable reward aggregation and state-dependent exploration
- `feature_blocks_demo.py` – **demo-only** feature extraction blocks
  - simple examples of how raw scores / sequences / affective signals
    could be mapped to numeric vectors
- `course_config_demo.py` – **demo-only** course configuration helpers
  - example mapping from discipline / mode / difficulty to a feature
    vector

The concrete choices used in our experiments (e.g., the exact feature
engineering pipeline and logging schema) depend on platform-specific
constraints and are intentionally *not* hard-coded here.  Researchers can
plug their own data sources into the same interfaces.

## Files

- `TutorBandit.py`
  - `LearnerRawState` – container for three-view learner state and
    auxiliary signals (e.g., cognitive load, motivation)
  - `ThreeDLearnerModel` – maps raw learner views to a fused state vector
  - `CourseMeta` / `CourseFeatureEncoder` – thin wrappers around
    course-level feature vectors
  - `CourseAdaptiveNetwork` – neural prediction head whose depth/width
    depends on the course type
  - `HierarchicalConfidence` – aggregates confidence scores over global,
    course and individual levels
  - `RewardConfig` / `multi_objective_reward` – configurable scalar
    reward composer
  - `ExplorationConfig` / `personalized_confidence_scale` – configurable
    state-dependent exploration scaler
  - `TutorBandit` – high-level policy exposing `select_action` and
    `update` methods

- `feature_blocks_demo.py`
  - `GradeFeatureDemo` – example encoder for explicit performance signals
  - `SequenceFeatureDemo` – example encoder for behavioral sequences
  - `AffectiveFeatureDemo` – example encoder for affective / interaction
    cues

- `course_config_demo.py`
  - `CourseMetaLite` – minimal course description
  - `CourseVectorDemo` – example mapping from meta-data to a numeric
    feature vector

## Usage Notes

1. **Feature extraction is application-specific.**  The demo encoders in
   `feature_blocks_demo.py` are intentionally simple; users are expected
   to replace them with their own pipelines based on available logs.

2. **Course encoding is modular.**  `CourseFeatureEncoder` in
   `TutorBandit.py` expects a numeric vector.  `course_config_demo.py`
   shows one way of constructing such a vector; other encodings can be
   used without changing the bandit core.

3. **Reward and exploration are configurable.**  `RewardConfig` and
   `ExplorationConfig` allow adjusting the relative importance of
   different reward components and state-dependent exploration factors
   without changing `TutorBandit`'s interface.

4. **Integration with existing pipelines.**  In practice, one typically
   wraps `TutorBandit` inside a data loader / training loop that
   constructs `LearnerRawState` instances from raw logs and calls
   `select_action` / `update` at each interaction step.

This structure is designed to be easy to extend while keeping the core
bandit logic compact and self-contained.
