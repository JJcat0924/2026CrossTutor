# CrossTutor Bandit Code

This repository provides a small codebase for a contextual bandit policy
used in a tutoring setting. The code focuses on the bandit components
(state encoding, course features, reward and exploration) and is intended
to be integrated into larger training / evaluation pipelines.

## Contents

- `TutorBandit.py` – core bandit policy and related configuration classes
- `feature_blocks_demo.py` – simple demo encoders for learner-side
  features
- `course_config_demo.py` – simple demo utilities for course-side
  features

Users are expected to adapt the demo blocks to their own data and
infrastructure.
