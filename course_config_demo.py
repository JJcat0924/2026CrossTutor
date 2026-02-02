"""Demo course configuration and encoding helpers for CrossTutor.

This file contains minimal stand-in code for mapping course meta-data
(e.g., discipline category, teaching mode, difficulty level) to numeric
feature vectors.  The concrete choices used in our experiments depend on
platform-specific fields and are not hard-coded here.

Researchers who wish to adapt CrossTutor to their own datasets can
follow these examples and customize the mapping as needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


DISCIPLINE_INDEX = {
    "stem": 0,
    "arts": 1,
    "mixed": 2,
}

MODE_INDEX = {
    "video": 0,
    "quiz": 1,
    "discussion": 2,
}


@dataclass
class CourseMetaLite:
    """Lightweight course description used by the demo encoder.

    All fields are optional and may be extended by users as needed.
    """

    discipline: str
    mode: str
    difficulty: float = 0.5  # normalized to [0,1]


class CourseVectorDemo:
    """Example mapping from CourseMetaLite to a small numeric vector.

    - Discipline is mapped to a 3-dim one-hot vector.
    - Mode is mapped to a 3-dim one-hot vector.
    - Difficulty is appended as a scalar.

    In the paper, these features correspond to the "course-aware" context
    dimensions; here we only provide a generic illustration.
    """

    def __call__(self, meta: CourseMetaLite) -> np.ndarray:
        disc = np.zeros(len(DISCIPLINE_INDEX), dtype=float)
        mode = np.zeros(len(MODE_INDEX), dtype=float)
        di = DISCIPLINE_INDEX.get(meta.discipline.lower(), 0)
        mi = MODE_INDEX.get(meta.mode.lower(), 0)
        disc[di] = 1.0
        mode[mi] = 1.0
        return np.concatenate([disc, mode, np.array([meta.difficulty], dtype=float)], axis=0)


__all__ = [
    "CourseMetaLite",
    "CourseVectorDemo",
]
