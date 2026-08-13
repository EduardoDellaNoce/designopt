"""Tutorial 01: create a vectorized bottom-up system mapping.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from designopt.core import CallableMapping

FloatArray = NDArray[np.float64]


def euclidean_distance(designs: FloatArray, target: FloatArray) -> FloatArray:
    """Return one distance measure for every design row."""
    return np.linalg.norm(designs - target, axis=1, keepdims=True)


def run() -> FloatArray:
    """Evaluate three designs through the standard mapping contract."""
    mapping = CallableMapping(
        euclidean_distance,
        np.array([1.0, 1.0, 1.0]),
        parameter_mode="single",
    )
    result = mapping.response(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]]))
    assert result.performance is not None
    return result.performance


if __name__ == "__main__":
    print(run())
