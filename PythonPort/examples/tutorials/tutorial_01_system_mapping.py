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
    """Compute each sample's Euclidean distance from a target point.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, n_variables)
        Sample-major design matrix.
    target : ndarray of shape (n_variables,)
        Reference coordinates broadcast across every design row.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        One L2 distance per design. The retained singleton column satisfies the
        bottom-up mapping protocol for one performance measure.
    """
    return np.linalg.norm(designs - target, axis=1, keepdims=True)


def run() -> FloatArray:
    """Evaluate three designs through the standard mapping contract.

    Returns
    -------
    ndarray of shape (3, 1)
        Distance of each demonstration design from ``[1, 1, 1]``. The middle
        design is the target and therefore has zero distance.

    Notes
    -----
    ``parameter_mode="single"`` passes one shared target vector to the
    vectorized mapping function, rather than one parameter row per sample.
    """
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
