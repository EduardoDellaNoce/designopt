"""Utilities for evaluating user callables over sample-major arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from designopt.core._arrays import FloatArray, as_samples


def evaluate_samples(
    function: Callable[[FloatArray], object],
    samples: object,
    *,
    vectorized: bool = True,
) -> FloatArray:
    """Evaluate a vectorized or single-sample callable and return sample-major values."""

    points = as_samples(samples, name="samples")
    if vectorized:
        values = np.asarray(function(points), dtype=np.float64)
    else:
        values = np.asarray([function(point) for point in points], dtype=np.float64)
    if values.ndim == 0:
        if points.shape[0] != 1:
            raise ValueError("a scalar result is valid only for one input sample")
        values = values.reshape(1, 1)
    elif values.ndim == 1:
        if values.size != points.shape[0]:
            raise ValueError("function must return one row per input sample")
        values = values[:, None]
    elif values.shape[0] != points.shape[0]:
        raise ValueError("function must return one row per input sample")
    if np.any(~np.isfinite(values)):
        raise ValueError("function returned non-finite values")
    return np.asarray(values, dtype=np.float64)


__all__ = ["evaluate_samples"]
