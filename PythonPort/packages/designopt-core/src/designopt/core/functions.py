"""Utilities for evaluating user callables over sample-major arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from designopt.core.arrays import FloatArray, as_float_array, as_samples


def evaluate_samples(
    function: Callable[[FloatArray], object],
    samples: object,
    *,
    vectorized: bool = True,
) -> FloatArray:
    """Evaluate a callable for a collection of design samples.

    Parameters
    ----------
    function : callable
        Function that accepts either the complete sample matrix when
        ``vectorized`` is true or one one-dimensional sample at a time.
    samples : array_like
        Design points with shape ``(n_samples, n_dimensions)``. A
        one-dimensional value is interpreted as one sample.
    vectorized : bool, default=True
        Whether to call ``function`` once with all samples. If false, the
        function is called once per row.

    Returns
    -------
    numpy.ndarray
        Finite floating-point values with shape ``(n_samples, n_outputs)``
        (or additional trailing output dimensions returned by a vectorized
        function). A one-dimensional result is promoted to a single column.

    Raises
    ------
    ValueError
        If the samples are invalid, the function returns a mismatched number
        of rows, or any returned value is non-finite.

    Notes
    -----
    A scalar result is accepted only when exactly one sample is evaluated.
    """

    points = as_samples(np.atleast_2d(np.asarray(samples)), name="samples")
    if vectorized:
        values = as_float_array(function(points), name="function output")
    else:
        values = as_float_array([function(point) for point in points], name="function output")
    if values.ndim == 0:
        if points.shape[0] != 1:
            raise ValueError("a scalar result is valid only for one input sample")
        values = values.reshape(1, 1)
    elif values.ndim == 1:
        if points.shape[0] == 1:
            values = values.reshape(1, -1)
        elif values.size != points.shape[0]:
            raise ValueError("function must return one row per input sample")
        else:
            values = values[:, None]
    elif values.shape[0] != points.shape[0]:
        raise ValueError("function must return one row per input sample")
    if np.any(~np.isfinite(values)):
        raise ValueError("function returned non-finite values")
    return np.asarray(values, dtype=np.float64)


__all__ = ["evaluate_samples"]
