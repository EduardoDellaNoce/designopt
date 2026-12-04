# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate user functions with one design sample per array row.

The user function is a callback: the evaluator calls it on behalf of the caller. Vectorized
evaluation calls it once with the complete sample matrix. Per-row evaluation calls it once per
row, optionally through an executor. The evaluator checks the row count and the finite values of
the output, so that each output row stays paired with its input sample.

The rows of a batch are independent, so an executor can evaluate them at the same time. The gain
depends on where the function spends its time. Python threads share one global interpreter lock
(GIL), so a thread pool helps only a function that waits for an external program or runs library
code that releases the lock, such as large NumPy operations. A process pool also runs pure Python
code in parallel. It must send each row and result between processes, so the function must be
picklable and expensive enough to repay that transfer. An executor gives the same values as the
serial loop only for a deterministic function that keeps no state between calls and is safe to
call from several threads or processes.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array, as_integer_array, as_samples


def evaluate_samples(
    function: Callable[[FloatArray], object],
    samples: ArrayLike,
    *,
    vectorized: bool = True,
    output_shape: tuple[int, ...] | None = None,
    executor: Executor | None = None,
) -> FloatArray:
    """Evaluate a function with the full sample matrix or separately with each sample.

    The module docstring explains when an executor helps.

    Parameters
    ----------
    function : callable
        Accepts the complete sample matrix when ``vectorized`` is True, or one one-dimensional
        sample at a time.
    samples : array_like
        Design points with shape ``(n_samples, n_dimensions)``. A one-dimensional value is one
        sample.
    vectorized : bool, default=True
        True calls ``function`` once with all samples. False calls it once per row.
    output_shape : tuple of int, optional
        Declared trailing output dimensions. An empty tuple declares a scalar output, stored as one
        column. Required for an empty per-row batch, because no call reveals the output dimensions.
    executor : concurrent.futures.Executor, optional
        Pool that runs the per-row calls when ``vectorized`` is False. None calls the function
        once per row, in row order, on the calling thread. The caller creates, sizes, and shuts
        down the pool. Vectorized evaluation ignores it.

    Returns
    -------
    numpy.ndarray
        Finite float64 values with shape ``(n_samples, n_outputs)``, or with the further trailing
        dimensions that the function returns. The rows follow the sample order. A
        one-dimensional result becomes one column for several samples and one row for one sample.
        A scalar result is valid only for one sample.

    Raises
    ------
    ValueError
        The samples are invalid, the function returns another number of rows, a returned value is
        NaN or infinite, the output does not match ``output_shape``, or an empty per-row batch has
        no ``output_shape``. With an executor, other rows can already have run when a call fails.
        The error of the first failing row, in row order, is raised.
    TypeError
        ``function`` is not callable, ``vectorized`` is not a bool, or ``executor`` is not an
        executor.

    Examples
    --------
    A mapping can evaluate a per-row ``model`` with a pool through a partial function. The
    ``pool`` name is a :class:`concurrent.futures.ThreadPoolExecutor` that the caller owns::

        system_function = functools.partial(
            evaluate_samples, model, vectorized=False, executor=pool
        )
        mapping = CallableMapping(system_function)
    """

    if not callable(function):
        raise TypeError("function must be callable")
    if not isinstance(vectorized, bool):
        raise TypeError("vectorized must be boolean")
    if executor is not None and not isinstance(executor, Executor):
        raise TypeError("executor must be a concurrent.futures.Executor or None")
    declared_shape: tuple[int, ...] | None = None
    if output_shape is not None:
        dimensions = as_integer_array(output_shape, name="output_shape", ndim=1, minimum=0)
        declared_shape = tuple(int(value) for value in dimensions) or (1,)
    points = as_samples(np.atleast_2d(np.asarray(samples)), name="samples")
    if not vectorized and points.shape[0] == 0:
        if declared_shape is None:
            raise ValueError("output_shape is required for an empty per-row batch")
        return np.empty((0, *declared_shape), dtype=np.float64)
    if vectorized:
        values = as_float_array(function(points), name="function output")
    elif executor is None:
        values = as_float_array([function(point) for point in points], name="function output")
    else:
        # Executor.map submits every row and returns the results in row order.
        values = as_float_array(list(executor.map(function, points)), name="function output")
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
    if declared_shape is not None and values.shape[1:] != declared_shape:
        raise ValueError("function output does not match output_shape")
    if np.any(~np.isfinite(values)):
        raise ValueError("function returned non-finite values")
    return np.asarray(values, dtype=np.float64)


__all__ = ["evaluate_samples"]
