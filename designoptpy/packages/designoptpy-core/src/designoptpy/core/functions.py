# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate user functions with one design sample per array row.

The module calls a function with the complete sample matrix or separately with each row. It
validates returned row counts and finite values, so outputs remain paired with their input
samples.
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
    """Evaluate a function with the full design matrix or separately with each sample.

    The function adjusts output shapes, so each result row remains paired with its input
    design. Calling the function once with all rows is vectorized evaluation; per-row
    evaluation calls it separately. This interface does not require any particular
    implementation inside the supplied function.

    The supplied function is a callback: this evaluator invokes it on the caller's behalf.
    Promoting a response vector to a column adds an axis of length one, called a singleton
    dimension. That axis keeps the output shape consistent with matrix-valued responses.

    Parameters
    ----------
    function : callable
        Function or object callable with parentheses. It accepts the complete sample matrix
        when ``vectorized`` is true or one one-dimensional sample at a time.
    samples : array_like
        Design points with shape ``(n_samples, n_dimensions)``. A one-dimensional value is
        interpreted as one sample.
    vectorized : bool, default=True
        Whether to call ``function`` once with all samples. If false, the function is called
        once per row.
    output_shape : tuple of int, optional
        Declared trailing output dimensions. An empty tuple declares a scalar output, stored
        as one column. Required for an empty per-row batch. Without evaluations, the
        function cannot discover the output dimensions.
    executor : concurrent.futures.Executor, optional
        Pool that runs the per-row calls when ``vectorized`` is false. ``None`` (the default)
        calls the function once per row, in row order, on the calling thread. With an
        executor, ``executor.map(function, rows)`` runs the calls concurrently and returns
        the results in row order. The caller creates, sizes, and shuts down the pool.
        Vectorized evaluation ignores this argument, because it makes only one call.

    Returns
    -------
    numpy.ndarray
        Finite floating-point values with shape ``(n_samples, n_outputs)`` (or additional
        trailing output dimensions returned by the function). For multiple samples, a
        one-dimensional result becomes one column. For one sample, it becomes one row.

    Raises
    ------
    ValueError
        If the samples are invalid, or the function returns a mismatched number of rows. Also
        if any returned value is nonfinite (NaN or infinite). Also if an empty per-row batch
        has no declared output dimensions.
    TypeError
        If the function is not callable, vectorized is not Boolean, or executor is not an
        executor.

    Notes
    -----
    A scalar result is accepted only when exactly one sample is evaluated.
    Output reshaping preserves the sample axis. For one sample, a response vector contains
    that sample's outputs; for multiple samples, each vector entry belongs to one sample.

    The rows of a batch are independent, so an executor can evaluate them at the same time.
    The gain depends on where the function spends its time. Python threads share one global
    interpreter lock (GIL), so a thread pool helps only a function that waits for an external
    program or runs library code that releases the lock, such as large NumPy operations. A
    process pool also runs pure Python code in parallel, but it must send each row and result
    between processes, so the function must be picklable and expensive enough to repay that
    transfer. An executor gives the same values as the serial loop only for a deterministic
    function that keeps no state between calls and is safe to call from several threads or
    processes. When a call raises an error, other rows can already have run, and the error
    of the first failing row in row order is raised.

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
