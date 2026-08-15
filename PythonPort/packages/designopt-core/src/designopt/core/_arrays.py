"""Shared array validation helpers for DesignOpt.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type IntArray = NDArray[np.int64]


def read_only_array(value: object, *, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """Return an owning read-only array snapshot suitable for frozen records."""

    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def as_float_array(value: object, *, name: str, ndim: int | None = None) -> FloatArray:
    """Return *value* as a real floating-point array after validating its rank."""

    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real values")
    result = np.asarray(array, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    return result


def as_samples(value: object, *, name: str = "samples", finite: bool = True) -> FloatArray:
    """Validate a sample-major ``(n_samples, n_dimensions)`` array."""

    result = as_float_array(value, name=name, ndim=2)
    if finite and not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def as_vector(
    value: object,
    *,
    name: str,
    size: int | None = None,
    finite: bool = True,
) -> FloatArray:
    """Validate and return a one-dimensional floating-point array."""

    result = as_float_array(value, name=name)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if size is not None and result.size != size:
        raise ValueError(f"{name} must contain {size} entries")
    if finite and not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def expand_row(value: object, size: int, *, name: str) -> FloatArray:
    """Expand a scalar or validate a vector with one entry per column."""

    array = as_float_array(value, name=name)
    if array.ndim == 0 or array.size == 1:
        return np.full(size, float(array.reshape(-1)[0]), dtype=np.float64)
    flattened = array.reshape(-1)
    if array.ndim > 2 or flattened.size != size:
        raise ValueError(f"{name} must be scalar or contain {size} entries")
    return flattened.astype(np.float64, copy=False)
