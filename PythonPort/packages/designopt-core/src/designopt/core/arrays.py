"""Shared array type aliases and validation helpers.

Every DesignOpt distribution depends on :mod:`designopt.core`, so this module
is the single home for the sample-major array aliases (``FloatArray``,
``BoolArray``, ``IntArray``) and the coercion helpers that validate rank,
size, and finiteness at construction boundaries.  Aliases use PEP 695 ``type``
syntax and integer arrays are always ``numpy.int64``, independent of platform.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, cast

import numpy as np
from numpy.typing import DTypeLike, NDArray

__all__ = [
    "BoolArray",
    "FloatArray",
    "ImmutableArrayRecord",
    "IntArray",
    "as_float_array",
    "as_samples",
    "as_vector",
    "expand_row",
    "read_only_array",
]

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type IntArray = NDArray[np.int64]


def _immutable_array_value(value: object) -> object:
    """Snapshot array fields without changing opaque metadata identity."""

    if isinstance(value, np.ndarray):
        return read_only_array(value)
    if isinstance(value, tuple):
        return tuple(_immutable_array_value(item) for item in value)
    return value


class ImmutableArrayRecord:
    """Mixin that makes array fields in a frozen dataclass true snapshots.

    Frozen dataclasses otherwise prevent attribute reassignment while leaving
    their NumPy arrays writeable and aliased to caller-owned storage.  Public
    computational records inherit this mixin so construction defensively
    copies every direct array (including arrays in tuple-valued fields) and
    marks it read-only. Opaque callback metadata is retained by identity.
    """

    __slots__ = ()

    def __post_init__(self) -> None:
        """Snapshot every array-bearing dataclass field after validation."""

        for record_field in fields(cast(Any, self)):
            object.__setattr__(
                self,
                record_field.name,
                _immutable_array_value(getattr(self, record_field.name)),
            )


def read_only_array(value: object, *, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """Return an owning read-only array snapshot suitable for frozen records.

    Parameters
    ----------
    value : array_like
        Source data.
    dtype : numpy.dtype, optional
        Requested output dtype.

    Returns
    -------
    numpy.ndarray
        Owning non-writeable snapshot.

    The input is always copied, optionally converted to ``dtype``, and marked
    non-writeable so later mutation of the original cannot affect the result.
    """

    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def as_float_array(value: object, *, name: str, ndim: int | None = None) -> FloatArray:
    """Return a real ``float64`` array after optionally validating its rank.

    Parameters
    ----------
    value : array_like
        Source value.
    name : str
        Argument name used in errors.
    ndim : int, optional
        Exact required rank.

    Returns
    -------
    numpy.ndarray
        Real ``float64`` array.

    Raises :class:`ValueError` for complex data or a rank different from
    ``ndim``. Finite-value validation is intentionally left to callers.
    """

    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real values")
    result = np.asarray(array, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    return result


def as_samples(value: object, *, name: str = "samples", finite: bool = True) -> FloatArray:
    """Validate a sample-major ``(n_samples, n_dimensions)`` array.

    Parameters
    ----------
    value : array_like
        Candidate two-dimensional real array.
    name : str, default="samples"
        Argument name used in exception messages.
    finite : bool, default=True
        Whether NaN and infinity are rejected.

    Returns
    -------
    numpy.ndarray
        Validated two-dimensional ``float64`` array.
    """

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
    """Validate and return a one-dimensional floating-point array.

    Parameters
    ----------
    value : array_like
        Candidate vector.
    name : str
        Argument name used in errors.
    size : int, optional
        Exact required entry count.
    finite : bool, default=True
        Whether to reject NaN and infinity.

    Returns
    -------
    numpy.ndarray
        Validated one-dimensional ``float64`` array.

    ``size`` optionally requires an exact entry count and ``finite`` controls
    whether NaN and infinity are accepted.
    """

    result = as_float_array(value, name=name)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if size is not None and result.size != size:
        raise ValueError(f"{name} must contain {size} entries")
    if finite and not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def expand_row(value: object, size: int, *, name: str) -> FloatArray:
    """Expand a scalar or validate a vector with one entry per column.

    Parameters
    ----------
    value : array_like
        Scalar or vector-like source.
    size : int
        Required output length.
    name : str
        Argument name used in errors.

    Returns
    -------
    numpy.ndarray
        Flattened ``float64`` vector of length ``size``.

    Scalars and single-entry arrays are repeated ``size`` times. Otherwise a
    one- or two-dimensional value must contain exactly ``size`` entries and is
    flattened in NumPy's default row-major order.
    """

    array = as_float_array(value, name=name)
    if array.ndim == 0 or array.size == 1:
        return np.full(size, float(array.reshape(-1)[0]), dtype=np.float64)
    flattened = array.reshape(-1)
    if array.ndim > 2 or flattened.size != size:
        raise ValueError(f"{name} must be scalar or contain {size} entries")
    return flattened.astype(np.float64, copy=False)
