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

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields
from types import NotImplementedType
from typing import Any, SupportsIndex, cast

import numpy as np
from numpy.typing import DTypeLike, NDArray

__all__ = [
    "BoolArray",
    "FloatArray",
    "ImmutableArrayRecord",
    "IntArray",
    "as_float_array",
    "as_integer_array",
    "as_samples",
    "as_vector",
    "expand_row",
    "read_only_array",
    "snapshot_value",
]

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type IntArray = NDArray[np.int64]


class _FrozenMapping(Mapping[object, object]):
    """Pickle-safe read-only mapping used inside immutable records."""

    __slots__ = ("_data",)

    def __init__(self, value: Mapping[object, object]) -> None:
        self._data = {key: snapshot_value(item) for key, item in value.items()}

    def __getitem__(self, key: object) -> object:
        return self._data[key]

    def __iter__(self) -> Iterator[object]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping) or self.keys() != other.keys():
            return False
        return all(_immutable_values_equal(self[key], other[key]) for key in self)

    def __reduce__(self) -> tuple[object, tuple[dict[object, object]]]:
        return type(self), (dict(self._data),)


def _immutable_values_equal(left: object, right: object) -> bool:
    """Compare recursively frozen values without ambiguous array truth values."""

    if callable(left) or callable(right):
        return left is right
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
            return False
        if left.shape != right.shape:
            return False
        if left.dtype.hasobject or right.dtype.hasobject:
            return all(
                _immutable_values_equal(left_item, right_item)
                for left_item, right_item in zip(left.flat, right.flat, strict=True)
            )
        if left.dtype.kind in "fc" and right.dtype.kind in "fc":
            return bool(np.array_equal(left, right, equal_nan=True))
        return bool(np.array_equal(left, right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _immutable_values_equal(left[key], right[key]) for key in left
        )
    if (
        isinstance(left, Sequence)
        and isinstance(right, Sequence)
        and not isinstance(left, (str, bytes, bytearray))
        and not isinstance(right, (str, bytes, bytearray))
    ):
        return len(left) == len(right) and all(
            _immutable_values_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if (
        isinstance(left, (float, np.floating))
        and isinstance(right, (float, np.floating))
        and np.isnan(left)
        and np.isnan(right)
    ):
        return True
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def snapshot_value(value: object) -> object:
    """Create an owning immutable snapshot of supported container values.

    Parameters
    ----------
    value : object
        An array, mapping, sequence, set, bytearray, or opaque scalar/object.

    Returns
    -------
    object
        Arrays become owning read-only copies, mappings become read-only
        mappings, sequences become tuples, sets become frozensets, and
        bytearrays become bytes. Nested supported containers are copied
        recursively. Other objects, including callbacks, retain their identity.

    Notes
    -----
    This is defensive snapshotting rather than a tamper-proof boundary.
    Cyclic containers are unsupported. Pickled record restoration reapplies
    this function through :class:`ImmutableArrayRecord`.
    """

    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            result = np.array(value, copy=True)
            for index in np.ndindex(result.shape):
                result[index] = snapshot_value(result[index])
            result.setflags(write=False)
            return result
        return read_only_array(value)
    if isinstance(value, Mapping):
        return _FrozenMapping(value)
    if isinstance(value, (set, frozenset)):
        return frozenset(snapshot_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(snapshot_value(item) for item in value)
    return value


def _restore_immutable_array_record(
    record_type: type[object],
    values: tuple[tuple[str, object], ...],
) -> object:
    """Restore a frozen slotted record and reapply recursive snapshots."""

    instance = record_type.__new__(record_type)
    for name, value in values:
        object.__setattr__(instance, name, value)
    ImmutableArrayRecord.__post_init__(cast(Any, instance))
    return instance


class ImmutableArrayRecord:
    """Mixin that makes mutable fields in a frozen dataclass true snapshots.

    Frozen dataclasses otherwise prevent attribute reassignment while leaving
    their NumPy arrays writeable and aliased to caller-owned storage.  Public
    computational records inherit this mixin so construction recursively
    snapshots arrays, mappings, sequences, and sets. Arrays become owning
    read-only copies, mappings expose only the :class:`~collections.abc.Mapping`
    interface, and mutable sequences become tuples. A field may explicitly
    retain opaque callback metadata by declaring dataclass field metadata
    ``{"immutable": "opaque"}``. Dataclasses use ``eq=False`` to inherit
    exact recursive value equality from this mixin. Array shape and content
    matter, corresponding NaNs compare as unavailable markers, opaque fields
    compare by identity, and records are unhashable.
    """

    __slots__ = ()

    def __post_init__(self) -> None:
        """Snapshot every array-bearing dataclass field after validation."""

        for record_field in fields(cast(Any, self)):
            if record_field.metadata.get("immutable") == "opaque":
                continue
            object.__setattr__(
                self,
                record_field.name,
                snapshot_value(getattr(self, record_field.name)),
            )

    def __eq__(self, other: object) -> bool | NotImplementedType:
        """Compare the same record type by exact field values.

        Parameters
        ----------
        other : object
            Record to compare with this snapshot.

        Returns
        -------
        bool or NotImplemented
            Exact recursive equality for the same concrete record type.
            Fields excluded from dataclass comparison are ignored; opaque
            collaborators compare by identity and corresponding NaNs compare
            as unavailable markers. No numerical tolerance is used.
        """

        if type(self) is not type(other):
            return NotImplemented
        for record_field in fields(cast(Any, self)):
            if not record_field.compare:
                continue
            left = getattr(self, record_field.name)
            right = getattr(other, record_field.name)
            if record_field.metadata.get("immutable") == "opaque":
                if left is not right:
                    return False
            elif not _immutable_values_equal(left, right):
                return False
        return True

    __hash__ = None  # type: ignore[assignment]

    def __reduce_ex__(
        self,
        protocol: SupportsIndex,
    ) -> tuple[object, tuple[type[object], tuple[tuple[str, object], ...]]]:
        """Serialize all fields so restored arrays remain read-only snapshots."""

        del protocol
        values = tuple(
            (record_field.name, getattr(self, record_field.name))
            for record_field in fields(cast(Any, self))
        )
        return _restore_immutable_array_record, (type(self), values)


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
    This is defensive snapshotting: a caller can deliberately re-enable the
    write flag on an owning array; it is not a tamper-proof security boundary.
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

    Raises :class:`ValueError` for complex data, including complex entries in
    object arrays and values with a zero imaginary component, or a rank
    different from ``ndim``. Real object arrays retain NumPy's numeric
    conversion semantics. Finite-value validation is left to callers.
    """

    array = np.asarray(value)
    if np.iscomplexobj(array) or (
        array.dtype == np.dtype(object) and any(np.iscomplexobj(item) for item in array.flat)
    ):
        raise ValueError(f"{name} must contain real values")
    result = np.asarray(array, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    return result


def as_integer_array(
    value: object,
    *,
    name: str,
    ndim: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> IntArray:
    """Validate exact real integers before converting to signed 64-bit storage.

    Parameters
    ----------
    value : array_like
        Finite real numeric values. Boolean and fractional values are rejected.
    name : str
        Argument name used in diagnostics.
    ndim : int, optional
        Required array rank.
    minimum, maximum : int, optional
        Inclusive bounds in addition to the signed 64-bit representable range.

    Returns
    -------
    numpy.ndarray
        Integer values with the input shape.

    Raises
    ------
    ValueError
        If raw values violate the numeric, rank, integral, or range contract.
    """

    array = np.asarray(value)
    if (
        np.iscomplexobj(array)
        or array.dtype == np.bool_
        or not np.issubdtype(array.dtype, np.number)
        or np.any(~np.isfinite(array))
        or np.any(array != np.trunc(array))
    ):
        raise ValueError(f"{name} must contain finite real non-Boolean integers")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    # The upper bound is exclusive: float64 rounds int64.max up to 2**63.
    if np.any(array < -(2**63)) or np.any(array >= 2**63):
        raise ValueError(f"{name} values must fit signed 64-bit integers")
    result = np.asarray(array, dtype=np.int64)
    if minimum is not None and np.any(result < minimum):
        raise ValueError(f"{name} values must be at least {minimum}")
    if maximum is not None and np.any(result > maximum):
        raise ValueError(f"{name} values must be at most {maximum}")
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
    The returned vector may share storage with the input; callers that modify
    it must first make a copy.
    """

    array = as_float_array(value, name=name)
    if array.ndim == 0 or array.size == 1:
        return np.full(size, float(array.reshape(-1)[0]), dtype=np.float64)
    flattened = array.reshape(-1)
    if array.ndim > 2 or flattened.size != size:
        raise ValueError(f"{name} must be scalar or contain {size} entries")
    return flattened.astype(np.float64, copy=False)
