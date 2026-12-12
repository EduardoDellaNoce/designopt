# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Array types, input validation, and read-only value snapshots.

DesignOptPy arrays are sample-major: one sample per row, one coordinate or output per column.
``FloatArray``, ``BoolArray``, and ``IntArray`` are type aliases of NumPy arrays of
``float64``, ``bool``, and ``int64`` values. Integer arrays use ``int64`` on every platform.

The ``as_*`` validators convert input to the required numeric type (type coercion) and check
the rank (number of axes), the size, and finite values. Finite values exclude not-a-number
(NaN) and infinity. A validator can return a view that shares storage with its input.

A snapshot is an independent, read-only copy of a value, so later changes to the input do not
change it. :func:`snapshot_value` makes snapshots of arrays and nested containers.
A list inside a mapping stays a list, read-only, because a mapping usually holds keyword arguments
for another library, where a list and a tuple can mean different things: Matplotlib reads a list
``markevery`` as marker positions but a tuple as a start and a step.
:class:`ImmutableArrayRecord` applies it to the fields of a frozen dataclass: the frozen
dataclass prevents field reassignment, but without snapshots its arrays could still share
writable storage with the caller. A snapshot prevents ordinary writes only. Code can still
enable writes on a copy deliberately. Containers that contain themselves are not supported.

:func:`convert_index_base` translates positions between a full list and the subset that a
Boolean mask selects from it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields
from enum import StrEnum
from types import NotImplementedType
from typing import Any, NoReturn, SupportsIndex, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from designoptpy.core.choices import parse_choice

__all__ = [
    "BoolArray",
    "FloatArray",
    "ImmutableArrayRecord",
    "IndexBaseDirection",
    "IntArray",
    "as_float_array",
    "as_integer_array",
    "as_output_group",
    "as_samples",
    "as_vector",
    "convert_index_base",
    "expand_row",
    "read_only_array",
    "snapshot_value",
]

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type IntArray = NDArray[np.int64]


class _ReadOnlyList(list[object]):
    """List that refuses changes, for a list inside a mapping; Python pickle can save it."""

    __slots__ = ()

    def _refuse_change(self, *args: object, **kwargs: object) -> NoReturn:
        """Raise ``TypeError``: a snapshot cannot change."""
        del args, kwargs
        raise TypeError("A read-only snapshot list cannot be changed.")

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse_change
    append = extend = insert = pop = remove = clear = sort = reverse = _refuse_change

    def __reduce__(self) -> tuple[type[_ReadOnlyList], tuple[list[object]]]:
        """Rebuild from a plain list, because loading must not call the refused methods."""
        return type(self), (list(self),)


class _FrozenMapping(Mapping[object, object]):
    """Read-only mapping that holds snapshots of its values; Python pickle can save it."""

    __slots__ = ("_data",)

    def __init__(self, value: Mapping[object, object]) -> None:
        """Copy each value as a snapshot that keeps lists; keys stay the same hashable objects."""
        self._data = {key: _snapshot(item, keep_lists=True) for key, item in value.items()}

    def __getitem__(self, key: object) -> object:
        """Return the stored snapshot of ``key``; raise ``KeyError`` if it is missing."""
        return self._data[key]

    def __iter__(self) -> Iterator[object]:
        """Iterate over the keys in insertion order."""
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of keys."""
        return len(self._data)

    def __repr__(self) -> str:
        """Return the representation of the stored dictionary, for diagnostics only."""
        return repr(self._data)

    def __eq__(self, other: object) -> bool:
        """Return True if ``other`` is a mapping with the same keys and equal values.

        Values compare with the exact rule of :func:`_immutable_values_equal`.
        """
        if not isinstance(other, Mapping) or self.keys() != other.keys():
            return False
        return all(_immutable_values_equal(self[key], other[key]) for key in self)

    def __reduce__(self) -> tuple[object, tuple[dict[object, object]]]:
        """Rebuild from a copied dictionary, so that loading makes the snapshots again."""
        return type(self), (dict(self._data),)


def _immutable_values_equal(left: object, right: object) -> bool:
    """Compare snapshot values exactly and recursively, without a numerical tolerance.

    Parameters
    ----------
    left, right : object
        Values to compare, including nested arrays and supported containers.

    Returns
    -------
    bool
        True if the values are equal. Arrays must have the same shape. A list never equals a
        tuple, because a consumer such as Matplotlib ``markevery`` reads them differently. NaN
        equals NaN at the same place. Callable values are equal only if they are the same object.
        A comparison that raises ``TypeError`` or ``ValueError`` gives False.

    Notes
    -----
    NaN marks an unavailable value, so a record must equal its own copy also when it holds NaN.
    Array equality gives one Boolean per element, so arrays are compared with
    :func:`numpy.array_equal` instead of ``==``.
    """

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
        return (
            isinstance(left, list) == isinstance(right, list)
            and len(left) == len(right)
            and all(
                _immutable_values_equal(left_item, right_item)
                for left_item, right_item in zip(left, right, strict=True)
            )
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
    """Return an independent, read-only snapshot of a value and of its nested containers.

    Parameters
    ----------
    value : object
        An array, mapping, sequence, set, bytearray, or other object.

    Returns
    -------
    object
        The snapshot. Arrays become read-only copies. Mappings become read-only mappings.
        Sequences other than ``str`` and ``bytes`` become tuples, except that a list at any depth
        inside a mapping becomes a read-only ``list``. Sets become frozensets, and a bytearray
        becomes bytes. Nested supported containers are copied the same way. ``None``, ``bool``,
        ``int``, ``float``, ``str``, and unsupported objects, such as functions, are returned as
        the same object.

    Notes
    -----
    An object array is copied element by element, so that the objects that it holds are copied
    too. An object array with a structured data type is copied field by field, because one element
    of it (a ``numpy.void`` record) is not a supported container.
    """

    return _snapshot(value, keep_lists=False)


def _snapshot(value: object, *, keep_lists: bool) -> object:
    """Return the snapshot of :func:`snapshot_value`; ``keep_lists`` is True inside a mapping."""

    if value is None or type(value) in _IMMUTABLE_SCALAR_TYPES:
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            result = np.array(value, copy=True)
            if result.dtype.names is not None:
                for name in result.dtype.names:
                    result[name] = _snapshot(result[name], keep_lists=keep_lists)
            else:
                for index in np.ndindex(result.shape):
                    result[index] = _snapshot(result[index], keep_lists=keep_lists)
            result.setflags(write=False)
            return result
        return read_only_array(value)
    if isinstance(value, Mapping):
        return _FrozenMapping(value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_snapshot(item, keep_lists=keep_lists) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    if keep_lists and isinstance(value, list):
        return _ReadOnlyList(_snapshot(item, keep_lists=True) for item in value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(_snapshot(item, keep_lists=keep_lists) for item in value)
    return value


# Exact built-in scalar types that snapshot_value returns unchanged without container tests.
_IMMUTABLE_SCALAR_TYPES: frozenset[type] = frozenset((bool, int, float, str))
# Field names of each record class, in declaration order: (all fields, copied fields).
_RECORD_FIELD_NAMES: dict[type, tuple[tuple[str, ...], tuple[str, ...]]] = {}


def _record_field_names(record_type: type) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the names of all fields and of the copied (not opaque) fields, cached per class."""
    names = _RECORD_FIELD_NAMES.get(record_type)
    if names is None:
        declared = fields(cast(Any, record_type))
        names = (
            tuple(record_field.name for record_field in declared),
            tuple(
                record_field.name
                for record_field in declared
                if record_field.metadata.get("immutable") != "opaque"
            ),
        )
        _RECORD_FIELD_NAMES[record_type] = names
    return names


def _restore_immutable_array_record(
    record_type: type[object],
    values: tuple[tuple[str, object], ...],
) -> object:
    """Rebuild a pickled :class:`ImmutableArrayRecord` and make its snapshots again.

    Parameters
    ----------
    record_type : type
        Concrete record class.
    values : tuple of (str, object)
        Saved field names and values, in declaration order.

    Returns
    -------
    object
        New ``record_type`` instance. A loaded array in a copied field is a read-only copy. An
        opaque field keeps the object that pickle rebuilt, which can be a writable array.
    """

    instance = record_type.__new__(record_type)
    for name, value in values:
        object.__setattr__(instance, name, value)
    ImmutableArrayRecord.__post_init__(cast(Any, instance))
    return instance


class ImmutableArrayRecord:
    """Mixin that stores the fields of a frozen dataclass as snapshots.

    Inherit from this class in a frozen dataclass. After construction, each field holds a
    snapshot (see :func:`snapshot_value`). Mappings become read-only
    :class:`~collections.abc.Mapping` objects. Sequences become tuples, except lists in mappings.
    To keep a field as the given object, without copying, declare it opaque with the field metadata
    ``{"immutable": "opaque"}``. Declare the dataclass with ``eq=False`` to keep the exact value
    comparison of this class: arrays by shape and content, NaN equal to NaN, and opaque fields by
    identity. Records are not hashable. Python pickle saves a record, and loading makes its
    snapshots again.

    Examples
    --------
    >>> from dataclasses import dataclass
    >>> import numpy as np
    >>> @dataclass(frozen=True, slots=True, eq=False)
    ... class Record(ImmutableArrayRecord):
    ...     values: np.ndarray
    >>> source = np.array([1.0, 2.0])
    >>> record = Record(source)
    >>> source[0] = 5.0
    >>> record.values.tolist(), record.values.flags.writeable
    ([1.0, 2.0], False)
    """

    __slots__ = ()

    def __post_init__(self) -> None:
        """Replace each field that is not opaque with its snapshot.

        A subclass that validates its fields in ``__post_init__`` calls this method at the end,
        so that the snapshots hold the validated values.
        """

        for name in _record_field_names(type(self))[1]:
            object.__setattr__(self, name, snapshot_value(getattr(self, name)))

    def __eq__(self, other: object) -> bool | NotImplementedType:
        """Compare with a record of the same class, field by field, without a numerical tolerance.

        Fields declared with ``compare=False`` are skipped. Opaque fields must be the same object.
        Other fields compare with the exact rule of :func:`_immutable_values_equal`. A record of
        another class gives ``NotImplemented``.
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
        """Save the class and the field values, so that loading rebuilds the snapshots.

        Parameters
        ----------
        protocol : int
            Pickle protocol version. All versions save the same data.

        Returns
        -------
        tuple
            ``(_restore_immutable_array_record, (record_type, field_values))``, with one
            ``(name, value)`` pair per declared field.
        """

        del protocol
        values = tuple((name, getattr(self, name)) for name in _record_field_names(type(self))[0])
        return _restore_immutable_array_record, (type(self), values)


def read_only_array(value: object, *, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """Return an independent, read-only copy of an array.

    Parameters
    ----------
    value : array_like
        Source data.
    dtype : numpy.dtype, optional
        Data type of the copy. None keeps the data type that NumPy infers from ``value``.

    Returns
    -------
    numpy.ndarray
        Read-only copy. An object array holds the same objects as the source; they are not
        copied (:func:`snapshot_value` copies them).
    """

    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def as_float_array(value: object, *, name: str, ndim: int | None = None) -> FloatArray:
    """Convert real data to a ``float64`` array and optionally check its rank.

    Parameters
    ----------
    value : array_like
        Real numeric data of any shape. NaN and infinity pass unchanged.
    name : str
        Argument name used in errors.
    ndim : int, optional
        Required number of axes. None accepts any rank.

    Returns
    -------
    numpy.ndarray
        ``float64`` array with the input shape. It can share storage with ``value``.

    Raises
    ------
    ValueError
        If the data is complex, or the rank differs from ``ndim``.

    Notes
    -----
    Complex values are rejected also when their imaginary part is zero, and also inside object
    arrays. Dropping the imaginary part silently would change the data.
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
    """Check that values are integers, then convert them to an ``int64`` array.

    The check runs on the original values, so a fractional value cannot become another index and a
    large value cannot overflow.

    Parameters
    ----------
    value : array_like
        Finite real numbers with integer values. Boolean and ``timedelta64`` data are rejected.
    name : str
        Argument name used in errors.
    ndim : int, optional
        Required number of axes. None accepts any rank.
    minimum, maximum : int, optional
        Inclusive bounds. None applies only the ``int64`` range ``[-2**63, 2**63)``.

    Returns
    -------
    numpy.ndarray
        ``int64`` array with the input shape. It can share storage with ``value``.

    Raises
    ------
    ValueError
        If the data is not numeric, complex, Boolean, ``timedelta64``, nonfinite, or fractional,
        or if the rank or a value is out of range.
    """

    array = np.asarray(value)
    if (
        np.iscomplexobj(array)
        or array.dtype == np.bool_
        # NumPy classifies timedelta64 as an integer type, but a duration is not a count.
        or np.issubdtype(array.dtype, np.timedelta64)
        or not np.issubdtype(array.dtype, np.number)
        or np.any(~np.isfinite(array))
        or np.any(array != np.trunc(array))
    ):
        raise ValueError(f"{name} must contain finite real non-Boolean integers")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    # Exclude the upper bound because float64 rounds int64.max to 2**63.
    if np.any(array < -(2**63)) or np.any(array >= 2**63):
        raise ValueError(f"{name} values must fit signed 64-bit integers")
    result = np.asarray(array, dtype=np.int64)
    if minimum is not None and np.any(result < minimum):
        raise ValueError(f"{name} values must be at least {minimum}")
    if maximum is not None and np.any(result > maximum):
        raise ValueError(f"{name} values must be at most {maximum}")
    return result


def as_samples(value: object, *, name: str = "samples", finite: bool = True) -> FloatArray:
    """Validate a two-dimensional real array with one sample per row.

    Parameters
    ----------
    value : array_like
        Real data with two axes. Empty axes are allowed.
    name : str, default="samples"
        Argument name used in errors.
    finite : bool, default=True
        True rejects NaN and infinity.

    Returns
    -------
    numpy.ndarray
        Two-dimensional ``float64`` array. It can share storage with ``value``.

    Raises
    ------
    ValueError
        If the data is complex, the rank is not two, or ``finite=True`` and a value is not finite.
    """

    result = as_float_array(value, name=name, ndim=2)
    if finite and not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def as_output_group(value: object, n_sample: int, *, name: str, finite: bool = False) -> FloatArray:
    """Convert one output group to a real matrix with one row per design.

    An evaluator returns performance and physical feasibility as separate groups. The columns are
    the requirements (deficits) or the measured quantities (measures). For ``n_sample`` requested
    designs:

    - a matrix keeps its shape and must have ``n_sample`` rows;
    - an empty vector, such as ``[]``, becomes ``(n_sample, 0)``: the group has no columns;
    - another vector with ``n_sample`` entries becomes one column ``(n_sample, 1)``;
    - for one design, a vector with ``k`` entries becomes one row ``(1, k)``;
    - for one design, a scalar becomes ``(1, 1)``.

    Parameters
    ----------
    value : array_like
        Returned group values.
    n_sample : int
        Number of requested designs, at least 0.
    name : str
        Group name used in errors.
    finite : bool, default=False
        True rejects infinity. NaN is always rejected.

    Returns
    -------
    numpy.ndarray
        ``float64`` matrix of shape ``(n_sample, n_columns)``. It can share storage with ``value``.

    Raises
    ------
    ValueError
        If the data is complex, the shape matches no rule above, a value is NaN, or
        ``finite=True`` and a value is infinite.

    Notes
    -----
    An empty vector holds no value for any design, so "no columns" is its only consistent meaning.
    This rule is tested first, so ``[]`` means the same for one design and for an empty batch. A
    vector becomes a column only if its length equals the number of designs, and a row only for one
    design, so each row stays paired with its design. Signed infinity is a valid response signal;
    NaN is malformed data.
    """
    array = as_float_array(value, name=name)
    if array.ndim == 0:
        if n_sample != 1:
            raise ValueError(f"{name} scalar is only valid for one design sample")
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        if array.size == 0:
            array = array.reshape(n_sample, 0)
        elif array.size == n_sample:
            array = array.reshape(n_sample, 1)
        elif n_sample == 1:
            array = array.reshape(1, -1)
        else:
            raise ValueError(f"{name} must contain one row per design sample")
    # The array is already float64, so only the rank and the values remain to check, with the
    # messages of as_samples. The finiteness scan also rejects NaN.
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-dimensional array")
    if finite:
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
    elif np.any(np.isnan(array)):
        raise ValueError(f"{name} must not contain NaN")
    if array.shape[0] != n_sample:
        raise ValueError(f"{name} must contain one row per design sample")
    return array


def as_vector(
    value: object,
    *,
    name: str,
    size: int | None = None,
    finite: bool = True,
) -> FloatArray:
    """Validate a one-dimensional real array.

    Parameters
    ----------
    value : array_like
        Candidate vector.
    name : str
        Argument name used in errors.
    size : int, optional
        Required number of entries. None accepts any size.
    finite : bool, default=True
        True rejects NaN and infinity.

    Returns
    -------
    numpy.ndarray
        One-dimensional ``float64`` array. It can share storage with ``value``.

    Raises
    ------
    ValueError
        If the data is complex, the rank is not one, the size differs from ``size``, or
        ``finite=True`` and a value is not finite.

    Notes
    -----
    A row or column matrix is rejected, because it would broadcast differently from a vector in
    later operations.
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
    """Repeat a scalar, or check one value per output column.

    Parameters
    ----------
    value : array_like
        A scalar, a one-entry array, or a one- or two-dimensional array with ``size`` entries.
    size : int
        Required length, at least 0.
    name : str
        Argument name used in errors.

    Returns
    -------
    numpy.ndarray
        ``float64`` vector of length ``size``. A single value is repeated. Other input is
        flattened in row-major order and can be a view of ``value``; copy it before writing.
        NaN and infinity pass unchanged.

    Raises
    ------
    ValueError
        If the data is complex, or if it has more than one entry and either more than two axes or
        an entry count other than ``size``.
    """

    array = as_float_array(value, name=name)
    if array.ndim == 0 or array.size == 1:
        return np.full(size, float(array.reshape(-1)[0]), dtype=np.float64)
    flattened = array.reshape(-1)
    if array.ndim > 2 or flattened.size != size:
        raise ValueError(f"{name} must be scalar or contain {size} entries")
    return flattened.astype(np.float64, copy=False)


class IndexBaseDirection(StrEnum):
    """Direction of :func:`convert_index_base`.

    ``SUBSET_TO_FULL`` (``"subset-to-full"``) converts subset positions to full-list positions.
    ``FULL_TO_SUBSET`` (``"full-to-subset"``) converts full-list positions to subset positions.
    """

    SUBSET_TO_FULL = "subset-to-full"
    FULL_TO_SUBSET = "full-to-subset"


def convert_index_base(
    is_in_subset: ArrayLike,
    index_query: ArrayLike,
    direction: IndexBaseDirection | str,
) -> tuple[FloatArray, BoolArray]:
    """Translate zero-based positions between a full list and the subset that a mask selects.

    A Boolean mask over a full list selects a subset: its true entries, in their order. Each
    selected entry has a position in the full list and a position in the subset. For the mask
    ``[True, False, True, False, True]``, the subset holds the full positions ``0``, ``2``, and
    ``4``:

    - ``"subset-to-full"`` maps the subset positions ``[0, 1, 2]`` to ``[0, 2, 4]``.
    - ``"full-to-subset"`` maps the full positions ``[0, 1, 2, 3, 4]`` to
      ``[0, NaN, 1, NaN, 2]``. A full position outside the subset has no subset position.

    Parameters
    ----------
    is_in_subset : array_like of bool
        Nonempty one-dimensional Boolean mask over the full list, of length ``n_full``.
        Its ``n_subset`` true entries form the subset.
    index_query : array_like
        The positions to convert, with one or two axes. Each column of a two-dimensional query is
        one query. The query has one of two forms:

        - Positions: integers in ``[0, n_source)``, in any order and with repetitions. Each
          entry is converted on its own, so the shape, order, and repetitions stay.
        - A Boolean mask over the source list, with ``n_source`` rows. Each column selects the
          source positions of its true entries, in increasing order.
    direction : IndexBaseDirection or str
        ``"subset-to-full"`` or ``"full-to-subset"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`. The source list has ``n_source`` entries: ``n_subset``
        for ``"subset-to-full"`` and ``n_full`` for ``"full-to-subset"``. The destination list has
        ``n_destination`` entries, the other length.

    Returns
    -------
    positions : numpy.ndarray
        ``float64`` destination positions with exact integer values. NaN marks an unavailable
        position: a full position outside the subset, or padding. A position query of shape
        ``(m,)`` or ``(m, p)`` keeps its shape. A Boolean query gives ``(k,)`` or ``(k, p)``,
        with ``k`` the largest true count of one column; shorter columns end with NaN padding.
        Convert to integers with ``positions.astype(numpy.int64)`` after a NaN check.
    mask : numpy.ndarray
        Boolean destination mask of shape ``(n_destination,)`` or ``(n_destination, p)``,
        true at every available converted position of each query column. A mask cannot show
        order or repetition.

    Raises
    ------
    TypeError
        If ``direction`` is not text.
    ValueError
        If ``is_in_subset`` is not a nonempty one-dimensional Boolean array, ``direction``
        names neither direction, or ``index_query`` does not have one or two axes. Also if a
        Boolean query does not have ``n_source`` rows, or a position is not an integer in
        ``[0, n_source)``.

    Notes
    -----
    ``"subset-to-full"`` uses the lookup table ``numpy.flatnonzero(is_in_subset)``: entry ``k`` is
    the full position of the ``k``-th true entry. ``"full-to-subset"`` uses the running count of
    true entries (a prefix sum): ``numpy.cumsum(is_in_subset) - 1`` is the subset position of each
    true entry. On the selected entries the two tables are inverse maps, so a round trip returns
    the original positions. Each converted position is one table entry, so the conversion is exact.

    A matrix ``is_in_subset`` is rejected, because its reading order (by rows or by columns) would
    be ambiguous.

    Examples
    --------
    >>> import numpy as np
    >>> mask = np.array([True, False, True, False, True])
    >>> positions, selected = convert_index_base(mask, [0, 2], "subset-to-full")
    >>> positions.astype(np.int64).tolist(), selected.tolist()
    ([0, 4], [True, False, False, False, True])
    >>> positions, _ = convert_index_base(mask, [0, 1, 4], "full-to-subset")
    >>> positions.tolist()
    [0.0, nan, 2.0]
    """

    mask = np.asarray(is_in_subset)
    if mask.dtype != np.bool_ or mask.ndim != 1 or mask.size == 0:
        raise ValueError("is_in_subset must be a nonempty one-dimensional Boolean mask")
    if not isinstance(direction, str):
        raise TypeError(
            "direction must be an IndexBaseDirection or its text; "
            f"received {type(direction).__name__}"
        )
    conversion = parse_choice(direction, IndexBaseDirection, name="direction")
    if conversion is IndexBaseDirection.SUBSET_TO_FULL:
        # Lookup table: entry k is the full position of the k-th selected entry.
        table = np.flatnonzero(mask).astype(np.float64)
        destination_length = mask.size
    else:
        # Prefix sum: the running count of selected entries, minus one, is the subset position
        # of each selected entry. An entry outside the subset has no subset position.
        table = np.where(mask, np.cumsum(mask) - 1.0, np.nan).astype(np.float64)
        destination_length = int(np.count_nonzero(mask))
    source_length = table.size
    query = np.asarray(index_query)
    if query.ndim not in (1, 2):
        raise ValueError("index_query must have one or two axes")
    one_query = query.ndim == 1
    columns = query[:, np.newaxis] if one_query else query
    positions: FloatArray
    if query.dtype == np.bool_:
        if columns.shape[0] != source_length:
            raise ValueError(
                f"a Boolean index_query must have {source_length} rows for this direction"
            )
        # The longest column sets the row count; shorter columns end with NaN padding.
        rows = int(np.max(np.count_nonzero(columns, axis=0), initial=0))
        positions = np.full((rows, columns.shape[1]), np.nan, dtype=np.float64)
        for column in range(columns.shape[1]):
            converted = table[np.flatnonzero(columns[:, column])]
            positions[: converted.size, column] = converted
    else:
        source = as_integer_array(columns, name="index_query", minimum=0)
        if np.any(source >= source_length):
            raise ValueError("index_query contains a position outside the source list")
        positions = table[source]
    destination_mask = np.zeros((destination_length, columns.shape[1]), dtype=np.bool_)
    available = ~np.isnan(positions)
    query_columns = np.broadcast_to(np.arange(columns.shape[1]), positions.shape)
    destination_mask[positions[available].astype(np.int64), query_columns[available]] = True
    if one_query:
        return positions[:, 0], destination_mask[:, 0]
    return positions, destination_mask
