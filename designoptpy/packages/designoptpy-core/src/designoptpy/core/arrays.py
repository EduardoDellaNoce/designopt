# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate arrays and make independent, read-only value snapshots.

Every installable DesignOptPy package uses these array types and validation functions.
Sample-major arrays store one sample per row. The aliases are ``FloatArray``, ``BoolArray``, and
``IntArray``. Validation checks array rank (number of axes), size, and finite values when
objects receive data. Finite values exclude not-a-number (NaN) and infinity. The aliases use the
Python Enhancement Proposal (PEP) 695 ``type`` syntax. Integer arrays use ``numpy.int64`` on
every platform. Independent copies prevent later input changes from changing stored records.
:func:`convert_index_base` translates positions between a full list and the subset that a
Boolean mask selects from it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields
from enum import StrEnum
from types import NotImplementedType
from typing import Any, SupportsIndex, cast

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


class _FrozenMapping(Mapping[object, object]):
    """Store copied key/value pairs in a read-only mapping.

    A mapping is a dictionary-like object. Nested supported values are copied too. Python pickle
    can save and restore this object.
    """

    __slots__ = ("_data",)

    def __init__(self, value: Mapping[object, object]) -> None:
        """Copy a mapping's values into this read-only container.

        Parameters
        ----------
        value : collections.abc.Mapping
            Source keys and values. Keys retain their identity and must remain hashable.
            Supported nested values are copied by :func:`snapshot_value`.

        Returns
        -------
        None
            Initialize this instance. Unsupported values retain their identity; cyclic
            containers are unsupported, as in :func:`snapshot_value`.
        """
        self._data = {key: snapshot_value(item) for key, item in value.items()}

    def __getitem__(self, key: object) -> object:
        """Read the stored snapshot associated with one key.

        Parameters
        ----------
        key : object
            Hashable key to look up in the copied mapping.

        Returns
        -------
        object
            Stored value without another copy. Missing keys raise ``KeyError``.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[object]:
        """Iterate over stored keys in their insertion order.

        No input arguments.

        Returns
        -------
        collections.abc.Iterator
            Iterator over keys. Values are not visited or copied.
        """
        return iter(self._data)

    def __len__(self) -> int:
        """Count the stored key/value pairs.

        No input arguments.

        Returns
        -------
        int
            Nonnegative number of keys, including zero for an empty mapping.
        """
        return len(self._data)

    def __repr__(self) -> str:
        """Describe the copied mapping using its dictionary representation.

        No input arguments.

        Returns
        -------
        str
            Diagnostic representation of stored keys and values. It is not a serialization
            format and does not necessarily reconstruct the snapshots.
        """
        return repr(self._data)

    def __eq__(self, other: object) -> bool:
        """Compare keys and recursive snapshot values with another mapping.

        Parameters
        ----------
        other : object
            Candidate mapping. Other object types compare unequal.

        Returns
        -------
        bool
            True when keys match and all values match under :func:`_immutable_values_equal`.
            Arrays require identical shapes and values. Matching NaN markers compare equal;
            supplied functions compare by identity. No numerical tolerance is used.
        """
        if not isinstance(other, Mapping) or self.keys() != other.keys():
            return False
        return all(_immutable_values_equal(self[key], other[key]) for key in self)

    def __reduce__(self) -> tuple[object, tuple[dict[object, object]]]:
        """Describe reconstruction of this mapping for Python pickle.

        No input arguments.

        Returns
        -------
        tuple
            ``(mapping_type, (copied_dictionary,))``. Pickle calls the constructor with
            that dictionary, which reapplies recursive snapshot copying after loading.
            Keys and opaque values retain the objects that pickle restores.
        """
        return type(self), (dict(self._data),)


def _immutable_values_equal(left: object, right: object) -> bool:
    """Compare copied values recursively, including nested containers.

    Parameters
    ----------
    left, right : object
        Snapshot values to compare, including nested arrays and supported containers.

    Returns
    -------
    bool
        Exact value equality with matching array shapes. Corresponding NaN markers match;
        callable values match only by identity. Unsupported comparisons return False.

    Notes
    -----
    Array equality returns one Boolean per element. The function compares all array entries
    explicitly, to avoid treating that Boolean array as a single true/false value. Functions
    compare as the same Python object, and corresponding NaNs compare as unavailable markers.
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
    """Copy supported containers into independent, read-only snapshots.

    Supported nested containers are copied recursively, as in a deep copy. Unsupported objects
    still retain their identity. Values that allow changes are mutable; values that prevent
    ordinary changes are immutable. This function removes ordinary mutability from the supported
    snapshot values.

    Parameters
    ----------
    value : object
        An array, dictionary-like mapping, ordered sequence, set, bytearray, or other
        object. Unsupported objects remain the same objects; they are not copied.

    Returns
    -------
    object
        Arrays become independent, read-only copies. Mappings become read-only mappings.
        Sequences become tuples. Sets become frozensets, and bytearrays become bytes. Nested
        supported containers are copied recursively. Other objects, including supplied
        functions, retain their identity.

    Notes
    -----
    A snapshot stores a copy of the current value. Later input changes do not change that copy.
    These copies do not prevent deliberate changes through Python internals. Containers that
    contain themselves, directly or indirectly, are unsupported. After loading Python pickle
    data, :class:`ImmutableArrayRecord` makes these copies again.

    An array with a structured data type stores named fields in each element, and one element
    is a ``numpy.void`` record. Such a record is not a supported container. Each field array
    is therefore copied with this function, so objects stored in a field are copied too.

    ``None`` and exact built-in scalars (``bool``, ``int``, ``float``, and ``str``) return at
    once, before the container tests. They are immutable and are never copied.
    """

    if value is None or type(value) in _IMMUTABLE_SCALAR_TYPES:
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            result = np.array(value, copy=True)
            if result.dtype.names is not None:
                for name in result.dtype.names:
                    result[name] = snapshot_value(result[name])
            else:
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


# Exact built-in scalar types that snapshot_value returns unchanged without container tests.
_IMMUTABLE_SCALAR_TYPES: frozenset[type] = frozenset((bool, int, float, str))
# Field names of each record class, in declaration order: (all fields, copied fields).
_RECORD_FIELD_NAMES: dict[type, tuple[tuple[str, ...], tuple[str, ...]]] = {}


def _record_field_names(record_type: type) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the declared field names of a record class, read once per class.

    Parameters
    ----------
    record_type : type
        Concrete dataclass that inherits from :class:`ImmutableArrayRecord`.

    Returns
    -------
    all_names, copied_names : tuple of str
        Names of all declared fields, and of the fields without the metadata
        ``{"immutable": "opaque"}``, both in declaration order.

    Notes
    -----
    The fields of a dataclass do not change after the class is created. Reading them once per
    class removes the :func:`dataclasses.fields` scan and the metadata tests from each record
    construction.
    """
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
    """Restore a record and copy its fields into independent, read-only values.

    Python pickle calls this function when it loads a saved :class:`ImmutableArrayRecord`.

    Parameters
    ----------
    record_type : type
        Concrete record class to rebuild.
    values : tuple of (str, object) pairs
        Saved field names and values, in declaration order.

    Returns
    -------
    object
        New instance of ``record_type`` whose supported field values are independent,
        read-only snapshots.

    Notes
    -----
    A frozen record prevents field reassignment. Slots reserve storage for its declared fields.
    Constructing without the normal initializer allows restoration from saved field values.
    The copying step then runs again, so a loaded array in a copied field does not share
    storage with the saved data and starts read-only. Opaque fields keep the value that pickle
    rebuilt, without copying, so a loaded opaque array can be writable.
    """

    instance = record_type.__new__(record_type)
    for name, value in values:
        object.__setattr__(instance, name, value)
    ImmutableArrayRecord.__post_init__(cast(Any, instance))
    return instance


class ImmutableArrayRecord:
    """Copy changeable dataclass fields into independent, read-only values.

    Values that allow changes are mutable. This mixin makes supported stored values immutable,
    preventing ordinary changes. A dataclass is a Python class whose declared fields generate
    record operations. A frozen dataclass prevents field reassignment, but its arrays can still
    share writable input storage. This mixin supplies copying behavior to classes that inherit
    from it. It copies arrays, dictionary-like mappings, ordered sequences, and sets, including
    nested values. Arrays become independent, read-only copies. Mappings expose only the
    :class:`~collections.abc.Mapping` interface. Mutable sequences become tuples, whose
    entries cannot be reassigned. Opaque metadata means a value retained without inspection or
    copying. To retain it, declare dataclass field metadata ``{"immutable": "opaque"}``. Use
    ``eq=False`` to inherit exact recursive value comparison from this mixin. Comparison checks
    array shape and content. Corresponding NaNs compare as unavailable markers. Opaque fields
    compare by identity, meaning that they must be the same Python object. Records are
    unhashable: they cannot be dictionary keys or set members.
    """

    __slots__ = ()

    def __post_init__(self) -> None:
        """After validation, copy each declared record field and its nested supported values.

        No input arguments. The method reads the fields of this dataclass instance after its
        initializer or subclass validation finishes. A dataclass field is a named value in a
        record class.

        Returns
        -------
        None
            The method replaces supported field values with independent, read-only snapshots
            in place. Fields with metadata ``{"immutable": "opaque"}`` retain their original
            objects.

        Notes
        -----
        A frozen dataclass prevents reassignment but does not freeze an array's contents.
        Recursive copying prevents later input changes from changing this record. Unsupported
        values remain borrowed, and cyclic containers are unsupported.
        """

        for name in _record_field_names(type(self))[1]:
            object.__setattr__(self, name, snapshot_value(getattr(self, name)))

    def __eq__(self, other: object) -> bool | NotImplementedType:
        """Compare records of the same concrete type using exact field values.

        Parameters
        ----------
        other : object
            Record to compare with this snapshot.

        Returns
        -------
        bool or NotImplemented
            Exact equality for the same record class, checking nested values recursively.
            Fields excluded from comparison through Python dataclass field settings are
            ignored; opaque supplied objects compare as the same Python object and
            corresponding NaNs compare as unavailable markers. No numerical tolerance is
            used.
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
        """Describe how Python pickle saves this record and rebuilds it as read-only copies.

        Saving an object in a byte representation is serialization. Python pickle supplies that
        representation; restoration rebuilds the record and reapplies its read-only copying
        rules. Reapplying the copying step prevents restored arrays from retaining ordinary
        write access.

        Parameters
        ----------
        protocol : int
            Pickle protocol version. Every version uses the same field description.

        Returns
        -------
        tuple
            ``(_restore_immutable_array_record, (record_type, field_values))``: the function
            that pickle calls on load and its arguments. ``field_values`` holds one
            ``(name, value)`` pair per declared field.
        """

        del protocol
        values = tuple((name, getattr(self, name)) for name in _record_field_names(type(self))[0])
        return _restore_immutable_array_record, (type(self), values)


def read_only_array(value: object, *, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """Copy an array and mark the independent result as read-only.

    A NumPy copy owns independent element storage. A view shares storage with another array.
    This function returns a copy, so source writes cannot replace its stored elements. For
    object arrays, the copy retains references to the original objects; it does not copy their
    contents recursively. The read-only flag restricts mutability: whether ordinary writes can
    replace stored elements.

    Parameters
    ----------
    value : array_like
        Source data.
    dtype : numpy.dtype, optional
        Requested NumPy data type, which controls each stored element, such as ``float64``.

    Returns
    -------
    numpy.ndarray
        Independent, read-only array copy, converted to ``dtype`` when it is supplied.

    Notes
    -----
    A caller can deliberately enable writes on an independent array. The copy therefore
    prevents ordinary input changes but does not prevent a deliberate change to its write flag.
    """

    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def as_float_array(value: object, *, name: str, ndim: int | None = None) -> FloatArray:
    """Convert real data to 64-bit floating-point values and optionally check the axis count.

    Changing an input to the required numeric representation is type coercion. This coercion
    checks complex data before conversion. NumPy may reuse existing float64 storage, so this
    validator does not guarantee an independent copy.

    Parameters
    ----------
    value : array_like
        Real numeric source data of any shape. NaN and infinity pass through unchanged.
    name : str
        Argument name used in errors.
    ndim : int, optional
        Exact required number of array axes: zero for a scalar, one for a vector, two for a
        matrix.

    Returns
    -------
    numpy.ndarray
        Real ``float64`` array with the input shape.

    Raises
    ------
    ValueError
        If the data is complex or its rank differs from ``ndim``.

    Notes
    -----
    Complex entries in object arrays and complex values with zero imaginary components are also
    rejected. A silent drop of the imaginary part would change the data. Real object
    arrays use NumPy's numeric conversion rules. Callers must reject NaN and infinity when
    their input rules require finite values.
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
    """Check real integer values before converting them to signed 64-bit integers.

    Conversion to a required type is type coercion. The function validates the original
    values before coercion, so fractional values cannot silently become different indices and
    large values cannot overflow. NumPy may reuse existing int64 storage; the returned array is not
    guaranteed to be an independent copy.

    Parameters
    ----------
    value : array_like
        Finite real numeric values. Boolean and fractional values are rejected.
    name : str
        Argument name used in diagnostics.
    ndim : int, optional
        Required number of array axes, such as one for a vector or two for a matrix.
    minimum, maximum : int, optional
        Inclusive bounds in addition to the signed 64-bit representable range.

    Returns
    -------
    numpy.ndarray
        ``int64`` values with the input shape, in ``[-2**63, 2**63)`` and within
        ``[minimum, maximum]`` when those bounds are given.

    Raises
    ------
    ValueError
        If original values have an invalid numeric type, rank, integer value, or range.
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
    """Validate a real array with one sample per row and one dimension per column.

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

    Raises
    ------
    ValueError
        If values are nonreal, rank is not two, or ``finite=True`` and values are nonfinite.

    Notes
    -----
    Rank validation preserves the sample and coordinate axes, including empty axes.
    Conversion can reuse input storage; this validator does not create a value snapshot.
    """

    result = as_float_array(value, name=name, ndim=2)
    if finite and not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def as_output_group(value: object, n_sample: int, *, name: str, finite: bool = False) -> FloatArray:
    """Convert one returned output to a real matrix with one row per design.

    Performance and physical feasibility each have their own matrix in an evaluator or
    mapping result. Its columns are requirements for deficits and measured
    quantities for measures. For ``n_sample`` requested designs:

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
        Number of requested designs.
    name : str
        Group name used in errors.
    finite : bool, default=False
        Whether to reject infinity. NaN is always rejected.

    Returns
    -------
    numpy.ndarray
        Real ``float64`` matrix with shape ``(n_sample, n_columns)``.

    Raises
    ------
    ValueError
        If values are nonreal, the shape matches no rule above, values contain NaN, or
        ``finite=True`` and values contain infinity.

    Notes
    -----
    An empty vector holds no value for any design, so its only consistent meaning is "no
    columns". The request supplies its row count. This rule is tested first, so ``[]`` has the
    same meaning for one design and for an empty batch. The orientation rules keep each row
    paired with its design. A vector becomes a column only when its length equals the request
    size, and a row only for one design. Signed infinities stay unless ``finite=True``; they
    are engineering response signals, while NaN is malformed data.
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
    """Convert a vector to floating-point values and check its size and finite-value requirements.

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

    Raises
    ------
    ValueError
        If values are nonreal, rank or length is wrong, or ``finite=True`` and values are nonfinite.

    Notes
    -----
    Requiring a vector prevents row and column matrices from silently changing later array
    broadcasting. The returned vector can share input storage.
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
    """Repeat a scalar or validate one value per output column.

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
        Flattened ``float64`` vector of length ``size``. NaN and infinity pass through.

    Raises
    ------
    ValueError
        If the value is complex, or if it has more than one entry and either more than two
        axes or an entry count other than ``size``.

    Notes
    -----
    The function repeats scalars and single-entry arrays ``size`` times. Otherwise, it
    requires a one- or two-dimensional value with exactly ``size`` entries. It flattens the
    value in NumPy's default row-major order: each row finishes before the next row starts.
    An axis with one entry is a singleton
    dimension. The returned vector can share input storage through a NumPy view. Writes through
    that view can change the input. Before changing it, make an independent copy.
    """

    array = as_float_array(value, name=name)
    if array.ndim == 0 or array.size == 1:
        return np.full(size, float(array.reshape(-1)[0]), dtype=np.float64)
    flattened = array.reshape(-1)
    if array.ndim > 2 or flattened.size != size:
        raise ValueError(f"{name} must be scalar or contain {size} entries")
    return flattened.astype(np.float64, copy=False)


class IndexBaseDirection(StrEnum):
    """Direction of a position conversion between a full list and its masked subset.

    ``SUBSET_TO_FULL`` (``"subset-to-full"``) reads subset positions and returns full-list
    positions. ``FULL_TO_SUBSET`` (``"full-to-subset"``) reads full-list positions and returns
    subset positions. :func:`convert_index_base` uses it.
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
    selected entry has a position in the full list and a position in the subset. The function
    translates positions from one list, the source, to the other, the destination.

    For the mask ``[True, False, True, False, True]``, the subset holds the full positions
    ``0``, ``2``, and ``4``:

    - ``"subset-to-full"`` maps the subset positions ``[0, 1, 2]`` to ``[0, 2, 4]``.
    - ``"full-to-subset"`` maps the full positions ``[0, 1, 2, 3, 4]`` to
      ``[0, NaN, 1, NaN, 2]``. A full position outside the subset has no subset position.

    Parameters
    ----------
    is_in_subset : array_like of bool
        Nonempty one-dimensional Boolean mask over the full list, of length ``n_full``.
        Its ``n_subset`` true entries form the subset.
    index_query : array_like
        The positions to convert, in one of two forms. Each column of a two-dimensional query
        is one query; a one-dimensional query is one query.

        - Positions: integer values in ``[0, n_source)``, in any order and with repetitions.
          Each entry is converted on its own, so the shape, order, and repetitions stay.
        - A Boolean mask over the source list, with ``n_source`` rows. Each column selects
          the source positions of its true entries, in increasing order.
    direction : IndexBaseDirection or str
        ``"subset-to-full"`` or ``"full-to-subset"``, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`. The source length
        ``n_source`` is ``n_subset`` for ``"subset-to-full"`` and ``n_full`` for
        ``"full-to-subset"``. The destination length ``n_destination`` is the other length.

    Returns
    -------
    positions : numpy.ndarray
        Float64 destination positions with exact integer values. NaN marks an unavailable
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
        If ``is_in_subset`` is not a nonempty one-dimensional Boolean array, ``direction`` is
        names neither direction, or ``index_query`` does not have one or two axes. Also
        if a Boolean query does not have ``n_source`` rows, a position query holds a value
        that is not a nonnegative integer, or a position is at or above ``n_source``.

    Notes
    -----
    ``"subset-to-full"`` uses the lookup table ``numpy.flatnonzero(is_in_subset)``: entry
    ``k`` is the full position of the ``k``-th true entry. ``"full-to-subset"`` uses the running
    count of true entries, a prefix sum: ``numpy.cumsum(is_in_subset) - 1`` is the subset
    position of every true entry, and NaN marks the false entries. On the selected entries the
    two tables are inverse maps, so a round trip returns the original positions. Each
    converted position is one table entry, so the conversion is exact.

    A matrix mask is rejected, because its reading order (by rows or by columns) would be
    ambiguous.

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
