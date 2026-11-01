# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate domain constraints that Python type hints do not describe.

Type hints annotate expected Python value types; they do not enforce array contents or shapes.

Functions that return true or false, called predicates, check binary labels, component
partitions, and design boxes. They report malformed input without raising conversion errors. The
checks enforce numeric domains and shape relationships before callers use the data.

``validate_integer`` checks one integer control value, such as a count, a work limit, or a
seed. The DesignOpt packages call it instead of keeping private copies of this rule. A value
of the wrong type raises ``TypeError``, and an integer below its minimum raises
``ValueError``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import as_integer_array


def _real_array(value: object) -> np.ndarray:
    """Convert a value to an array, using object storage for ragged numeric containers.

    Parameters
    ----------
    value : object
        Candidate array data of any type.

    Returns
    -------
    numpy.ndarray
        ``numpy.asarray(value)``, or an object array when NumPy cannot build a regular array.

    Notes
    -----
    An object array retains malformed entries so the calling predicate can reject their
    shape or data type. This fallback does not certify that the entries are real numbers.
    """
    try:
        return np.asarray(value)
    except (TypeError, ValueError):
        return np.asarray(value, dtype=object)


def _is_numeric(array: np.ndarray) -> bool:
    """Check whether an array has a real numeric data type.

    Parameters
    ----------
    array : numpy.ndarray
        Array to inspect. Only its data type is read.

    Returns
    -------
    bool
        True for integer and real floating-point data types. False for Boolean, complex,
        text, and object data types.
    """
    return np.issubdtype(array.dtype, np.number) and not np.iscomplexobj(array)


def validate_integer(value: object, name: str, *, minimum: int | None = None) -> int:
    """Check one integer control value and return it as a built-in ``int``.

    A Python ``int`` or a NumPy integer scalar of at least ``minimum`` is valid. The function
    returns the value as a built-in ``int``, so later arithmetic and stored records do not depend
    on a NumPy integer width. Callers use it for counts, work limits, retention limits, and
    seeds.

    Parameters
    ----------
    value : object
        Candidate value of any type. The check decides whether it is an integer.
    name : str
        Argument or field name used in the error messages.
    minimum : int, optional
        Inclusive lower bound. ``0`` requires a nonnegative integer and ``1`` a positive
        integer. ``None`` accepts every integer.

    Returns
    -------
    int
        ``value`` as a built-in integer, in ``[minimum, +inf)`` when ``minimum`` is given.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or is not a Python or NumPy integer. A float such as ``3.0``
        is the wrong type, even when its value is a whole number.
    ValueError
        If ``value`` is an integer below ``minimum``.

    Notes
    -----
    The two error types separate two caller mistakes. A wrong type, such as text, ``None``, or
    ``2.5``, is the wrong kind of object. A wrong value, such as ``-1`` for a count, is the right
    kind with a number outside the domain. Python built-in functions use the same convention.

    Python treats ``True`` and ``False`` as the integers 1 and 0, because ``bool`` is a subclass
    of ``int``. A truth value is not a count, so the check rejects Python and NumPy Booleans
    explicitly. NumPy integer scalars are valid, because counts often come from arrays. Floats
    are rejected without a whole-number test. A fractional value therefore cannot become a
    different count through silent truncation.
    """

    if minimum is None:
        requirement = "an integer"
    elif minimum == 0:
        requirement = "a nonnegative integer"
    elif minimum == 1:
        requirement = "a positive integer"
    else:
        requirement = f"an integer of at least {minimum}"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be {requirement}; received {type(value).__name__}")
    integer = int(value)
    if minimum is not None and integer < minimum:
        raise ValueError(f"{name} must be {requirement}; received {integer}")
    return integer


def _nonnegative_integer(value: object) -> int | None:
    """Return a nonnegative integer from ``validate_integer``, or ``None`` for an invalid value.

    Parameters
    ----------
    value : object
        Candidate dimension count.

    Returns
    -------
    int or None
        The value as a built-in integer in ``[0, +inf)``, or ``None`` when it is not a
        nonnegative integer.

    Notes
    -----
    The predicates below report an invalid dimension as a message instead of an exception, so
    this helper converts both error types of ``validate_integer`` into ``None``.
    """
    try:
        return validate_integer(value, "n_dimension", minimum=0)
    except (TypeError, ValueError):
        return None


def is_binary_label_array(value: object) -> bool:
    """Check whether an array contains Boolean values or finite numeric zeros and ones.

    Parameters
    ----------
    value : object
        Candidate label array.

    Returns
    -------
    bool
        Whether every entry is Boolean or a finite numeric zero or one.

    Notes
    -----
    Boolean arrays of any shape are accepted. Otherwise the array must have a real numeric NumPy
    data type (dtype) and contain only finite zeros and ones. An empty numeric array is
    accepted, because it has no entry outside the label set. This predicate never raises merely
    because ``value`` cannot be converted to a numeric array.
    """

    array = _real_array(value)
    if array.dtype == np.bool_:
        return True
    return bool(
        _is_numeric(array) and np.all(np.isfinite(array)) and np.all((array == 0) | (array == 1))
    )


def is_valid_component_index(
    component_index: object,
    n_dimension: object = None,
    require_complete_partition: object = True,
) -> tuple[bool, str]:
    """Check that component index groups are valid, disjoint, and optionally complete.

    A component is a group of design-variable indices. Indices start at zero for the first
    variable. Groups that never share an index and together cover every variable form a
    partition. When a complete partition is required, verify that the groups cover the
    declared design dimensions.

    Parameters
    ----------
    component_index : sequence of array_like
        Component groups containing finite nonnegative integer indices.
    n_dimension : int, optional
        Expected nonnegative number of design variables. If omitted, it is inferred as one
        plus the maximum index.
    require_complete_partition : bool, default=True
        Whether every index in ``range(n_dimension)`` must occur exactly once.

    Returns
    -------
    is_valid : bool
        True when index groups are valid, disjoint, and complete if completeness is
        requested.
    message : str
        Empty on success; otherwise a human-readable explanation identifying invalid,
        duplicate, extra, or missing indices. A missing-index message lists at most the
        first 20 missing indices.

    Raises
    ------
    TypeError
        If a group has the NumPy ``timedelta64`` data type, which the integer check rejects.

    Notes
    -----
    This predicate reports other malformed input, such as text, ragged groups, or non-integer
    values, in ``message``. An empty group is invalid. The missing-index search walks the
    sorted present indices, so it does not allocate the full index range of a large declared
    dimension.
    """

    if not isinstance(require_complete_partition, (bool, np.bool_)):
        return False, "require_complete_partition must be a boolean scalar"
    if isinstance(component_index, (str, bytes)) or not isinstance(component_index, Sequence):
        return False, "component_index must be a sequence of index sequences"
    components: list[np.ndarray] = []
    for entry in component_index:
        array = _real_array(entry)
        if array.size == 0:
            return False, "component groups must not be empty"
        try:
            indices = as_integer_array(array, name="component indices", ndim=1, minimum=0)
        except ValueError:
            return False, "component indices must be finite nonnegative integers"
        components.append(indices)
    all_indices = np.concatenate(components) if components else np.empty(0, dtype=np.int64)
    if n_dimension is None:
        if all_indices.size == 0:
            return False, "cannot infer n_dimension from an empty component index"
        dimension = int(np.max(all_indices)) + 1
    else:
        dimension_value = _nonnegative_integer(n_dimension)
        if dimension_value is None:
            return False, "n_dimension must be a nonnegative integer"
        dimension = dimension_value
    unique, counts = np.unique(all_indices, return_counts=True)
    duplicates = unique[counts > 1]
    if duplicates.size:
        return False, f"duplicate design-variable indices: {duplicates.tolist()}"
    extras = unique[unique >= dimension]
    if extras.size:
        return False, f"extra design-variable indices: {extras.tolist()}"
    if bool(require_complete_partition) and unique.size != dimension:
        # Reject an invalid large dimension without allocating its complete index range.
        missing: list[int] = []
        next_index = 0
        for index in unique:
            while next_index < int(index) and len(missing) < 20:
                missing.append(next_index)
                next_index += 1
            if len(missing) == 20:
                break
            next_index = int(index) + 1
        while next_index < dimension and len(missing) < 20:
            missing.append(next_index)
            next_index += 1
        return False, f"missing design-variable indices (first entries): {missing}"
    return True, ""


def is_valid_design_box(
    design_box: ArrayLike,
    n_dimension: object = None,
) -> tuple[bool, str]:
    """Check finite lower and upper bound rows with lower bounds no greater than upper bounds.

    Parameters
    ----------
    design_box : array_like
        Candidate matrix whose first row contains lower bounds and second row upper bounds.
    n_dimension : int, optional
        Required nonnegative column count. When omitted, the matrix width is used.

    Returns
    -------
    is_valid : bool
        Whether the value is a real finite ``(2, n_dimension)`` matrix with inclusive
        ``lower <= upper`` bounds. Equal bounds, which fix a variable, are valid.
    message : str
        Empty on success, otherwise a diagnostic string. This predicate does not raise for
        malformed input.
    """

    box = _real_array(design_box)
    if not _is_numeric(box) or box.ndim != 2:
        return False, "design_box must be a real numeric matrix"
    if n_dimension is None:
        dimension = box.shape[1]
    else:
        dimension_value = _nonnegative_integer(n_dimension)
        if dimension_value is None:
            return False, "n_dimension must be a nonnegative integer"
        dimension = dimension_value
    if box.shape != (2, dimension):
        return False, f"design_box must have shape (2, {dimension})"
    if np.any(~np.isfinite(box)):
        return False, "design_box must contain only finite values"
    invalid = np.flatnonzero(box[0] > box[1])
    if invalid.size:
        return False, f"lower bounds exceed upper bounds in columns {invalid.tolist()}"
    return True, ""


__all__ = [
    "is_binary_label_array",
    "is_valid_component_index",
    "is_valid_design_box",
    "validate_integer",
]
