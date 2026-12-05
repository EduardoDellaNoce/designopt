# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate value domains that Python type hints do not describe.

Type hints state the expected Python types; they do not enforce array contents or shapes. This
module checks numeric domains and shape relations before callers use the data.

:func:`validate_integer` checks one integer control value, such as a count, a work limit, or a
seed, and raises an error for an invalid value. The other functions are predicates: they return
true or false instead of raising a conversion error for malformed input. They check binary
labels, component partitions, and design boxes. The partition and box predicates also return a
message that gives the reason.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from designoptpy.core.arrays import as_integer_array


def _real_array(value: object) -> np.ndarray:
    """Return ``numpy.asarray(value)``, or an object array when NumPy cannot build a regular array.

    Notes
    -----
    The object array keeps malformed entries, so that the calling predicate can reject their shape
    or data type. It does not certify that the entries are real numbers.
    """
    try:
        return np.asarray(value)
    except (TypeError, ValueError):
        return np.asarray(value, dtype=object)


def _is_numeric(array: np.ndarray) -> bool:
    """Return whether an array has an integer or real floating-point data type (not bool)."""
    return np.issubdtype(array.dtype, np.number) and not np.iscomplexobj(array)


def validate_integer(value: object, name: str, *, minimum: int | None = None) -> int:
    """Check one integer control value and return it as a built-in ``int``.

    A Python ``int`` or a NumPy integer scalar is valid. The built-in ``int`` result keeps later
    arithmetic and stored records independent of a NumPy integer width.

    Parameters
    ----------
    value : object
        Candidate value of any type.
    name : str
        Argument or field name used in the error messages.
    minimum : int, optional
        Inclusive lower bound. ``0`` requires a nonnegative integer and ``1`` a positive integer.
        None accepts every integer.

    Returns
    -------
    int
        ``value`` as a built-in integer, in ``[minimum, +inf)`` when ``minimum`` is given.

    Raises
    ------
    TypeError
        ``value`` is a bool or a NumPy ``timedelta64``, or it is not a Python or NumPy integer. A
        float such as ``3.0`` is the wrong type, even when its value is a whole number.
    ValueError
        ``value`` is an integer below ``minimum``.

    Notes
    -----
    The two error types separate two caller mistakes, as in the Python built-in functions. A wrong
    type, such as text, None, or ``2.5``, is the wrong kind of object. A wrong value, such as ``-1``
    for a count, is the right kind with a number outside the domain.

    ``bool`` is a subclass of ``int`` in Python, but a truth value is not a count, so the check
    rejects Python and NumPy bools. Floats are rejected without a whole-number test, so a
    fractional value cannot become another count through silent truncation.
    """

    if minimum is None:
        requirement = "an integer"
    elif minimum == 0:
        requirement = "a nonnegative integer"
    elif minimum == 1:
        requirement = "a positive integer"
    else:
        requirement = f"an integer of at least {minimum}"
    # NumPy classifies timedelta64 as an integer type, but a duration is not a count.
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be {requirement}; received {type(value).__name__}")
    integer = int(value)
    if minimum is not None and integer < minimum:
        raise ValueError(f"{name} must be {requirement}; received {integer}")
    return integer


def _nonnegative_integer(value: object) -> int | None:
    """Return ``value`` as a nonnegative ``int``, or None when :func:`validate_integer` rejects it.

    The predicates report an invalid dimension as a message, not as an exception.
    """
    try:
        return validate_integer(value, "n_dimension", minimum=0)
    except (TypeError, ValueError):
        return None


def is_binary_label_array(value: object) -> bool:
    """Check whether an array holds only bools or finite numeric zeros and ones.

    Parameters
    ----------
    value : object
        Candidate label array of any shape.

    Returns
    -------
    bool
        True for a bool array, or for an array with a real numeric data type whose entries are all
        finite zeros and ones. An empty numeric array is valid. Values that cannot be converted to a
        numeric array give False; they do not raise.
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

    A component is a group of zero-based design-variable indices. Groups that never share an index
    and together cover every variable form a partition.

    Parameters
    ----------
    component_index : sequence of array_like
        Component groups of finite nonnegative integer indices. An empty group is invalid.
    n_dimension : int, optional
        Number of design variables, at least 0. None infers it as one plus the largest index.
    require_complete_partition : bool, default=True
        Whether every index in ``range(n_dimension)`` must occur exactly once.

    Returns
    -------
    is_valid : bool
        True when the groups are valid, disjoint, and, if required, complete.
    message : str
        Empty on success. Otherwise it names the invalid, duplicate, extra, or missing indices. A
        missing-index message lists at most the first 20 missing indices. Malformed input, such as
        text, ragged groups, durations, or non-integer values, is reported here.

    Notes
    -----
    The missing-index search walks the sorted present indices, so it does not allocate the full
    index range of a large declared dimension.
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
    design_box: object,
    n_dimension: object = None,
) -> tuple[bool, str]:
    """Check finite lower and upper bound rows with lower bounds no greater than upper bounds.

    Parameters
    ----------
    design_box : array_like
        Candidate matrix. The first row holds the lower bounds and the second row the upper bounds.
    n_dimension : int, optional
        Required column count, at least 0. None uses the matrix width.

    Returns
    -------
    is_valid : bool
        Whether the value is a real, finite ``(2, n_dimension)`` matrix with ``lower <= upper``.
        Equal bounds, which fix a variable, are valid.
    message : str
        Empty on success; otherwise the reason. Malformed input gives a message, not an error.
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
