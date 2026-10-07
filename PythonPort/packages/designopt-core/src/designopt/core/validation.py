"""Validate domain constraints that Python type hints do not describe.

Type hints annotate expected Python value types; they do not enforce array contents or shapes.

Functions that return true or false, called predicates, check binary labels, component
partitions, and design boxes. They report malformed input without raising conversion errors. The
checks enforce numeric domains and shape
relationships before callers use the data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from designopt.core.arrays import as_integer_array


def _real_array(value: object) -> np.ndarray:
    """Convert a value to an array, using object storage for ragged numeric containers.

    An object array retains malformed entries so the calling predicate can reject their
    shape or data type. This fallback does not certify that the entries are real numbers.
    """
    try:
        return np.asarray(value)
    except (TypeError, ValueError):
        return np.asarray(value, dtype=object)


def _is_numeric(array: np.ndarray) -> bool:
    """Check whether the array stores real numeric values."""
    return np.issubdtype(array.dtype, np.number) and not np.iscomplexobj(array)


def _nonnegative_integer(value: object) -> int | None:
    """Return an exact nonnegative scalar integer. If the input is invalid, return ``None``."""
    try:
        array = as_integer_array(value, name="integer", ndim=0, minimum=0)
    except (TypeError, ValueError):
        return None
    return int(array)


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

    Boolean arrays of any shape are accepted. Otherwise the array must have a real numeric NumPy
    data type (dtype) and contain only finite zeros and ones. This predicate never raises merely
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
    """Check component index groups starting at zero for the first variable for valid entries that
    never occur in more than one group.

    When a complete partition is required, verify that the groups cover the declared design
    dimensions.

    Parameters
    ----------
    component_index : sequence of array_like
        Component groups containing finite nonnegative integer indices.
    n_dimension : int, optional
        Expected number of design variables. If omitted, it is inferred as one plus the
        maximum index.
    require_complete_partition : bool, default=True
        Whether every index in ``range(n_dimension)`` must occur exactly once.

    Returns
    -------
    is_valid : bool
        True when index groups are valid, disjoint, and complete if completeness is
        requested.
    message : str
        Empty on success; otherwise a human-readable explanation identifying invalid,
        duplicate, extra, or missing indices.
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
        Candidate matrix whose first row contains lower bounds and second row upper bounds.
    n_dimension : int, optional
        Required column count. When omitted, the matrix width is used.

    Returns
    -------
    is_valid : bool
        Whether the value is a real finite ``(2, n_dimension)`` matrix with inclusive
        ``lower <= upper`` bounds.
    message : str
        Empty on success, otherwise a diagnostic string.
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


__all__ = ["is_binary_label_array", "is_valid_component_index", "is_valid_design_box"]
