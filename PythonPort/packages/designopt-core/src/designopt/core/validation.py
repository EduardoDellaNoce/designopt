"""Validation for domain structures that type hints cannot express.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _real_array(value: object) -> np.ndarray:
    """Convert a value to an array without propagating conversion exceptions."""
    try:
        return np.asarray(value)
    except (TypeError, ValueError):
        return np.asarray(value, dtype=object)


def _is_numeric(array: np.ndarray) -> bool:
    """Return whether an array has a real numeric dtype."""
    return np.issubdtype(array.dtype, np.number) and not np.iscomplexobj(array)


def _nonnegative_integer(value: object) -> int | None:
    """Return an exact nonnegative scalar integer, or ``None`` if invalid."""
    array = _real_array(value)
    if (
        array.ndim != 0
        or not _is_numeric(array)
        or array.dtype == np.bool_
        or not bool(np.isfinite(array))
    ):
        return None
    number = float(array)
    if number < 0 or not number.is_integer():
        return None
    return int(number)


def is_binary_label_array(value: object) -> bool:
    """Return whether an array contains binary labels.

    Parameters
    ----------
    value : object
        Candidate label array.

    Returns
    -------
    bool
        Whether all entries meet the binary-label contract.

    Boolean arrays of any shape are accepted. Otherwise the array must have a
    real numeric dtype and contain only finite zeros and ones. This predicate
    never raises merely because ``value`` cannot be converted to a numeric
    array.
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
    """Validate a zero-based, non-overlapping component partition.

    Parameters
    ----------
    component_index : sequence of array_like
        Component groups containing finite nonnegative integer indices.
    n_dimension : int, optional
        Expected number of design variables. If omitted, it is inferred as one
        plus the maximum index.
    require_complete_partition : bool, default=True
        Whether every index in ``range(n_dimension)`` must occur exactly once.

    Returns
    -------
    is_valid : bool
        True when the partition satisfies the requested contract.
    message : str
        Empty on success; otherwise a human-readable explanation identifying
        invalid, duplicate, extra, or missing indices.
    """

    if not isinstance(require_complete_partition, (bool, np.bool_)):
        return False, "require_complete_partition must be a boolean scalar"
    if isinstance(component_index, (str, bytes)) or not isinstance(component_index, Sequence):
        return False, "component_index must be a sequence of index sequences"
    components: list[np.ndarray] = []
    for entry in component_index:
        array = _real_array(entry)
        if (
            not _is_numeric(array)
            or array.ndim != 1
            or np.any(~np.isfinite(array))
            or np.any(array < 0)
            or np.any(array != np.trunc(array))
        ):
            return False, "component indices must be finite nonnegative integers"
        components.append(array.astype(np.int64))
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
    if bool(require_complete_partition):
        missing = np.setdiff1d(np.arange(dimension), unique)
        if missing.size:
            return False, f"missing design-variable indices: {missing.tolist()}"
    return True, ""


def is_valid_design_box(
    design_box: object,
    n_dimension: object = None,
) -> tuple[bool, str]:
    """Validate a finite two-row lower/upper-bound design box.

    Parameters
    ----------
    design_box : array_like
        Candidate matrix whose first row contains lower bounds and second row
        upper bounds.
    n_dimension : int, optional
        Required column count. When omitted, the matrix width is used.

    Returns
    -------
    is_valid : bool
        Whether the value is a real finite ``(2, n_dimension)`` matrix with
        inclusive ``lower <= upper`` bounds.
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
