"""Assignment-aligned value vectorization for product families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np

from designopt.core.arrays import BoolArray
from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_SCHEMES,
    _enforce_work_limit,
    _restricted_assignment_schemes_single,
    _validate_work_limit,
)
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    AssignmentVectorization,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
    _assignments_by_component,
    _flat_assignment_schemes,
    _is_component_pattern_sequence,
    _pattern_matrix,
)


@overload
def vectors_for_assignment_scheme(
    patterns: BoolArray,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]:
    """Pack one component type for one assignment scheme.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignment : AssignmentScheme
        Canonical scheme whose memberships select pattern rows.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    tuple[np.ndarray, ...]
        One packed vector per ``pattern_values`` input, with group blocks in
        assignment-label order.
    """

    ...


@overload
def vectors_for_assignment_scheme(
    patterns: Sequence[object],
    assignment: Sequence[AssignmentScheme],
    *pattern_values: object,
) -> ComponentAssignmentVectorization:
    """Pack multiple component types for one assignment each.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignment : Sequence[AssignmentScheme]
        One canonical scheme for each component pattern matrix.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    ComponentAssignmentVectorization
        Packed values grouped first by component and then by input array.
    """

    ...


def vectors_for_assignment_scheme(
    patterns: object,
    assignment: AssignmentScheme | Sequence[AssignmentScheme],
    *pattern_values: object,
) -> tuple[np.ndarray, ...] | ComponentAssignmentVectorization:
    """Pack values for one assignment per represented component type.

    Single-component inputs preserve the tuple-of-arrays return.  For a
    sequence of component pattern matrices, every pattern-value input must be
    a sequence with one matrix per component and the result is explicitly
    grouped by component.

    Parameters
    ----------
    patterns : object
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignment : AssignmentScheme | Sequence[AssignmentScheme]
        One scheme for a single pattern matrix, or one scheme per component.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    tuple[np.ndarray, ...] | ComponentAssignmentVectorization
        Packed input arrays for one component, or a component-indexed
        vectorization aggregate for multiple components.
    """

    if _is_component_pattern_sequence(patterns):
        assert isinstance(patterns, Sequence)
        component_patterns = tuple(patterns)
        if isinstance(assignment, AssignmentScheme):
            raise ValueError("multi-component patterns require one assignment per component")
        component_assignments = tuple(assignment)
        if len(component_assignments) != len(component_patterns):
            raise ValueError("assignment must contain one scheme per component type")
        values_by_input = _pattern_values_by_component(
            pattern_values,
            len(component_patterns),
        )
        components = tuple(
            AssignmentVectorization(
                (component_assignment,),
                (
                    _vectors_for_assignment_scheme_single(
                        component_patterns[index],
                        component_assignment,
                        *(values[index] for values in values_by_input),
                    ),
                ),
            )
            for index, component_assignment in enumerate(component_assignments)
        )
        return ComponentAssignmentVectorization(components)
    if not isinstance(assignment, AssignmentScheme):
        raise TypeError("single-component patterns require one AssignmentScheme")
    return _vectors_for_assignment_scheme_single(patterns, assignment, *pattern_values)


def _vectors_for_assignment_scheme_single(
    patterns: object,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]:
    """Pack pattern values for one component and one assignment."""

    binary = _pattern_matrix(patterns)
    if binary.shape[1] != len(assignment.groups):
        raise ValueError("patterns must be a binary matrix matching assignment width")
    row_by_pattern: dict[tuple[bool, ...], int] = {}
    for row, pattern in enumerate(binary):
        key = tuple(bool(value) for value in pattern)
        if key in row_by_pattern:
            raise ValueError("patterns must be unique")
        row_by_pattern[key] = row
    outputs: list[np.ndarray] = []
    for value in pattern_values:
        array = np.asarray(value)
        if array.ndim != 2 or array.shape[0] != binary.shape[0]:
            raise ValueError("pattern values must have one matrix row per pattern")
        blocks: list[np.ndarray] = []
        for membership in assignment.memberships:
            key = tuple(index in membership for index in range(len(assignment.groups)))
            if key not in row_by_pattern:
                raise ValueError("assignment membership is absent from the supplied patterns")
            blocks.append(array[row_by_pattern[key]])
        outputs.append(np.concatenate(blocks) if blocks else np.empty(0, dtype=array.dtype))
    return tuple(outputs)


def _pattern_values_by_component(
    pattern_values: tuple[object, ...],
    number_components: int,
) -> tuple[tuple[object, ...], ...]:
    """Validate the outer component dimension of every pattern-value input."""

    normalized: list[tuple[object, ...]] = []
    for value in pattern_values:
        if isinstance(value, (np.ndarray, str, bytes)):
            raise TypeError("multi-component pattern values must contain one matrix per component")
        if not isinstance(value, Sequence):
            raise TypeError("multi-component pattern values must contain one matrix per component")
        entries = tuple(value)
        if len(entries) != number_components:
            raise ValueError("pattern values must contain one matrix per component type")
        normalized.append(entries)
    return tuple(normalized)


@overload
def vectors_for_assignment_schemes(
    patterns: BoolArray,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme] | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> AssignmentVectorization:
    """Pack one component type for several assignments.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignments : Sequence[AssignmentScheme] | None
        Schemes to pack; ``None`` generates every scheme supported by ``patterns``.
    maximum_schemes : int | None, default=100000
        Maximum eager scheme count; ``None`` explicitly disables the guard.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    AssignmentVectorization
        Selected schemes and packed values in assignment-major order.
    """

    ...


@overload
def vectors_for_assignment_schemes(
    patterns: Sequence[object],
    *pattern_values: object,
    assignments: ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> ComponentAssignmentVectorization:
    """Pack multiple component types for several assignments each.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignments : object
        Optional schemes grouped by component; ``None`` generates supported schemes.
    maximum_schemes : int | None, default=100000
        Maximum aggregate eager scheme count; ``None`` disables the guard.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    ComponentAssignmentVectorization
        Per-component schemes and packed values in component input order.
    """

    ...


def vectors_for_assignment_schemes(
    patterns: object,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> AssignmentVectorization | ComponentAssignmentVectorization:
    """Pack pattern values for supplied or automatically generated schemes.

    When ``assignments`` is omitted, every scheme whose memberships exactly
    match rows in ``patterns`` is generated.  Each pattern-value input is
    transformed independently for every scheme.

    Parameters
    ----------
    patterns : object
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignments : object
        Optional flat or component-grouped schemes; omitted entries are generated.
    maximum_schemes : int | None, default=100000
        Maximum eager scheme count across returned components; ``None``
        explicitly disables the guard.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    AssignmentVectorization | ComponentAssignmentVectorization
        Assignment-major packed arrays for one component, or a component-major
        aggregate for multiple component types.
    """

    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    if _is_component_pattern_sequence(patterns):
        assert isinstance(patterns, Sequence)
        component_patterns = tuple(patterns)
        selected_by_component = _assignments_by_component(
            assignments,
            len(component_patterns),
        )
        values_by_input = _pattern_values_by_component(
            pattern_values,
            len(component_patterns),
        )
        components: list[AssignmentVectorization] = []
        remaining = maximum_schemes
        for index, component_pattern in enumerate(component_patterns):
            selected = selected_by_component[index]
            component_result = _vectors_for_assignment_schemes_single(
                component_pattern,
                *(values[index] for values in values_by_input),
                assignments=selected,
                maximum_schemes=remaining,
            )
            components.append(component_result)
            if remaining is not None:
                remaining -= len(component_result.assignments)
        return ComponentAssignmentVectorization(tuple(components))
    if isinstance(assignments, ComponentAssignmentSchemes):
        raise TypeError("single-component patterns require a flat assignment sequence")
    return _vectors_for_assignment_schemes_single(
        patterns,
        *pattern_values,
        assignments=_flat_assignment_schemes(assignments),
        maximum_schemes=maximum_schemes,
    )


def _vectors_for_assignment_schemes_single(
    patterns: object,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme] | None,
    maximum_schemes: int | None,
) -> AssignmentVectorization:
    """Pack pattern values for all selected schemes of one component type."""

    normalized = _pattern_matrix(patterns)
    selected = (
        _restricted_assignment_schemes_single(
            normalized,
            order="by_groups",
            maximum_schemes=maximum_schemes,
        )
        if assignments is None or len(assignments) == 0
        else tuple(assignments)
    )
    _enforce_work_limit(len(selected), maximum_schemes, "assignment vectorization")
    packed = tuple(
        _vectors_for_assignment_scheme_single(
            normalized,
            assignment,
            *pattern_values,
        )
        for assignment in selected
    )
    return AssignmentVectorization(selected, packed)
