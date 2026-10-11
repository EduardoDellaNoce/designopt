"""Pack pattern values into product-family assignment vectors.

Each assignment group selects its matching sharing-pattern row. The functions concatenate the
selected value blocks.
Multiple component types and value matrices retain their component and input grouping.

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

    Select each group's exact membership row from the pattern matrix, then concatenate its value
    block. Matching memberships preserves the assignment's component-sharing structure.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    assignment : AssignmentScheme
        Canonical scheme whose memberships select pattern rows.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    tuple[np.ndarray, ...]
        One packed vector per ``pattern_values`` input, with group blocks in
        assignment-label order.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
    """

    ...


@overload
def vectors_for_assignment_scheme(
    patterns: Sequence[object],
    assignment: Sequence[AssignmentScheme],
    *pattern_values: object,
) -> ComponentAssignmentVectorization:
    """Pack multiple component types for one assignment each.

    Select each group's exact membership row from the pattern matrix, then concatenate its value
    block. Matching memberships preserves the assignment's component-sharing structure.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    assignment : Sequence[AssignmentScheme]
        One canonical scheme for each component pattern matrix.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    ComponentAssignmentVectorization
        Packed values grouped first by component and then by input array.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
    """

    ...


def vectors_for_assignment_scheme(
    patterns: object,
    assignment: AssignmentScheme | Sequence[AssignmentScheme],
    *pattern_values: object,
) -> tuple[np.ndarray, ...] | ComponentAssignmentVectorization:
    """Pack values for one assignment per represented component type.

    Select each group's exact membership row from the pattern matrix, then concatenate its value
    block. Matching memberships preserves the assignment's component-sharing structure.

    Single-component inputs preserve the tuple-of-arrays return.  For a
    sequence of component pattern matrices, every pattern-value input must be
    a sequence with one matrix per component and the result is explicitly
    grouped by component.

    Parameters
    ----------
    patterns : object
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    assignment : AssignmentScheme | Sequence[AssignmentScheme]
        One scheme for a single pattern matrix, or one scheme per component.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    tuple[np.ndarray, ...] | ComponentAssignmentVectorization
        Packed input arrays for one component, or a component-indexed
        vectorization aggregate for multiple components.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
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
    """Pack one component's value rows in assignment-group order.

    Match each group membership to one unique binary pattern row. Concatenate its values for each
    input matrix independently. Reject duplicate patterns or memberships absent from the pattern
    matrix.
    """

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
    selected_rows: list[int] | None = None
    for value in pattern_values:
        array = np.asarray(value)
        if array.ndim != 2 or array.shape[0] != binary.shape[0]:
            raise ValueError("pattern values must have one matrix row per pattern")
        if selected_rows is None:
            # Resolve memberships after the first value matrix validates, then reuse the row order.
            selected_rows = []
            for membership in assignment.memberships:
                key = tuple(index in membership for index in range(len(assignment.groups)))
                if key not in row_by_pattern:
                    raise ValueError("assignment membership is absent from the supplied patterns")
                selected_rows.append(row_by_pattern[key])
        blocks = [array[row] for row in selected_rows]
        outputs.append(np.concatenate(blocks) if blocks else np.empty(0, dtype=array.dtype))
    return tuple(outputs)


def _pattern_values_by_component(
    pattern_values: tuple[object, ...],
    number_components: int,
) -> tuple[tuple[object, ...], ...]:
    """Return each value input as a tuple of component matrices.

    Require one outer entry per component and preserve input order. This keeps independent component
    data separate during packing.
    """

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

    Pack every selected scheme independently. If schemes are omitted, generate those whose group
    memberships occur in the supplied pattern rows.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    assignments : Sequence[AssignmentScheme] | None
        Schemes to pack; ``None`` generates every scheme supported by ``patterns``.
    maximum_schemes : int | None, default=100000
        Maximum number of schemes built in memory; ``None`` explicitly disables the guard.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    AssignmentVectorization
        Selected schemes and packed values in assignment order.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
    OverflowError
        Generated or selected assignments exceed maximum_schemes.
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

    Pack every selected scheme independently. If schemes are omitted, generate those whose group
    memberships occur in the supplied pattern rows.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    assignments : object
        Optional schemes grouped by component; ``None`` generates supported schemes.
    maximum_schemes : int | None, default=100000
        Maximum total number of schemes built in memory; ``None`` disables the guard.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    ComponentAssignmentVectorization
        Per-component schemes and packed values in component input order.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
    OverflowError
        Generated or selected assignments exceed maximum_schemes.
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

    Pack every selected scheme independently. If schemes are omitted, generate those whose group
    memberships occur in the supplied pattern rows.

    When ``assignments`` is omitted, every scheme whose memberships exactly
    match rows in ``patterns`` is generated.  Each pattern-value input is
    transformed independently for every scheme.

    Parameters
    ----------
    patterns : object
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    assignments : object
        Optional flat or component-grouped schemes; omitted entries are generated.
    maximum_schemes : int | None, default=100000
        Maximum number of schemes built in memory across returned components; ``None``
        explicitly disables the guard.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    AssignmentVectorization | ComponentAssignmentVectorization
        Arrays indexed first by assignment for one component, or indexed first by component for a
        aggregate for multiple component types.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
    OverflowError
        Generated or selected assignments exceed maximum_schemes.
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
    """Pack one component's values for the selected assignment schemes.

    If schemes are absent or empty, generate schemes supported by the pattern rows. Check the result
    limit, then pack every input matrix independently for each scheme.
    """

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
