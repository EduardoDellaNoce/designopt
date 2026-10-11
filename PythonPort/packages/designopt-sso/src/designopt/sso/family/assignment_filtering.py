"""Select product-family assignments that satisfy commonality restrictions.

Valid listed patterns permit their selected variants to share a component.
They do not force sharing.
Invalid listed patterns prohibit that sharing. If unspecified patterns are invalid, unlisted
nonsingleton subsets also prohibit sharing.
The pruned search rejects invalid partial groups before it constructs complete assignments.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np

from designopt.core.arrays import BoolArray
from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_PATTERNS,
    DEFAULT_MAXIMUM_SCHEMES,
    OrderMode,
    _enforce_work_limit,
    _normalize_order_mode,
    _validate_work_limit,
)
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    ComponentAssignmentSchemes,
    _assignments_by_component,
    _flat_assignment_schemes,
    _is_component_pattern_sequence,
    _pattern_matrix,
)
from designopt.sso.regions.base import _binary_labels


@overload
def assignment_schemes_from_commonality(
    patterns: BoolArray,
    *,
    is_valid: object | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    unspecified_are_invalid: bool = True,
    cadence_removal: int = 10,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_states: int | None = 1_000_000,
) -> tuple[AssignmentScheme, ...]:
    """Filter assignment schemes for one component type.

    A sharing pattern is satisfied when its selected variants all have one group label.
    A valid listed pattern permits this sharing. Those variants may instead use different groups.
    Invalid patterns reject any assignment containing that shared subset. If unspecified patterns
    are invalid, every nonsingleton subset inside a group must also be listed.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    is_valid : object | None
        Optional Boolean mask selecting valid commonality patterns.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Candidate schemes to filter; ``None`` or an empty sequence enumerates all.
    unspecified_are_invalid : bool
        If true, reject schemes satisfying any unlisted nonsingleton pattern;
        if false, unlisted patterns impose no restriction.
    cadence_removal : int
        Positive batch-cadence value. It does not change the filtering result.
    order : Literal['by_groups', 'rgs']
        Ordering used when candidate schemes must be generated automatically.
    maximum_schemes : int | None, default=100000
        Maximum retained result count; ``None`` disables this limit.
    maximum_patterns : int | None, default=100000
        Maximum pattern work count; ``None`` explicitly disables the guard.
    maximum_states : int | None, default=1000000
        Maximum processed partial assignments when generating candidates, or supplied
        candidate count when filtering them. This work cap is independent of retained results.
        ``None`` disables this limit.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Candidate schemes that satisfy the valid/invalid pattern restrictions.

    Raises
    ------
    TypeError
        Component collections or supplied assignment entries have incompatible types.
    ValueError
        Pattern, validity, assignment, cadence, order, or cap inputs are invalid.
    OverflowError
        Pattern work, candidate work, or retained results exceed a configured cap.
    """

    ...


@overload
def assignment_schemes_from_commonality(
    patterns: Sequence[object],
    *,
    is_valid: object | None = None,
    assignment_schemes: ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    unspecified_are_invalid: bool = True,
    cadence_removal: int = 10,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_states: int | None = 1_000_000,
) -> ComponentAssignmentSchemes:
    """Filter assignment schemes for multiple component types.

    A sharing pattern is satisfied when its selected variants all have one group label.
    A valid listed pattern permits this sharing. Those variants may instead use different groups.
    Invalid patterns reject any assignment containing that shared subset. If unspecified patterns
    are invalid, every nonsingleton subset inside a group must also be listed.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    is_valid : object | None
        Optional Boolean mask selecting valid commonality patterns.
    assignment_schemes : object
        Optional candidate schemes grouped by component; omitted entries are
        generated automatically.
    unspecified_are_invalid : bool
        If true, reject schemes satisfying any unlisted nonsingleton pattern;
        if false, unlisted patterns impose no restriction.
    cadence_removal : int
        Positive batch-cadence value. It does not change the filtering result.
    order : Literal['by_groups', 'rgs']
        Ordering used when candidate schemes must be generated automatically.
    maximum_schemes : int | None, default=100000
        Maximum retained result count across components; ``None`` disables this limit.
    maximum_patterns : int | None, default=100000
        Maximum aggregate pattern work count; ``None`` disables the guard.
    maximum_states : int | None, default=1000000
        Per-component cap on processed partial assignments or supplied candidates.
        This work cap is independent of retained results. ``None`` disables it.

    Returns
    -------
    ComponentAssignmentSchemes
        Filtered schemes grouped in the same order as the component patterns.

    Raises
    ------
    TypeError
        Component collections or supplied assignment entries have incompatible types.
    ValueError
        Pattern, validity, assignment, cadence, order, or cap inputs are invalid.
    OverflowError
        Pattern work, candidate work, or retained results exceed a configured cap.
    """

    ...


def assignment_schemes_from_commonality(
    patterns: object,
    *,
    is_valid: object | None = None,
    assignment_schemes: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    unspecified_are_invalid: bool = True,
    cadence_removal: int = 10,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_states: int | None = 1_000_000,
) -> tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes:
    """Filter assignment schemes using valid and invalid sharing patterns.

    A sharing pattern is satisfied when its selected variants all have one group label.
    A valid listed pattern permits this sharing. Those variants may instead use different groups.
    Invalid patterns reject any assignment containing that shared subset. If unspecified patterns
    are invalid, every nonsingleton subset inside a group must also be listed.

    A pattern is satisfied when all selected product variants use the same
    component variant.  Patterns marked invalid therefore reject an assignment.
    When ``unspecified_are_invalid`` is true, every non-singleton sharing pattern
    not listed in *patterns* is also rejected.  ``cadence_removal`` has no effect:
    filtering that builds the complete result has the same output regardless of cadence.

    Parameters
    ----------
    patterns : object
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    is_valid : object | None
        Optional Boolean mask selecting valid commonality patterns.
    assignment_schemes : object
        Candidate schemes for one or multiple component types; ``None``
        requests automatic enumeration.
    unspecified_are_invalid : bool
        If true, reject schemes satisfying any unlisted nonsingleton pattern;
        if false, unlisted patterns impose no restriction.
    cadence_removal : int
        Positive batch-cadence value. It does not change the filtering result.
    order : Literal['by_groups', 'rgs']
        Ordering used when candidate schemes must be generated automatically.
    maximum_schemes : int | None, default=100000
        Maximum retained result count across returned components; ``None`` disables this limit.
    maximum_patterns : int | None, default=100000
        Maximum pattern work count across returned components; ``None``
        explicitly disables the guard.
    maximum_states : int | None, default=1000000
        Maximum processed partial assignments per component when generating candidates.
        With supplied candidates, bound their count before filtering instead.
        This work cap is independent of retained results. ``None`` disables it.

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Filtered flat schemes for one component or a component-indexed aggregate.

    Raises
    ------
    TypeError
        Component collections or supplied assignment entries have incompatible types.
    ValueError
        Pattern, validity, assignment, cadence, order, or cap inputs are invalid.
    OverflowError
        Pattern work, candidate work, or retained results exceed a configured cap.
    """

    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    maximum_states = _validate_work_limit(maximum_states, "maximum_states")
    if _is_component_pattern_sequence(patterns):
        assert isinstance(patterns, Sequence)
        component_patterns = tuple(patterns)
        validity = _validity_by_component(is_valid, len(component_patterns))
        candidates = _assignments_by_component(
            assignment_schemes,
            len(component_patterns),
        )
        results: list[tuple[AssignmentScheme, ...]] = []
        remaining_schemes = maximum_schemes
        remaining_patterns = maximum_patterns
        for index, component_pattern in enumerate(component_patterns):
            result = _assignment_schemes_from_commonality_single(
                component_pattern,
                is_valid=validity[index],
                assignment_schemes=candidates[index],
                unspecified_are_invalid=unspecified_are_invalid,
                cadence_removal=cadence_removal,
                order=order,
                maximum_schemes=remaining_schemes,
                maximum_patterns=remaining_patterns,
                maximum_states=maximum_states,
            )
            results.append(result)
            if remaining_schemes is not None:
                remaining_schemes -= len(result)
            if remaining_patterns is not None:
                remaining_patterns -= np.asarray(component_pattern).shape[0]
        return ComponentAssignmentSchemes(tuple(results))
    if isinstance(assignment_schemes, ComponentAssignmentSchemes):
        raise TypeError("single-component patterns require a flat assignment sequence")
    return _assignment_schemes_from_commonality_single(
        patterns,
        is_valid=is_valid,
        assignment_schemes=_flat_assignment_schemes(assignment_schemes),
        unspecified_are_invalid=unspecified_are_invalid,
        cadence_removal=cadence_removal,
        order=order,
        maximum_schemes=maximum_schemes,
        maximum_patterns=maximum_patterns,
        maximum_states=maximum_states,
    )


def _validity_by_component(
    is_valid: object | None,
    number_components: int,
) -> tuple[object | None, ...]:
    """Return a validity input for each component.

    Repeat a shared vector or preserve component-specific entries. Empty inputs become None, which
    marks every supplied pattern valid. Reject a component count mismatch.
    """

    if is_valid is None:
        return (None,) * number_components
    if isinstance(is_valid, np.ndarray):
        if is_valid.size == 0:
            return (None,) * number_components
        if is_valid.ndim == 1:
            return (is_valid,) * number_components
        if is_valid.ndim == 2 and is_valid.shape[0] == number_components:
            return tuple(is_valid[index] for index in range(number_components))
        raise ValueError("is_valid must be shared or contain one vector per component")
    if not isinstance(is_valid, Sequence) or isinstance(is_valid, (str, bytes)):
        raise TypeError("is_valid must be an array or a sequence of arrays")
    entries = tuple(is_valid)
    if not entries:
        return (None,) * number_components
    if all(isinstance(value, (bool, np.bool_)) for value in entries):
        shared = np.asarray(entries, dtype=np.bool_)
        return (shared,) * number_components
    if len(entries) == 1:
        return entries * number_components
    if len(entries) != number_components:
        raise ValueError("is_valid must contain one entry per component type")
    return entries


def _assignment_schemes_from_commonality_single(
    patterns: object,
    *,
    is_valid: object | None,
    assignment_schemes: Sequence[AssignmentScheme] | None,
    unspecified_are_invalid: bool,
    cadence_removal: int,
    order: OrderMode,
    maximum_schemes: int | None,
    maximum_patterns: int | None,
    maximum_states: int | None,
) -> tuple[AssignmentScheme, ...]:
    """Return one component's assignments that satisfy sharing restrictions.

    If candidates are absent, prune invalid partial groups during generation. Otherwise test the
    supplied candidates. A group cannot contain a forbidden sharing subset; optional
    unspecified-pattern restrictions also apply.
    """

    if (
        isinstance(cadence_removal, bool)
        or not isinstance(cadence_removal, int)
        or cadence_removal <= 0
    ):
        raise ValueError("cadence_removal must be a positive integer")

    binary = _pattern_matrix(patterns)
    if binary.size == 0:
        return ()
    _enforce_work_limit(binary.shape[0], maximum_patterns, "commonality filtering")
    if is_valid is None:
        valid = np.ones(binary.shape[0], dtype=np.bool_)
    else:
        valid = (
            np.ones(binary.shape[0], dtype=np.bool_)
            if np.asarray(is_valid).size == 0
            else _binary_labels(is_valid, binary.shape[0], "is_valid")
        )
        if valid.size == 0:
            valid = np.ones(binary.shape[0], dtype=np.bool_)
        if valid.shape != (binary.shape[0],):
            raise ValueError("is_valid must contain one flag per pattern")
    invalid = [row for row in binary[~valid]]
    if assignment_schemes is None or len(assignment_schemes) == 0:
        groups = _pruned_commonality_schemes(
            binary, valid, unspecified_are_invalid, maximum_schemes, maximum_states
        )
        if _normalize_order_mode(order) == "by_groups":
            groups.sort(key=lambda labels: (max(labels, default=-1) + 1, labels))
        return tuple(AssignmentScheme(group) for group in groups)
    candidates = tuple(assignment_schemes)
    _enforce_work_limit(len(candidates), maximum_states, "assignment filtering states")
    specified = {tuple(np.flatnonzero(row)) for row in binary} if unspecified_are_invalid else set()
    minimal_invalid: list[BoolArray] = []
    for pattern in sorted(invalid, key=lambda row: int(np.sum(row))):
        if not any(np.all(previous <= pattern) for previous in minimal_invalid):
            minimal_invalid.append(np.asarray(pattern, dtype=np.bool_))

    def allowed(scheme: AssignmentScheme) -> bool:
        """Return whether an assignment satisfies the requested restrictions.

        Parameters
        ----------
        scheme : AssignmentScheme
            Canonical assignment scheme whose grouped vectors are constructed.

        Returns
        -------
        bool
            ``True`` when no minimal invalid pattern is contained within a
            single assignment group.
        """
        if unspecified_are_invalid:
            for members in scheme.memberships:
                member_set = set(members)
                required = 2 ** len(members) - len(members) - 1
                listed = sum(
                    len(pattern) > 1 and set(pattern) <= member_set for pattern in specified
                )
                if listed != required:
                    return False
        for pattern in minimal_invalid:
            indices = np.flatnonzero(pattern)
            if indices.size <= 1 or len({scheme.groups[index] for index in indices}) == 1:
                return False
        return True

    for scheme in candidates:
        if len(scheme.groups) != binary.shape[1]:
            raise ValueError("assignment width must match commonality-pattern width")
    result = tuple(scheme for scheme in candidates if allowed(scheme))
    _enforce_work_limit(len(result), maximum_schemes, "assignment filtering results")
    return result


def _pruned_commonality_schemes(
    patterns: BoolArray,
    valid: BoolArray,
    unspecified_are_invalid: bool,
    maximum_schemes: int | None,
    maximum_states: int | None,
) -> list[tuple[int, ...]]:
    """Generate complete assignments while rejecting invalid partial groups.

    Maintain partial group memberships in a depth-first stack. Reject a group when it contains a
    forbidden subset or omits a required listed subset. Check explored-state and emitted-result
    limits separately. This avoids storing every partition counted by the Bell number.
    """
    n_variants = patterns.shape[1]
    invalid = [frozenset(np.flatnonzero(row).tolist()) for row in patterns[~valid]]
    specified = {frozenset(np.flatnonzero(row).tolist()) for row in patterns}
    groups: list[tuple[int, ...]] = []
    stack: list[tuple[tuple[int, ...], tuple[frozenset[int], ...]]] = [((), ())]
    states = 0
    while stack:
        labels, members = stack.pop()
        states += 1
        _enforce_work_limit(states, maximum_states, "assignment filtering states")
        if len(labels) == n_variants:
            _enforce_work_limit(len(groups) + 1, maximum_schemes, "assignment filtering results")
            groups.append(labels)
            continue
        variant = len(labels)
        for group in reversed(range(len(members) + 1)):
            selected = members[group] | {variant} if group < len(members) else frozenset({variant})
            if any(pattern <= selected for pattern in invalid):
                continue
            if unspecified_are_invalid:
                required = 2 ** len(selected) - len(selected) - 1
                listed = sum(len(pattern) > 1 and pattern <= selected for pattern in specified)
                if listed != required:
                    continue
            updated = list(members)
            if group == len(members):
                updated.append(selected)
            else:
                updated[group] = selected
            stack.append(((*labels, group), tuple(updated)))
    return groups
