"""Commonality-based assignment filtering for product families.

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
    _validate_work_limit,
    all_assignment_schemes,
    all_commonality_patterns,
)
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    ComponentAssignmentSchemes,
    _assignments_by_component,
    _flat_assignment_schemes,
    _is_component_pattern_sequence,
    _pattern_matrix,
)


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
) -> tuple[AssignmentScheme, ...]:
    """Filter assignment schemes for one component type.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    is_valid : object | None
        Optional Boolean mask selecting valid commonality patterns.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Candidate schemes to filter; ``None`` or an empty sequence enumerates all.
    unspecified_are_invalid : bool
        If true, reject schemes satisfying any unlisted nonsingleton pattern;
        if false, unlisted patterns impose no restriction.
    cadence_removal : int
        Compatibility batch cadence; eager Python filtering preserves the
        same result for every nonnegative value.
    order : Literal['by_groups', 'rgs']
        Ordering used when candidate schemes must be generated automatically.
    maximum_schemes : int | None, default=100000
        Maximum eager scheme count; ``None`` explicitly disables the guard.
    maximum_patterns : int | None, default=100000
        Maximum pattern work count; ``None`` explicitly disables the guard.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Candidate schemes that satisfy the valid/invalid pattern restrictions.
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
) -> ComponentAssignmentSchemes:
    """Filter assignment schemes for multiple component types.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    is_valid : object | None
        Optional Boolean mask selecting valid commonality patterns.
    assignment_schemes : object
        Optional candidate schemes grouped by component; omitted entries are
        generated automatically.
    unspecified_are_invalid : bool
        If true, reject schemes satisfying any unlisted nonsingleton pattern;
        if false, unlisted patterns impose no restriction.
    cadence_removal : int
        Compatibility batch cadence; eager Python filtering preserves the
        same result for every nonnegative value.
    order : Literal['by_groups', 'rgs']
        Ordering used when candidate schemes must be generated automatically.
    maximum_schemes : int | None, default=100000
        Maximum aggregate eager scheme count; ``None`` disables the guard.
    maximum_patterns : int | None, default=100000
        Maximum aggregate pattern work count; ``None`` disables the guard.

    Returns
    -------
    ComponentAssignmentSchemes
        Filtered schemes grouped in the same order as the component patterns.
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
) -> tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes:
    """Filter assignment schemes using valid and invalid sharing patterns.

    A pattern is satisfied when all selected product variants use the same
    component variant.  Patterns marked invalid therefore reject an assignment.
    When ``unspecified_are_invalid`` is true, every non-singleton sharing pattern
    not listed in *patterns* is also rejected.  ``cadence_removal`` has no effect:
    eager filtering has the same output regardless of cadence.

    Parameters
    ----------
    patterns : object
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    is_valid : object | None
        Optional Boolean mask selecting valid commonality patterns.
    assignment_schemes : object
        Candidate schemes for one or multiple component types; ``None``
        requests automatic enumeration.
    unspecified_are_invalid : bool
        If true, reject schemes satisfying any unlisted nonsingleton pattern;
        if false, unlisted patterns impose no restriction.
    cadence_removal : int
        Compatibility batch cadence; eager Python filtering preserves the
        same result for every nonnegative value.
    order : Literal['by_groups', 'rgs']
        Ordering used when candidate schemes must be generated automatically.
    maximum_schemes : int | None, default=100000
        Maximum eager scheme count across returned components; ``None``
        explicitly disables the guard.
    maximum_patterns : int | None, default=100000
        Maximum pattern work count across returned components; ``None``
        explicitly disables the guard.

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Filtered flat schemes for one component or a component-indexed aggregate.
    """

    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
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
    )


def _validity_by_component(
    is_valid: object | None,
    number_components: int,
) -> tuple[object | None, ...]:
    """Normalize shared or per-component validity arrays."""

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
) -> tuple[AssignmentScheme, ...]:
    """Filter assignment schemes for one component type."""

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
        valid = np.asarray(is_valid, dtype=np.bool_)
        if valid.size == 0:
            valid = np.ones(binary.shape[0], dtype=np.bool_)
        if valid.shape != (binary.shape[0],):
            raise ValueError("is_valid must contain one flag per pattern")
    candidates = (
        tuple(assignment_schemes)
        if assignment_schemes is not None and len(assignment_schemes) > 0
        else all_assignment_schemes(
            binary.shape[1],
            order=order,
            maximum_schemes=maximum_schemes,
        )
    )
    _enforce_work_limit(len(candidates), maximum_schemes, "assignment filtering")
    invalid = [row for row in binary[~valid]]
    if unspecified_are_invalid:
        specified = {tuple(bool(entry) for entry in row) for row in binary}
        invalid.extend(
            row
            for row in all_commonality_patterns(
                binary.shape[1],
                exclude_singletons=True,
                sort_by_shared_count=False,
                maximum_patterns=maximum_patterns,
            )
            if tuple(bool(entry) for entry in row) not in specified
        )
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
        for pattern in minimal_invalid:
            indices = np.flatnonzero(pattern)
            if indices.size <= 1:
                if scheme.number_of_groups == len(scheme.groups):
                    return False
            elif len({scheme.groups[index] for index in indices}) == 1:
                return False
        return True

    for scheme in candidates:
        if len(scheme.groups) != binary.shape[1]:
            raise ValueError("assignment width must match commonality-pattern width")
    return tuple(scheme for scheme in candidates if allowed(scheme))
