"""Store product-family assignments and normalize their inputs.

An assignment gives each product variant a group label. Variants with the same label share a
component design.
Normalized labels follow their first appearance, so equivalent labelings represent the same
grouping.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import BoolArray, ImmutableArrayRecord


@dataclass(frozen=True, slots=True)
class AssignmentScheme:
    """Store product-variant groups as a zero-based restricted-growth string.

    Variants with equal labels share one component design. The first label is zero.
    Each later label can be at most one greater than the largest preceding label.
    This rule assigns groups by first appearance and avoids equivalent alternative labelings.

    Attributes
    ----------
    groups : tuple[int, ...]
        Zero-based restricted-growth group labels in variant order.

    Raises
    ------
    ValueError
        Labels are Boolean, noninteger, negative, or violate restricted-growth order.
    """

    groups: tuple[int, ...]

    def __post_init__(self) -> None:
        """Normalize integer labels and validate their restricted-growth order.

        Reject Boolean, negative, or skipped group labels. Start at zero and permit only an existing
        label or the next label. This preserves one canonical representation for each partition.
        """
        if any(
            isinstance(group, (bool, np.bool_)) or not isinstance(group, (int, np.integer))
            for group in self.groups
        ):
            raise ValueError("groups must contain integer labels")
        object.__setattr__(self, "groups", tuple(int(group) for group in self.groups))
        maximum = -1
        for index, group in enumerate(self.groups):
            if group < 0 or group > maximum + 1 or (index == 0 and group != 0):
                raise ValueError("groups must be a zero-based restricted-growth string")
            maximum = max(maximum, group)

    @property
    def number_of_groups(self) -> int:
        """Return the number of distinct canonical assignment groups.

        Returns
        -------
        int
            Number of labels, or zero for an empty assignment.
        """
        return max(self.groups, default=-1) + 1

    @property
    def memberships(self) -> tuple[tuple[int, ...], ...]:
        """Return variant-index tuples grouped by canonical assignment label.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            One tuple of zero-based variant indices per group.
        """
        return tuple(
            tuple(index for index, value in enumerate(self.groups) if value == group)
            for group in range(self.number_of_groups)
        )


@dataclass(frozen=True, slots=True, eq=False)
class AssignmentVectorization(ImmutableArrayRecord):
    """Packed pattern-row values for one or more assignment schemes.

    Each assignment selects matching sharing-pattern rows. The result preserves separate inputs
    rather than combining their value matrices.

    ``values_by_assignment[i][j]`` is the packed value vector for assignment
    ``i`` and input value matrix ``j``.  This explicit result model covers the
    helper's automatic scheme generation and multiple-input behavior
    without changing the compact single-assignment helper.

    Attributes
    ----------
    assignments : tuple[AssignmentScheme, ...]
        Canonical schemes in the same outer order as ``values_by_assignment``.
    values_by_assignment : tuple[tuple[np.ndarray, ...], ...]
        Packed arrays indexed first by assignment and then by input array.
    """

    assignments: tuple[AssignmentScheme, ...]
    values_by_assignment: tuple[tuple[np.ndarray, ...], ...]


@dataclass(frozen=True, slots=True)
class ComponentAssignmentSchemes:
    """Independent assignment schemes for multiple component types.

    Keep a separate scheme sequence for each component type. Components can therefore enumerate
    different sharing choices while preserving their input order.
    Construction copies nested sequences to tuples and requires AssignmentScheme entries.
    Later caller-list edits cannot change the stored collection.

    ``schemes_by_component[i]`` contains every scheme for component type
    ``i``.  The aggregate deliberately distinguishes multiple-component
    semantics from the tuple returned for one component type.

    Attributes
    ----------
    schemes_by_component : tuple[tuple[AssignmentScheme, ...], ...]
        Candidate assignment schemes grouped by component type; the outer
        tuple preserves the input component order.

    Raises
    ------
    TypeError
        A component entry is not an AssignmentScheme or a nested sequence is invalid.
    """

    schemes_by_component: tuple[tuple[AssignmentScheme, ...], ...]

    def __post_init__(self) -> None:
        """Own immutable component sequences and require validated assignment values.

        Copy each accepted sequence to a tuple. Caller list edits then cannot
        change this record. Each stored entry must be an AssignmentScheme.
        """
        components = tuple(tuple(component) for component in self.schemes_by_component)
        if any(
            not isinstance(scheme, AssignmentScheme)
            for component in components
            for scheme in component
        ):
            raise TypeError("schemes_by_component must contain AssignmentScheme values")
        object.__setattr__(self, "schemes_by_component", components)

    @property
    def number_of_components(self) -> int:
        """Return the number of represented component types.

        Returns
        -------
        int
            Number of represented component types in input order.
        """

        return len(self.schemes_by_component)


@dataclass(frozen=True, slots=True, eq=False)
class ComponentAssignmentVectorization(ImmutableArrayRecord):
    """Packed assignment values for multiple independent component types.

    Store one packed result per component in input order. Each component keeps its own assignment
    and value-input indices.

    Each entry of ``components`` is the ordinary single-component
    :class:`AssignmentVectorization`, retaining the same indexed first by assignment,
    indexed next by input array layout at every level.

    Attributes
    ----------
    components : tuple[AssignmentVectorization, ...]
        Packed assignment results grouped in component-type order, each with
        its own indexed first by assignment, then by input array layout.
    """

    components: tuple[AssignmentVectorization, ...]

    @property
    def assignments(self) -> ComponentAssignmentSchemes:
        """Return the assignment schemes represented by each component.

        Returns
        -------
        ComponentAssignmentSchemes
            Schemes grouped by component type in ``components`` order.
        """

        return ComponentAssignmentSchemes(
            tuple(component.assignments for component in self.components)
        )


@dataclass(frozen=True, slots=True)
class BellNumberResult:
    """Bell number together with its final Stirling row and complete table.

    A Bell number counts all partitions of a labeled set. Stirling numbers count partitions into a
    fixed number of nonempty groups; summing the final row gives the Bell number.

    Python integers are used throughout so the combinatorial values do not
    silently overflow a fixed-width NumPy integer type.

    Attributes
    ----------
    number : int
        Bell number for the requested set size.
    stirling_row : tuple[int, ...]
        Final Stirling-number row for the requested set size.
    stirling_table : tuple[tuple[int, ...], ...]
        Stirling-number table through the requested set size, with zero-padded rows.
    """

    number: int
    stirling_row: tuple[int, ...]
    stirling_table: tuple[tuple[int, ...], ...]


def _is_component_pattern_sequence(value: object) -> bool:
    """Return whether the input represents separate component pattern matrices.

    Treat a two-dimensional numeric sequence as one matrix. Treat other nonstring sequences as
    component collections. This separates one sharing-pattern matrix from a list of independent
    component types.
    """

    if isinstance(value, (np.ndarray, str, bytes)):
        return False
    if not isinstance(value, Sequence):
        return False
    try:
        array = np.asarray(value)
    except ValueError:
        return True
    return array.ndim != 2


def _pattern_matrix(value: object, name: str = "patterns") -> BoolArray:
    """Return a Boolean matrix after validating binary pattern values.

    Require two dimensions and values equal to zero or one. Each row then represents a sharing
    subset with one Boolean entry per variant.
    """

    patterns = np.asarray(value)
    if (
        patterns.ndim != 2
        or patterns.dtype.kind not in "biuf"
        or np.any((patterns != 0) & (patterns != 1))
    ):
        raise ValueError(f"{name} must be a two-dimensional binary matrix")
    return np.asarray(patterns, dtype=np.bool_)


def _assignments_by_component(
    assignment_schemes: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None,
    number_components: int,
) -> tuple[Sequence[AssignmentScheme] | None, ...]:
    """Return one assignment-sequence entry for each component type.

    Preserve None for components that require automatic generation. Reject a flat assignment list
    for multiple components. The outer sequence must match component order.
    """

    if assignment_schemes is None:
        return (None,) * number_components
    if isinstance(assignment_schemes, ComponentAssignmentSchemes):
        entries: tuple[Sequence[AssignmentScheme] | None, ...] = (
            assignment_schemes.schemes_by_component
        )
    else:
        raw = tuple(assignment_schemes)
        if raw and isinstance(raw[0], AssignmentScheme):
            raise ValueError(
                "multi-component patterns require one assignment sequence per component"
            )
        entries_list: list[Sequence[AssignmentScheme] | None] = []
        for index, entry in enumerate(raw):
            if entry is None:
                entries_list.append(None)
            elif isinstance(entry, Sequence):
                flat = _flat_assignment_schemes(entry)
                entries_list.append(flat if flat else None)
            else:
                raise TypeError(
                    f"assignment_schemes[{index}] must be an assignment sequence or None"
                )
        entries = tuple(entries_list)
    if len(entries) != number_components:
        raise ValueError("assignment_schemes must contain one entry per component type")
    return entries


def _flat_assignment_schemes(
    assignment_schemes: Sequence[AssignmentScheme]
    | Sequence[Sequence[AssignmentScheme] | None]
    | None,
) -> tuple[AssignmentScheme, ...] | None:
    """Return a validated flat tuple of AssignmentScheme objects.

    Preserve None when schemes were not supplied. Reject nested or nonassignment entries so one
    component receives a single assignment sequence.
    """

    if assignment_schemes is None:
        return None
    entries = tuple(assignment_schemes)
    if any(not isinstance(entry, AssignmentScheme) for entry in entries):
        raise TypeError("assignment_schemes must be a flat AssignmentScheme sequence")
    return tuple(entry for entry in entries if isinstance(entry, AssignmentScheme))
