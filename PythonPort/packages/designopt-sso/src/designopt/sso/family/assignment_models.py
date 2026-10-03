"""Assignment records and input normalization for product families.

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
    """Zero-based restricted-growth string describing shared variants.

    Attributes
    ----------
    groups : tuple[int, ...]
        Zero-based restricted-growth group labels in variant order.
    """

    groups: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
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

    ``schemes_by_component[i]`` contains every scheme for component type
    ``i``.  The aggregate deliberately distinguishes multiple-component
    semantics from the tuple returned for one component type.

    Attributes
    ----------
    schemes_by_component : tuple[tuple[AssignmentScheme, ...], ...]
        Candidate assignment schemes grouped by component type; the outer
        tuple preserves the input component order.
    """

    schemes_by_component: tuple[tuple[AssignmentScheme, ...], ...]

    @property
    def number_of_components(self) -> int:
        """Return the number of represented component types.

        Returns
        -------
        int
            Number of distinct zero-based component labels in the scheme.
        """

        return len(self.schemes_by_component)


@dataclass(frozen=True, slots=True, eq=False)
class ComponentAssignmentVectorization(ImmutableArrayRecord):
    """Packed assignment values for multiple independent component types.

    Each entry of ``components`` is the ordinary single-component
    :class:`AssignmentVectorization`, retaining the same assignment-major,
    input-minor layout at every level.

    Attributes
    ----------
    components : tuple[AssignmentVectorization, ...]
        Packed assignment results grouped in component-type order, each with
        its own assignment-major, input-minor layout.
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

    Python integers are used throughout so the combinatorial values do not
    silently overflow a fixed-width NumPy integer type.

    Attributes
    ----------
    number : int
        Bell number for the requested set size.
    stirling_row : tuple[int, ...]
        Final Stirling-number row for the requested set size.
    stirling_table : tuple[tuple[int, ...], ...]
        Full triangular Stirling-number table through the requested set size.
    """

    number: int
    stirling_row: tuple[int, ...]
    stirling_table: tuple[tuple[int, ...], ...]


def _is_component_pattern_sequence(value: object) -> bool:
    """Return whether *value* represents multiple pattern matrices."""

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
    """Validate and normalize one binary pattern matrix."""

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
    """Normalize independently supplied component assignment schemes."""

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
    """Validate a flat assignment-scheme sequence."""

    if assignment_schemes is None:
        return None
    entries = tuple(assignment_schemes)
    if any(not isinstance(entry, AssignmentScheme) for entry in entries):
        raise TypeError("assignment_schemes must be a flat AssignmentScheme sequence")
    return tuple(entry for entry in entries if isinstance(entry, AssignmentScheme))
