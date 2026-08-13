"""Combinatorial commonality and assignment-scheme utilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Literal

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class AssignmentScheme:
    """Zero-based restricted-growth string describing shared variants."""

    groups: tuple[int, ...]

    def __post_init__(self) -> None:
        maximum = -1
        for index, group in enumerate(self.groups):
            if group < 0 or group > maximum + 1 or (index == 0 and group != 0):
                raise ValueError("groups must be a zero-based restricted-growth string")
            maximum = max(maximum, group)

    @property
    def number_of_groups(self) -> int:
        return max(self.groups, default=-1) + 1

    @property
    def memberships(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(index for index, value in enumerate(self.groups) if value == group)
            for group in range(self.number_of_groups)
        )


def _validate_nonnegative_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def stirling_numbers(n_elements: int) -> tuple[int, ...]:
    """Return ``S(n, k)`` for every possible number of nonempty groups."""
    _validate_nonnegative_integer(n_elements, "n_elements")
    if n_elements == 0:
        return (1,)
    row = [0] * (n_elements + 1)
    row[0] = 1
    for size in range(1, n_elements + 1):
        previous = row.copy()
        for groups in range(1, size + 1):
            row[groups] = groups * previous[groups] + previous[groups - 1]
        row[0] = 0
    return tuple(row[1:])


def bell_number(n_elements: int) -> int:
    """Return the number of set partitions of ``n_elements``."""
    return sum(stirling_numbers(n_elements))


def all_assignment_schemes(
    n_variants: int,
    *,
    order: Literal["by_groups", "rgs"] = "by_groups",
    maximum_schemes: int | None = 2_000_000,
) -> tuple[AssignmentScheme, ...]:
    """Enumerate set partitions exactly once as restricted-growth strings."""
    _validate_nonnegative_integer(n_variants, "n_variants")
    if order not in ("by_groups", "rgs"):
        raise ValueError("order must be 'by_groups' or 'rgs'")
    count = bell_number(n_variants)
    if maximum_schemes is not None and count > maximum_schemes:
        raise OverflowError(f"enumeration would create {count} assignment schemes")
    if n_variants == 0:
        return (AssignmentScheme(()),)
    schemes: list[AssignmentScheme] = []

    def visit(prefix: tuple[int, ...], maximum: int) -> None:
        if len(prefix) == n_variants:
            schemes.append(AssignmentScheme(prefix))
            return
        for candidate in range(maximum + 2):
            visit((*prefix, candidate), max(maximum, candidate))

    visit((0,), 0)
    if order == "by_groups":
        schemes.sort(key=lambda scheme: (scheme.number_of_groups, scheme.groups))
    return tuple(schemes)


def all_binary_vectors(n_elements: int, n_ones: int) -> BoolArray:
    """Enumerate binary rows with exactly ``n_ones`` active entries."""
    _validate_nonnegative_integer(n_elements, "n_elements")
    _validate_nonnegative_integer(n_ones, "n_ones")
    if n_ones > n_elements:
        return np.empty((0, n_elements), dtype=np.bool_)
    rows = list(combinations(range(n_elements), n_ones))
    result = np.zeros((len(rows), n_elements), dtype=np.bool_)
    for row, active in enumerate(rows):
        result[row, list(active)] = True
    return result


def all_commonality_patterns(
    n_variants: int,
    *,
    exclude_singletons: bool = False,
    sort_by_shared_count: bool = True,
) -> BoolArray:
    """Enumerate nonempty binary sharing patterns."""
    _validate_nonnegative_integer(n_variants, "n_variants")
    patterns = np.asarray(list(product((False, True), repeat=n_variants)), dtype=np.bool_)
    if patterns.size == 0:
        return np.empty((0, 0), dtype=np.bool_)
    minimum = 1 if exclude_singletons else 0
    patterns = patterns[np.sum(patterns, axis=1) > minimum]
    if sort_by_shared_count:
        order = np.argsort(-np.sum(patterns, axis=1), kind="stable")
        patterns = patterns[order]
    return patterns


def restricted_assignment_schemes(
    allowed_patterns: BoolArray,
    *,
    order: Literal["by_groups", "rgs"] = "by_groups",
) -> tuple[AssignmentScheme, ...]:
    """Generate only schemes whose every membership is explicitly allowed."""
    patterns = np.asarray(allowed_patterns, dtype=np.bool_)
    if patterns.ndim != 2:
        raise ValueError("allowed_patterns must be a two-dimensional binary matrix")
    if patterns.shape[1] == 0:
        return (AssignmentScheme(()),)
    allowed = {tuple(np.flatnonzero(row).tolist()) for row in patterns if np.any(row)}
    result = tuple(
        scheme
        for scheme in all_assignment_schemes(patterns.shape[1], order=order)
        if all(membership in allowed for membership in scheme.memberships)
    )
    return result


def canonicalize_assignment(groups: IntArray) -> AssignmentScheme:
    """Relabel arbitrary group identifiers in first-occurrence order."""
    values = np.asarray(groups, dtype=np.int64).reshape(-1)
    mapping: dict[int, int] = {}
    canonical: list[int] = []
    for value in values.tolist():
        if value not in mapping:
            mapping[value] = len(mapping)
        canonical.append(mapping[value])
    return AssignmentScheme(tuple(canonical))
