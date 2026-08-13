"""Combinatorial commonality and assignment-scheme utilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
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


@dataclass(frozen=True, slots=True)
class AssignmentVectorization:
    """Packed pattern-row values for one or more assignment schemes.

    ``values_by_assignment[i][j]`` is the packed value vector for assignment
    ``i`` and input value matrix ``j``.  This explicit result model covers the
    helper's automatic scheme generation and multiple-input behavior
    without changing the compact single-assignment helper.
    """

    assignments: tuple[AssignmentScheme, ...]
    values_by_assignment: tuple[tuple[np.ndarray, ...], ...]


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
    maximum_schemes: int | None = None,
) -> tuple[AssignmentScheme, ...]:
    """Enumerate set partitions exactly once as restricted-growth strings.

    Set ``maximum_schemes`` to impose an application-specific memory guard.
    The default is unlimited.
    """
    _validate_nonnegative_integer(n_variants, "n_variants")
    if order not in ("by_groups", "rgs"):
        raise ValueError("order must be 'by_groups' or 'rgs'")
    if maximum_schemes is not None and (
        isinstance(maximum_schemes, bool)
        or not isinstance(maximum_schemes, int)
        or maximum_schemes <= 0
    ):
        raise ValueError("maximum_schemes must be a positive integer or None")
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


def increase_binary_cardinality(binary_vectors: object) -> BoolArray:
    """Return unique rows formed by activating one additional entry.

    Every input row must have the same number of active entries.  Ordering is
    deterministic and follows descending binary-row order.
    """

    values = np.asarray(binary_vectors)
    if values.ndim != 2 or np.any((values != 0) & (values != 1)):
        raise ValueError("binary_vectors must be a two-dimensional binary matrix")
    vectors = np.asarray(values, dtype=np.bool_)
    if vectors.shape[0] == 0:
        return np.empty((0, vectors.shape[1]), dtype=np.bool_)
    vectors = np.unique(vectors, axis=0)
    cardinality = np.sum(vectors, axis=1)
    if np.any(cardinality != cardinality[0]):
        raise ValueError("all binary-vector rows must have the same cardinality")
    if cardinality[0] == vectors.shape[1]:
        return np.empty((0, vectors.shape[1]), dtype=np.bool_)
    expanded: set[tuple[bool, ...]] = set()
    for vector in vectors:
        for index in np.flatnonzero(~vector):
            candidate = vector.copy()
            candidate[index] = True
            expanded.add(tuple(bool(value) for value in candidate))
    return np.asarray(sorted(expanded, reverse=True), dtype=np.bool_)


def canonicalize_assignment_with_arrays(
    groups: object,
    *grouped_arrays: object,
) -> tuple[AssignmentScheme, tuple[np.ndarray, ...]]:
    """Canonicalize group labels and reorder matching block-column arrays.

    Each additional array is interpreted as equal-width blocks indexed by the
    original group labels.  The returned blocks follow first-appearance order.
    Arbitrary leading dimensions are preserved.
    """

    values = np.asarray(groups)
    if values.ndim != 1 or values.size == 0 or np.iscomplexobj(values):
        raise ValueError("groups must be a nonempty one-dimensional real array")
    numeric = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(numeric)) or not np.array_equal(numeric, np.rint(numeric)):
        raise ValueError("groups must contain finite integer labels")
    integer = np.asarray(numeric, dtype=np.int64)
    unique = tuple(dict.fromkeys(integer.tolist()))
    assignment = canonicalize_assignment(integer)
    reordered: list[np.ndarray] = []
    for value in grouped_arrays:
        array = np.asarray(value)
        if array.ndim == 0 or array.shape[-1] % len(unique) != 0:
            raise ValueError("grouped array columns must divide evenly by the group count")
        width = array.shape[-1] // len(unique)
        output = np.empty_like(array)
        for new_group, old_group in enumerate(unique):
            if old_group < 0 or old_group >= len(unique):
                raise ValueError("group labels must index the supplied array blocks from zero")
            old_slice = slice(old_group * width, (old_group + 1) * width)
            new_slice = slice(new_group * width, (new_group + 1) * width)
            output[..., new_slice] = array[..., old_slice]
        reordered.append(output)
    return assignment, tuple(reordered)


def assignment_schemes_from_commonality(
    patterns: object,
    *,
    is_valid: object | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    unspecified_are_invalid: bool = True,
    cadence_removal: int = 10,
    order: Literal["by_groups", "rgs"] = "by_groups",
) -> tuple[AssignmentScheme, ...]:
    """Filter assignment schemes using valid and invalid sharing patterns.

    A pattern is satisfied when all selected product variants use the same
    component variant.  Patterns marked invalid therefore reject an assignment.
    When ``unspecified_are_invalid`` is true, every non-singleton sharing pattern
    not listed in *patterns* is also rejected.  ``cadence_removal`` has no effect:
    eager filtering has the same output regardless of cadence.
    """

    if (
        isinstance(cadence_removal, bool)
        or not isinstance(cadence_removal, int)
        or cadence_removal <= 0
    ):
        raise ValueError("cadence_removal must be a positive integer")

    values = np.asarray(patterns)
    if values.ndim != 2 or np.any((values != 0) & (values != 1)):
        raise ValueError("patterns must be a two-dimensional binary matrix")
    binary = np.asarray(values, dtype=np.bool_)
    if is_valid is None:
        valid = np.ones(binary.shape[0], dtype=np.bool_)
    else:
        valid = np.asarray(is_valid, dtype=np.bool_)
        if valid.shape != (binary.shape[0],):
            raise ValueError("is_valid must contain one flag per pattern")
    candidates = (
        tuple(assignment_schemes)
        if assignment_schemes is not None
        else all_assignment_schemes(binary.shape[1], order=order)
    )
    invalid = [row for row in binary[~valid]]
    if unspecified_are_invalid:
        specified = {tuple(bool(entry) for entry in row) for row in binary}
        invalid.extend(
            row
            for row in all_commonality_patterns(
                binary.shape[1], exclude_singletons=True, sort_by_shared_count=False
            )
            if tuple(bool(entry) for entry in row) not in specified
        )
    minimal_invalid: list[BoolArray] = []
    for pattern in sorted(invalid, key=lambda row: int(np.sum(row))):
        if not any(np.all(previous <= pattern) for previous in minimal_invalid):
            minimal_invalid.append(np.asarray(pattern, dtype=np.bool_))

    def allowed(scheme: AssignmentScheme) -> bool:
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


def vectors_for_assignment_scheme(
    patterns: object,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]:
    """Reorganize pattern-row values into sequential assignment-group blocks."""

    binary = np.asarray(patterns, dtype=np.bool_)
    if binary.ndim != 2 or binary.shape[1] != len(assignment.groups):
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


def vectors_for_assignment_schemes(
    patterns: object,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme] | None = None,
) -> AssignmentVectorization:
    """Pack pattern values for supplied or automatically generated schemes.

    When ``assignments`` is omitted, every scheme whose memberships exactly
    match rows in ``patterns`` is generated.  Each pattern-value input is
    transformed independently for every scheme.
    """

    binary = np.asarray(patterns)
    if binary.ndim != 2 or np.any((binary != 0) & (binary != 1)):
        raise ValueError("patterns must be a two-dimensional binary matrix")
    normalized = np.asarray(binary, dtype=np.bool_)
    selected = (
        restricted_assignment_schemes(normalized)
        if assignments is None
        else tuple(assignments)
    )
    packed = tuple(
        vectors_for_assignment_scheme(normalized, assignment, *pattern_values)
        for assignment in selected
    )
    return AssignmentVectorization(selected, packed)
