"""Count, enumerate, restrict, and pack product-family assignments.

An assignment gives each product variant a group label. Variants with the same label share one
component design. Mathematically, an assignment is a set partition of the variants.
This module covers the complete discrete assignment space:

- counting partitions with Stirling and Bell numbers;
- enumerating every partition, eagerly or one at a time;
- enumerating binary vectors and commonality patterns;
- restricting partitions to allowed or valid commonality patterns;
- relabeling arbitrary group labels in canonical order;
- packing pattern values into assignment vectors.

A commonality pattern is a Boolean row with one entry per variant. Its true entries select variants
that may share one component design.

Labels are stored as a restricted-growth string (RGS). The first label is zero. Each later label is
an existing label or the next unused label. Each partition therefore has exactly one label string.
The number of partitions of ``n`` variants is the Bell number ``B(n)``. It grows faster than
exponentially: ``B(10) = 115975`` and ``B(15) = 1382958545``. Complete enumerations therefore check
the Bell number before they allocate. The default limit is 100,000 items; ``None`` removes it.
Restricted searches prune a partial assignment as soon as one of its groups cannot become an
allowed pattern, so they can solve cases whose Bell number is far too large to enumerate.

Functions that accept a single pattern matrix describe one component type. A sequence of matrices
describes independent component types, which share one result limit.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from math import comb
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import BoolArray, ImmutableArrayRecord, IntArray
from designopt.core.validation import validate_integer
from designopt.sso._sample_contracts import _binary_labels

type OrderMode = Literal["by_groups", "rgs"]

DEFAULT_MAXIMUM_SCHEMES = 100_000
"""Maximum assignment schemes built in memory by default."""

DEFAULT_MAXIMUM_PATTERNS = 100_000
"""Maximum commonality patterns built in memory by default."""


# ---------- records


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
        """Normalize integer labels and validate their restricted-growth order."""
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
        """Return the number of distinct groups, or zero for an empty assignment."""
        return max(self.groups, default=-1) + 1

    @property
    def memberships(self) -> tuple[tuple[int, ...], ...]:
        """Return one tuple of zero-based variant indices per group, in label order."""
        return tuple(
            tuple(index for index, value in enumerate(self.groups) if value == group)
            for group in range(self.number_of_groups)
        )


@dataclass(frozen=True, slots=True)
class BellNumberResult:
    """Bell number together with its final Stirling row and complete table.

    A Bell number counts all partitions of a labeled set. A Stirling number of the second kind
    ``S(n, k)`` counts partitions into exactly ``k`` nonempty groups. Summing the final row gives
    the Bell number. Python integers are used, so the counts cannot overflow.

    Attributes
    ----------
    number : int
        Bell number for the requested set size.
    stirling_row : tuple[int, ...]
        ``S(n, 1), ..., S(n, n)`` for the requested set size ``n``.
    stirling_table : tuple[tuple[int, ...], ...]
        Rows for set sizes one through ``n``, zero-padded to ``n`` entries.
    """

    number: int
    stirling_row: tuple[int, ...]
    stirling_table: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class ComponentAssignmentSchemes:
    """Independent assignment schemes for multiple component types.

    ``schemes_by_component[i]`` contains every scheme for component type ``i``.
    Construction copies nested sequences to tuples, so later caller edits cannot change the record.

    Attributes
    ----------
    schemes_by_component : tuple[tuple[AssignmentScheme, ...], ...]
        Candidate schemes grouped by component type, in input component order.

    Raises
    ------
    TypeError
        A component entry is not an AssignmentScheme.
    """

    schemes_by_component: tuple[tuple[AssignmentScheme, ...], ...]

    def __post_init__(self) -> None:
        """Copy component sequences to tuples and require AssignmentScheme entries."""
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
        """Return the number of represented component types."""
        return len(self.schemes_by_component)


@dataclass(frozen=True, slots=True, eq=False)
class AssignmentVectorization(ImmutableArrayRecord):
    """Packed pattern-row values for one or more assignment schemes of one component type.

    ``values_by_assignment[i][j]`` is the packed vector for assignment ``i`` and value input ``j``.

    Attributes
    ----------
    assignments : tuple[AssignmentScheme, ...]
        Canonical schemes in the same order as ``values_by_assignment``.
    values_by_assignment : tuple[tuple[np.ndarray, ...], ...]
        Packed arrays indexed first by assignment and then by value input.
    """

    assignments: tuple[AssignmentScheme, ...]
    values_by_assignment: tuple[tuple[np.ndarray, ...], ...]


@dataclass(frozen=True, slots=True, eq=False)
class ComponentAssignmentVectorization(ImmutableArrayRecord):
    """Packed assignment values for multiple independent component types.

    Attributes
    ----------
    components : tuple[AssignmentVectorization, ...]
        One single-component vectorization per component type, in input component order.
    """

    components: tuple[AssignmentVectorization, ...]

    @property
    def assignments(self) -> ComponentAssignmentSchemes:
        """Return the assignment schemes of every component, in component order."""
        return ComponentAssignmentSchemes(
            tuple(component.assignments for component in self.components)
        )


# ---------- input rules


def _validate_work_limit(value: int | None, name: str) -> int | None:
    """Return an optional work limit: a positive integer, or None, which disables the limit.

    Parameters
    ----------
    value : int or None
        Candidate limit on the items that one enumeration may create.
    name : str
        Limit name used in the error messages.

    Returns
    -------
    int or None
        The limit as a built-in integer of at least one, or None.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or is neither an integer nor None.
    ValueError
        If ``value`` is an integer below one.
    """
    return None if value is None else validate_integer(value, name, minimum=1)


def _enforce_work_limit(count: int, maximum: int | None, operation: str) -> None:
    """Raise OverflowError when a measured count exceeds a finite limit.

    Parameters
    ----------
    count : int
        Nonnegative number of items that the operation would create or visit.
    maximum : int | None
        Positive limit, or ``None`` for no limit.
    operation : str
        Operation name used in the error message.

    Raises
    ------
    OverflowError
        If ``maximum`` is not ``None`` and ``count > maximum``.
    """
    if maximum is not None and count > maximum:
        raise OverflowError(f"{operation} would create {count} items; limit is {maximum}")


def _normalize_order_mode(order: str) -> OrderMode:
    """Return ``"by_groups"`` or ``"rgs"``; reject every other spelling.

    ``"by_groups"`` sorts assignments by group count, then by labels.
    ``"rgs"`` keeps the depth-first restricted-growth generation order.
    Both orders contain the same assignments.

    Parameters
    ----------
    order : str
        Requested order.

    Returns
    -------
    OrderMode
        ``"by_groups"`` or ``"rgs"``.

    Raises
    ------
    ValueError
        If ``order`` is another value.
    """
    if order == "by_groups":
        return "by_groups"
    if order == "rgs":
        return "rgs"
    raise ValueError("order must be 'by_groups' or 'rgs'")


def _pattern_matrix(value: object, name: str = "patterns") -> BoolArray:
    """Return a two-dimensional Boolean matrix after checking that every entry is zero or one.

    Parameters
    ----------
    value : object
        Boolean, integer, or real matrix with one row per pattern and one column per variant.
    name : str, default="patterns"
        Argument name used in the error message.

    Returns
    -------
    BoolArray, shape (n_patterns, n_variants)
        The patterns as Booleans.

    Raises
    ------
    ValueError
        If ``value`` is not two-dimensional, not numeric, or has an entry other than 0 or 1.
    """
    patterns = np.asarray(value)
    if (
        patterns.ndim != 2
        or patterns.dtype.kind not in "biuf"
        or np.any((patterns != 0) & (patterns != 1))
    ):
        raise ValueError(f"{name} must be a two-dimensional binary matrix")
    return np.asarray(patterns, dtype=np.bool_)


def _is_component_pattern_sequence(value: object) -> bool:
    """Return whether the input lists separate pattern matrices, one per component type.

    A two-dimensional numeric sequence is one matrix. Another nonstring sequence is a collection
    of component matrices.
    """
    if isinstance(value, (np.ndarray, str, bytes)) or not isinstance(value, Sequence):
        return False
    try:
        array = np.asarray(value)
    except ValueError:
        return True
    return array.ndim != 2


def _flat_assignment_schemes(
    assignment_schemes: Sequence[AssignmentScheme]
    | Sequence[Sequence[AssignmentScheme] | None]
    | None,
) -> tuple[AssignmentScheme, ...] | None:
    """Return a flat tuple of AssignmentScheme values, or None when schemes were not supplied.

    Parameters
    ----------
    assignment_schemes : Sequence[AssignmentScheme] | None
        Flat scheme sequence, or ``None``.

    Returns
    -------
    tuple[AssignmentScheme, ...] | None
        The schemes, or ``None``.

    Raises
    ------
    TypeError
        If an entry is not an ``AssignmentScheme``.
    """
    if assignment_schemes is None:
        return None
    entries = tuple(assignment_schemes)
    if any(not isinstance(entry, AssignmentScheme) for entry in entries):
        raise TypeError("assignment_schemes must be a flat AssignmentScheme sequence")
    return tuple(entry for entry in entries if isinstance(entry, AssignmentScheme))


def _assignments_by_component(
    assignment_schemes: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None,
    number_components: int,
) -> tuple[Sequence[AssignmentScheme] | None, ...]:
    """Return one scheme sequence per component type; None requests automatic generation.

    An empty component sequence also becomes None. A flat scheme list is rejected because it does
    not say which component it belongs to.

    Parameters
    ----------
    assignment_schemes : object
        ``None``, a ``ComponentAssignmentSchemes`` record, or one sequence (or ``None``) per
        component type.
    number_components : int
        Number of component types.

    Returns
    -------
    tuple[Sequence[AssignmentScheme] | None, ...]
        One entry per component type.

    Raises
    ------
    TypeError
        If an entry is neither a sequence nor ``None``, or holds a non-scheme value.
    ValueError
        If a flat scheme list is given or the entry count differs from
        ``number_components``.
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


# ---------- counting


def _stirling_rows(n_elements: int) -> Iterator[list[int]]:
    """Yield ``[S(m, 0), ..., S(m, m)]`` for ``m = 1, ..., n_elements``.

    Use the recurrence ``S(m, k) = k S(m - 1, k) + S(m - 1, k - 1)``. The new element either joins
    one of the ``k`` existing groups or opens a new group. ``S(0, 0) = 1`` starts the recurrence.

    Parameters
    ----------
    n_elements : int
        Nonnegative number of labeled elements. Zero yields no rows.

    Yields
    ------
    list[int]
        Row ``m`` with ``m + 1`` exact integer entries; entry ``k`` counts the partitions of
        ``m`` elements into exactly ``k`` nonempty groups, so entry 0 is 0.
    """
    row = [1]
    for size in range(1, n_elements + 1):
        next_row = [0] * (size + 1)
        for groups in range(1, size + 1):
            same_groups = groups * row[groups] if groups < len(row) else 0
            next_row[groups] = same_groups + row[groups - 1]
        row = next_row
        yield row


def compute_bell_number(n_elements: int) -> BellNumberResult:
    """Return a Bell number, its final Stirling row, and the complete Stirling table.

    For zero elements, return the conventional ``S(0, 0) = B(0) = 1`` as a one-entry row and table.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition.

    Returns
    -------
    BellNumberResult
        Partition count, final Stirling row, and table for ``n_elements``.

    Raises
    ------
    TypeError
        n_elements is a Boolean or not an integer.
    ValueError
        n_elements is negative.

    Notes
    -----
    ``S(n, k)`` counts partitions into exactly ``k`` nonempty groups, and
    ``B(n) = S(n, 1) + ... + S(n, n)``. For four elements the row is ``(1, 7, 6, 1)`` and
    ``B(4) = 15``.
    """
    n_elements = validate_integer(n_elements, "n_elements", minimum=0)
    if n_elements == 0:
        return BellNumberResult(1, (1,), ((1,),))
    table = [
        (*row[1:], *(0,) * (n_elements - size))
        for size, row in enumerate(_stirling_rows(n_elements), start=1)
    ]
    return BellNumberResult(sum(table[-1]), table[-1], tuple(table))


def stirling_numbers(n_elements: int) -> tuple[int, ...]:
    """Return ``S(n, 1), ..., S(n, n)``; zero elements give the single entry ``S(0, 0) = 1``.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition.

    Returns
    -------
    tuple[int, ...]
        Final Stirling row of :func:`compute_bell_number`.

    Raises
    ------
    TypeError
        n_elements is a Boolean or not an integer.
    ValueError
        n_elements is negative.
    """
    return compute_bell_number(n_elements).stirling_row


def bell_number(n_elements: int) -> int:
    """Return the number of set partitions of ``n_elements`` labeled elements.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition.

    Returns
    -------
    int
        Bell number ``B(n_elements)``.

    Raises
    ------
    TypeError
        n_elements is a Boolean or not an integer.
    ValueError
        n_elements is negative.
    """
    return compute_bell_number(n_elements).number


def _bell_number_with_limit(n_elements: int, maximum: int | None) -> int:
    """Return ``B(n_elements)``, but stop as soon as a partial Bell count exceeds the limit.

    ``B(m)`` grows with ``m``. If ``B(m)`` already exceeds the limit for some ``m < n_elements``,
    the requested count does too, so the remaining rows are not computed.

    Parameters
    ----------
    n_elements : int
        Nonnegative number of labeled elements.
    maximum : int | None
        Positive limit on the partition count, or ``None`` for no limit.

    Returns
    -------
    int
        Exact Bell number ``B(n_elements)``, at most ``maximum``.

    Raises
    ------
    OverflowError
        If ``B(n_elements)`` exceeds ``maximum``. The check stops at the first element
        count whose Bell number exceeds the limit.
    """
    if maximum is None:
        return bell_number(n_elements)
    count = 1
    for size, row in enumerate(_stirling_rows(n_elements), start=1):
        count = sum(row)
        if count > maximum:
            if size == n_elements:
                _enforce_work_limit(count, maximum, "assignment enumeration")
            raise OverflowError(
                "assignment enumeration exceeds "
                f"the {maximum}-item limit by {size} of {n_elements} variants"
            )
    return count


# ---------- partitions


def _restricted_growth_strings(
    n_variants: int, number_of_groups: int | None = None
) -> Iterator[tuple[int, ...]]:
    """Yield restricted-growth strings of positive length by iterative depth-first search.

    Each stack frame ``(position, maximum, candidate)`` tries label ``candidate`` at ``position``.
    The label can be any existing label or the next label, ``maximum + 1``. With
    ``number_of_groups``, prune a branch that already has too many groups or cannot reach the
    requested count with its remaining positions. The stack keeps memory proportional to the
    variant count, independently of the number of strings.

    A restricted-growth string labels variant ``i`` with a group number. The first label is 0,
    and each later label is at most one more than the largest earlier label. Each set partition
    has exactly one such string.

    Parameters
    ----------
    n_variants : int
        Positive number of positions (product variants).
    number_of_groups : int | None, optional
        Exact number of groups to generate. ``None`` generates every group count.

    Yields
    ------
    tuple[int, ...]
        Zero-based labels of length ``n_variants``, in depth-first generation order.
    """
    labels = [0] * n_variants
    stack = [(1, 0, 0)]
    while stack:
        position, maximum, candidate = stack.pop()
        if number_of_groups is not None:
            groups = maximum + 1
            if groups > number_of_groups or groups + n_variants - position < number_of_groups:
                continue
        if position == n_variants:
            yield tuple(labels)
            continue
        if candidate > maximum + 1:
            continue
        stack.append((position, maximum, candidate + 1))
        labels[position] = candidate
        stack.append((position + 1, max(maximum, candidate), 0))


def iter_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> Iterator[AssignmentScheme]:
    """Yield every set partition once, without storing the complete collection.

    Generate restricted-growth strings by depth-first search and yield one canonical assignment at
    a time. ``"by_groups"`` runs one pruned search per group count, from one group to
    ``n_variants`` groups. The iterator does not compute a Bell number first, so a caller can
    consume a short prefix of a huge space.

    Parameters
    ----------
    n_variants : int
        Number of product variants in each assignment.
    order : {"by_groups", "rgs"}
        ``"by_groups"`` yields increasing group count, then label order. ``"rgs"`` yields
        restricted-growth generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of schemes yielded. Requesting the next scheme raises OverflowError.
        ``None`` removes the limit.

    Yields
    ------
    AssignmentScheme
        Canonical assignments in the requested repeatable order.

    Raises
    ------
    TypeError
        A count is not an integer, or a limit is neither an integer nor None.
    ValueError
        Counts, order, or limits violate their input rules.
    OverflowError
        The stream exceeds maximum_schemes.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    normalized_order = _normalize_order_mode(order)
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    strings: Iterator[tuple[int, ...]]
    if n_variants == 0:
        strings = iter(((),))
    elif normalized_order == "rgs":
        strings = _restricted_growth_strings(n_variants)
    else:
        strings = (
            labels
            for groups in range(1, n_variants + 1)
            for labels in _restricted_growth_strings(n_variants, groups)
        )
    for yielded, labels in enumerate(strings):
        if maximum_schemes is not None and yielded >= maximum_schemes:
            raise OverflowError(
                f"assignment enumeration exceeds the {maximum_schemes}-scheme limit"
            )
        yield AssignmentScheme(labels)


def all_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> tuple[AssignmentScheme, ...]:
    """Return every set partition of ``n_variants`` as restricted-growth strings.

    Check the Bell number against ``maximum_schemes`` before building the tuple, then collect
    :func:`iter_assignment_schemes`.

    Parameters
    ----------
    n_variants : int
        Number of product variants in each assignment.
    order : {"by_groups", "rgs"}
        ``"by_groups"`` sorts by group count, then labels. ``"rgs"`` keeps generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of schemes built in memory. ``None`` removes the limit.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        All ``B(n_variants)`` canonical schemes in the requested order.

    Raises
    ------
    TypeError
        A count is not an integer, or a limit is neither an integer nor None.
    ValueError
        Counts, order, or limits violate their input rules.
    OverflowError
        The Bell number exceeds maximum_schemes.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    order = _normalize_order_mode(order)
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    _bell_number_with_limit(n_variants, maximum_schemes)
    return tuple(iter_assignment_schemes(n_variants, order=order, maximum_schemes=maximum_schemes))


def canonicalize_assignment(groups: IntArray) -> AssignmentScheme:
    """Relabel arbitrary group identifiers in first-occurrence order.

    The first new input label becomes 0, the next new label becomes 1, and so on. Repeated input
    labels keep their canonical label, so group membership does not change.

    Parameters
    ----------
    groups : IntArray
        Nonnegative integer group labels in variant order.

    Returns
    -------
    AssignmentScheme
        Restricted-growth labels with the same memberships.

    Raises
    ------
    ValueError
        groups is not a vector of nonnegative integer labels.
    """
    raw = np.asarray(groups)
    if raw.ndim != 1 or (raw.size and not np.issubdtype(raw.dtype, np.integer)) or np.any(raw < 0):
        raise ValueError("groups must be a vector of nonnegative integer labels")
    mapping: dict[int, int] = {}
    canonical: list[int] = []
    for value in np.asarray(raw, dtype=np.int64).tolist():
        if value not in mapping:
            mapping[value] = len(mapping)
        canonical.append(mapping[value])
    return AssignmentScheme(tuple(canonical))


def canonicalize_assignment_with_arrays(
    groups: ArrayLike,
    *grouped_arrays: ArrayLike,
) -> tuple[AssignmentScheme, tuple[np.ndarray, ...]]:
    """Canonicalize group labels and reorder the matching final-axis blocks of each array.

    Each array holds equal-width blocks along its final axis, one block per original group label.
    The returned blocks follow first-appearance order, so each group keeps its own values.
    Leading array dimensions are preserved.

    Parameters
    ----------
    groups : array_like
        Nonnegative integer group labels in variant order; labels must index the blocks from zero.
    *grouped_arrays : array_like
        Arrays whose final-axis length is a multiple of the group count.

    Returns
    -------
    tuple[AssignmentScheme, tuple[np.ndarray, ...]]
        Canonical scheme and the reordered arrays.

    Raises
    ------
    ValueError
        Labels or final-axis blocks cannot represent the same groups.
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


# ---------- binary vectors and patterns


def all_binary_vectors(
    n_elements: int,
    n_ones: int,
    *,
    maximum_vectors: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> BoolArray:
    """Return every Boolean row of length ``n_elements`` with exactly ``n_ones`` true entries.

    Choose every combination of ``n_ones`` indices in lexicographic order and mark them true.
    Check the row count ``C(n_elements, n_ones)`` before allocating.
    The result holds ``C(n_elements, n_ones) * n_elements`` Boolean entries.

    Parameters
    ----------
    n_elements : int
        Length of each vector.
    n_ones : int
        Required number of true entries. More than ``n_elements`` gives zero rows.
    maximum_vectors : int | None, default=100000
        Maximum number of rows. ``None`` removes the limit.

    Returns
    -------
    BoolArray
        Matrix with shape ``(C(n_elements, n_ones), n_elements)``.

    Raises
    ------
    TypeError
        A count is not an integer, or a limit is neither an integer nor None.
    ValueError
        Counts or limits violate their input rules.
    OverflowError
        The row count exceeds maximum_vectors.
    """
    n_elements = validate_integer(n_elements, "n_elements", minimum=0)
    n_ones = validate_integer(n_ones, "n_ones", minimum=0)
    maximum_vectors = _validate_work_limit(maximum_vectors, "maximum_vectors")
    if n_ones > n_elements:
        return np.empty((0, n_elements), dtype=np.bool_)
    count = comb(n_elements, n_ones)
    _enforce_work_limit(count, maximum_vectors, "binary-vector enumeration")
    rows = list(combinations(range(n_elements), n_ones))
    result = np.zeros((len(rows), n_elements), dtype=np.bool_)
    for row, active in enumerate(rows):
        result[row, list(active)] = True
    return result


def iter_binary_vectors(
    n_elements: int,
    n_ones: int,
    *,
    maximum_vectors: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> Iterator[BoolArray]:
    """Yield the rows of :func:`all_binary_vectors` one at a time, in the same order.

    Parameters
    ----------
    n_elements : int
        Length of each vector.
    n_ones : int
        Required number of true entries.
    maximum_vectors : int | None, default=100000
        Maximum number of vectors yielded. ``None`` removes the limit.

    Yields
    ------
    BoolArray
        One independently owned vector.

    Raises
    ------
    TypeError
        A count is not an integer, or a limit is neither an integer nor None.
    ValueError
        Counts or limits violate their input rules.
    OverflowError
        The stream exceeds maximum_vectors.
    """
    n_elements = validate_integer(n_elements, "n_elements", minimum=0)
    n_ones = validate_integer(n_ones, "n_ones", minimum=0)
    maximum_vectors = _validate_work_limit(maximum_vectors, "maximum_vectors")
    if n_ones > n_elements:
        return
    for index, active in enumerate(combinations(range(n_elements), n_ones)):
        if maximum_vectors is not None and index >= maximum_vectors:
            raise OverflowError(
                f"binary-vector enumeration exceeds the {maximum_vectors}-vector limit"
            )
        vector = np.zeros(n_elements, dtype=np.bool_)
        vector[list(active)] = True
        yield vector


def _commonality_pattern_count_with_limit(
    n_variants: int,
    *,
    exclude_singletons: bool,
    maximum_patterns: int | None,
    operation: str = "commonality-pattern enumeration",
) -> int:
    """Return ``2**n - 1`` (minus ``n`` without singletons), stopping once it exceeds the limit.

    The count grows with ``n``, so a smaller prefix size that already exceeds the limit proves that
    the full count does too. Grouping workflows also use this count as a preflight bound.

    Parameters
    ----------
    n_variants : int
        Nonnegative number of product variants.
    exclude_singletons : bool
        If True, subtract the ``n`` one-variant patterns.
    maximum_patterns : int | None
        Positive limit on the count, or ``None`` for no limit.
    operation : str, default="commonality-pattern enumeration"
        Operation name used in the error message.

    Returns
    -------
    int
        Exact number of nonempty variant subsets, without singletons when requested.

    Raises
    ------
    OverflowError
        If the count exceeds ``maximum_patterns``.
    """
    if maximum_patterns is None:
        return (1 << n_variants) - 1 - (n_variants if exclude_singletons else 0)
    count = 0
    total = 1
    for size in range(1, n_variants + 1):
        total *= 2
        count = total - 1 - (size if exclude_singletons else 0)
        if count > maximum_patterns:
            if size == n_variants:
                _enforce_work_limit(count, maximum_patterns, operation)
            raise OverflowError(
                f"{operation} exceeds the {maximum_patterns}-item limit "
                f"by {size} of {n_variants} variants"
            )
    return count


def all_commonality_patterns(
    n_variants: int,
    *,
    exclude_singletons: bool = False,
    sort_by_shared_count: bool = True,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> BoolArray:
    """Return every nonempty subset of product variants as a Boolean pattern row.

    Each row selects variants that may share one component.

    Parameters
    ----------
    n_variants : int
        Number of product variants, one column each.
    exclude_singletons : bool
        If true, omit rows that select exactly one variant. The all-false row is always omitted.
    sort_by_shared_count : bool
        If true, stably order rows by decreasing number of selected variants. Otherwise keep
        Boolean-product order.
    maximum_patterns : int | None, default=100000
        Maximum number of rows. ``None`` removes the limit.

    Returns
    -------
    BoolArray
        Pattern matrix with one column per variant.

    Raises
    ------
    TypeError
        A count is not an integer, or a limit is neither an integer nor None.
    ValueError
        Counts or limits violate their input rules.
    OverflowError
        The pattern count exceeds maximum_patterns.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    _commonality_pattern_count_with_limit(
        n_variants,
        exclude_singletons=exclude_singletons,
        maximum_patterns=maximum_patterns,
    )
    patterns = np.asarray(list(product((False, True), repeat=n_variants)), dtype=np.bool_)
    if patterns.size == 0:
        return np.empty((0, 0), dtype=np.bool_)
    minimum = 1 if exclude_singletons else 0
    patterns = patterns[np.sum(patterns, axis=1) > minimum]
    if sort_by_shared_count:
        order = np.argsort(-np.sum(patterns, axis=1), kind="stable")
        patterns = patterns[order]
    return patterns


def iter_commonality_patterns(
    n_variants: int,
    *,
    exclude_singletons: bool = False,
    sort_by_shared_count: bool = True,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> Iterator[BoolArray]:
    """Yield the rows of :func:`all_commonality_patterns` one at a time, in the same order.

    The sorted order enumerates each cardinality from largest to smallest. Within a cardinality,
    choosing the inactive indices in lexicographic order reproduces Boolean-product order.

    Parameters
    ----------
    n_variants : int
        Length of each pattern.
    exclude_singletons : bool
        Whether to omit patterns that select exactly one variant.
    sort_by_shared_count : bool
        If true, use decreasing selected-member count. Otherwise use Boolean-product order.
    maximum_patterns : int | None, default=100000
        Maximum number of patterns yielded. ``None`` removes the limit.

    Yields
    ------
    BoolArray
        One independently owned pattern.

    Raises
    ------
    TypeError
        A count is not an integer, or a limit is neither an integer nor None.
    ValueError
        Counts or limits violate their input rules.
    OverflowError
        The stream exceeds maximum_patterns.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    minimum = 1 if exclude_singletons else 0

    def active_indices() -> Iterator[tuple[int, ...]]:
        """Yield the selected indices of each pattern in the requested order."""
        if not sort_by_shared_count:
            for values in product((False, True), repeat=n_variants):
                if sum(values) > minimum:
                    yield tuple(index for index, value in enumerate(values) if value)
            return
        for cardinality in range(n_variants, minimum, -1):
            for inactive in combinations(range(n_variants), n_variants - cardinality):
                skipped = set(inactive)
                yield tuple(index for index in range(n_variants) if index not in skipped)

    for yielded, active in enumerate(active_indices()):
        if maximum_patterns is not None and yielded >= maximum_patterns:
            raise OverflowError(
                f"commonality-pattern enumeration exceeds the {maximum_patterns}-pattern limit"
            )
        vector = np.zeros(n_variants, dtype=np.bool_)
        vector[list(active)] = True
        yield vector


def increase_binary_cardinality(binary_vectors: ArrayLike) -> BoolArray:
    """Return the unique rows formed by activating one additional entry of each input row.

    Every input row must have the same number of true entries. The result is sorted by descending
    binary value. Level-wise commonality validation uses
    this step to grow feasible patterns by one variant.

    Parameters
    ----------
    binary_vectors : array_like
        Binary rows aligned by variant.

    Returns
    -------
    BoolArray
        Unique rows with one more true entry. Full-cardinality or empty input gives shape
        ``(0, n_variants)``.

    Raises
    ------
    ValueError
        Rows are nonbinary or have different cardinalities.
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


# ---------- allowed patterns


@overload
def restricted_assignment_schemes(
    allowed_patterns: BoolArray,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_states: int | None = None,
) -> tuple[AssignmentScheme, ...]: ...


@overload
def restricted_assignment_schemes(
    allowed_patterns: Sequence[object],
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_states: int | None = None,
) -> ComponentAssignmentSchemes: ...


def restricted_assignment_schemes(
    allowed_patterns: object,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_states: int | None = None,
) -> tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes:
    """Return every assignment whose groups all match allowed pattern rows exactly.

    Drop empty and duplicate pattern rows. Then build restricted-growth strings by pruned
    depth-first search: discard a partial assignment as soon as one of its groups cannot grow into
    an allowed row. At a completed assignment, every group must equal an allowed row.

    Parameters
    ----------
    allowed_patterns : object
        Boolean pattern matrix with one column per variant, or a sequence of such matrices, one per
        independent component type.
    order : {"by_groups", "rgs"}
        ``"by_groups"`` sorts by group count, then labels. ``"rgs"`` keeps generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of completed schemes across all components. ``None`` removes the limit.
    maximum_states : int | None, default=None
        Maximum search frames processed per component. A frame expands or resumes one partial
        assignment. This limits search work, independently of the retained results.
        ``None`` removes the limit.

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Schemes for one matrix, or schemes grouped by component for a sequence of matrices.

    Raises
    ------
    TypeError
        A limit is neither an integer nor None.
    ValueError
        Patterns, order, or limits violate their input rules.
    OverflowError
        Completed schemes or search frames exceed their limits.

    Notes
    -----
    The complete partition space of 16 variants has ``B(16) > 10**10`` members. With sliding
    windows of four variants as allowed rows, pruning finds the single valid assignment directly.
    """
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    maximum_states = _validate_work_limit(maximum_states, "maximum_states")
    if not _is_component_pattern_sequence(allowed_patterns):
        return _restricted_assignment_schemes_single(
            allowed_patterns, order, maximum_schemes, maximum_states
        )
    assert isinstance(allowed_patterns, Sequence)
    results: list[tuple[AssignmentScheme, ...]] = []
    remaining = maximum_schemes
    for pattern in allowed_patterns:
        component = _restricted_assignment_schemes_single(pattern, order, remaining, maximum_states)
        results.append(component)
        if remaining is not None:
            remaining -= len(component)
    return ComponentAssignmentSchemes(tuple(results))


def _restricted_assignment_schemes_single(
    allowed_patterns: object,
    order: OrderMode,
    maximum_schemes: int | None,
    maximum_states: int | None,
) -> tuple[AssignmentScheme, ...]:
    """Return the restricted schemes of one component type in the requested order.

    Parameters
    ----------
    allowed_patterns : object
        Binary matrix with one row per allowed group pattern and one column per variant.
    order : {"by_groups", "rgs"}
        Group-count order or restricted-growth generation order.
    maximum_schemes : int | None
        Positive limit on the number of schemes, or ``None``.
    maximum_states : int | None
        Positive limit on visited partial search states, or ``None``.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Every assignment whose groups all equal an allowed row. An empty matrix gives ``()``.

    Raises
    ------
    ValueError
        If the order is unknown or the matrix is not binary.
    OverflowError
        If the search exceeds ``maximum_schemes`` or ``maximum_states``.
    """
    order = _normalize_order_mode(order)
    patterns = _pattern_matrix(allowed_patterns, "allowed_patterns")
    if patterns.size == 0:
        return ()
    allowed = _normalize_allowed_patterns(patterns)
    groups = _generate_allowed_assignment_schemes(
        patterns.shape[1], allowed, maximum_schemes, maximum_states
    )
    if order == "by_groups":
        groups.sort(key=lambda labels: (max(labels, default=-1) + 1, labels))
    return tuple(AssignmentScheme(labels) for labels in groups)


def _normalize_allowed_patterns(patterns: BoolArray) -> BoolArray:
    """Drop empty and duplicate pattern rows, keeping the first occurrence of each row.

    Parameters
    ----------
    patterns : BoolArray, shape (n_patterns, n_variants)
        Boolean pattern rows.

    Returns
    -------
    BoolArray, shape (n_unique, n_variants)
        Nonempty unique rows in first-occurrence order.
    """
    if patterns.size == 0:
        return patterns
    nonempty = patterns[np.any(patterns, axis=1)]
    seen: set[tuple[int, ...]] = set()
    keep: list[int] = []
    for index, row in enumerate(nonempty):
        key = tuple(np.flatnonzero(row).tolist())
        if key not in seen:
            seen.add(key)
            keep.append(index)
    return nonempty[np.asarray(keep, dtype=np.intp)]


def _generate_allowed_assignment_schemes(
    n_variants: int,
    allowed: BoolArray,
    maximum_schemes: int | None,
    maximum_states: int | None = None,
) -> list[tuple[int, ...]]:
    """Enumerate restricted-growth strings whose groups match allowed rows, by pruned search.

    Track, for each partial group, the allowed rows that contain all of its members and none of the
    variants assigned to other groups. When a variant joins one group, remove rows that require it
    from every other group. A new group cannot contain previously assigned variants. If a group has
    no candidate row left, or no candidate row is large enough, discard the branch. At a completed
    assignment, require each group size to equal the size of one of its candidate rows.

    The candidate rows of a group form a bit set: bit ``r`` of an integer marks allowed row ``r``.
    Set intersection is then one bitwise AND. Restricted-growth labels start at 0 and introduce
    each new group with the next unused label. Depth-first search completes one partial assignment
    before it returns to an alternative.

    Parameters
    ----------
    n_variants : int
        Nonnegative number of product variants.
    allowed : BoolArray, shape (n_allowed, n_variants)
        Nonempty unique allowed rows from :func:`_normalize_allowed_patterns`.
    maximum_schemes : int | None
        Positive limit on completed assignments, or ``None``.
    maximum_states : int | None, optional
        Positive limit on visited search states, or ``None``.

    Returns
    -------
    list[tuple[int, ...]]
        Zero-based restricted-growth strings in generation (``"rgs"``) order.

    Raises
    ------
    OverflowError
        If the search exceeds ``maximum_schemes`` or ``maximum_states``.
    """
    if n_variants == 0:
        return [()]
    if allowed.shape[0] == 0:
        return []
    column_masks: list[int] = []
    for variant in range(n_variants):
        mask = 0
        for row in np.flatnonzero(allowed[:, variant]).tolist():
            mask |= 1 << row
        column_masks.append(mask)
    if any(mask == 0 for mask in column_masks):
        return []
    # Each bit identifies one allowed pattern row. Prefix masks identify rows containing any
    # variant already assigned before the next position.
    assigned_rows = [0]
    for mask in column_masks:
        assigned_rows.append(assigned_rows[-1] | mask)
    # Exact-size masks validate completed groups. Minimum-size masks keep groups that can grow.
    size_eq = [0] * (n_variants + 2)
    for row, size in enumerate(np.sum(allowed, axis=1).tolist()):
        size_eq[size] |= 1 << row
    size_at_least = [0] * (n_variants + 2)
    for size in range(n_variants, 0, -1):
        size_at_least[size] = size_at_least[size + 1] | size_eq[size]

    schemes: list[tuple[int, ...]] = []
    current = [0] * n_variants
    # Each group's mask keeps rows that contain its members and exclude all assigned nonmembers.
    # Unassigned variants can still extend those rows.
    compatible: list[int] = [column_masks[0]]
    group_size: list[int] = [1]

    # Each frame stores one search state and the change that entered it.
    # Explore existing groups in ascending order, then the new group.
    # This stack preserves restricted-growth string generation order.
    type _Frame = tuple[int, int, int, int | None, tuple[int, ...], int, bool]
    stack: list[_Frame] = [(1, 1, 0, None, (), 0, False)]
    visited_states = 0
    while stack:
        visited_states += 1
        if maximum_states is not None and visited_states > maximum_states:
            raise OverflowError(
                "restricted assignment search exceeds maximum_states; "
                "increase this partial-state work limit or use None"
            )
        (
            position,
            n_groups,
            next_group,
            undo_group,
            undo_compatible,
            undo_size,
            undo_append,
        ) = stack.pop()
        if position == n_variants:
            if all(size_eq[group_size[group]] & compatible[group] for group in range(n_groups)):
                if maximum_schemes is not None and len(schemes) >= maximum_schemes:
                    raise OverflowError(
                        "restricted assignment enumeration exceeds "
                        f"the {maximum_schemes}-scheme limit"
                    )
                schemes.append(tuple(current))
        elif next_group <= n_groups:
            stack.append(
                (
                    position,
                    n_groups,
                    next_group + 1,
                    undo_group,
                    undo_compatible,
                    undo_size,
                    undo_append,
                )
            )
            column = column_masks[position]
            if next_group < n_groups:
                # The selected group must contain this variant; every other group must exclude it.
                new_compatible = compatible[next_group] & column
                new_size = group_size[next_group] + 1
                candidates = tuple(
                    new_compatible if group == next_group else mask & ~column
                    for group, mask in enumerate(compatible)
                )
                if all(candidates) and size_at_least[new_size] & new_compatible:
                    current[position] = next_group
                    previous_compatible = tuple(compatible)
                    previous_size = group_size[next_group]
                    compatible[:] = candidates
                    group_size[next_group] = new_size
                    stack.append(
                        (
                            position + 1,
                            n_groups,
                            0,
                            next_group,
                            previous_compatible,
                            previous_size,
                            False,
                        )
                    )
            else:
                # A new group contains this variant and none of the previously assigned variants.
                new_compatible = column & ~assigned_rows[position]
                candidates = tuple(mask & ~column for mask in compatible)
                if new_compatible and all(candidates):
                    current[position] = n_groups
                    previous_compatible = tuple(compatible)
                    compatible[:] = (*candidates, new_compatible)
                    group_size.append(1)
                    stack.append(
                        (position + 1, n_groups + 1, 0, None, previous_compatible, 0, True)
                    )
            continue

        # Restore the parent masks and size before its saved continuation tries the next group.
        if undo_append:
            compatible[:] = undo_compatible
            group_size.pop()
        elif undo_group is not None:
            compatible[:] = undo_compatible
            group_size[undo_group] = undo_size
    return schemes


# ---------- valid and invalid patterns


@overload
def assignment_schemes_from_commonality(
    patterns: BoolArray,
    *,
    is_valid: object | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    unspecified_are_invalid: bool = True,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_states: int | None = 1_000_000,
) -> tuple[AssignmentScheme, ...]: ...


@overload
def assignment_schemes_from_commonality(
    patterns: Sequence[object],
    *,
    is_valid: object | None = None,
    assignment_schemes: ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    unspecified_are_invalid: bool = True,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_states: int | None = 1_000_000,
) -> ComponentAssignmentSchemes: ...


def assignment_schemes_from_commonality(
    patterns: object,
    *,
    is_valid: object | None = None,
    assignment_schemes: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    unspecified_are_invalid: bool = True,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_states: int | None = 1_000_000,
) -> tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes:
    """Return the assignments that satisfy valid and invalid sharing patterns.

    A pattern is satisfied when all of its selected variants have one group label.
    A valid listed pattern permits that sharing; the variants may still use different groups.
    An invalid pattern rejects every assignment that places its variants in one group.
    With ``unspecified_are_invalid=True``, every nonsingleton subset of a group must also be listed
    in ``patterns``. Without supplied candidates, a pruned depth-first search rejects invalid
    partial groups during generation. With candidates, each candidate is tested.

    Parameters
    ----------
    patterns : object
        Boolean pattern matrix with one column per variant, or one matrix per component type.
    is_valid : object | None
        Boolean or zero/one flag per pattern row. ``None`` or an empty mask marks every row valid.
        For several components, give one shared mask or one mask per component.
    assignment_schemes : object
        Candidate schemes to filter: a flat sequence for one matrix, or one sequence (or None) per
        component. ``None`` or an empty sequence generates the candidates.
    unspecified_are_invalid : bool
        If true, reject schemes that share any unlisted nonsingleton subset.
        If false, unlisted patterns impose no restriction.
    order : {"by_groups", "rgs"}
        Order of generated candidates.
    maximum_schemes : int | None, default=100000
        Maximum retained schemes across components. ``None`` removes the limit.
    maximum_patterns : int | None, default=100000
        Maximum pattern rows across components. ``None`` removes the limit.
    maximum_states : int | None, default=1000000
        Per component: maximum processed partial assignments during generation, or maximum
        supplied candidates. ``None`` removes the limit.

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Filtered schemes for one matrix, or schemes grouped by component.

    Raises
    ------
    TypeError
        Component collections or supplied schemes have incompatible types, or a limit is
        neither an integer nor None.
    ValueError
        Pattern, validity, assignment, order, or limit inputs are invalid.
    OverflowError
        Pattern rows, search states, candidates, or retained results exceed a limit.

    Notes
    -----
    An invalid subset stays invalid in every larger group, so only minimal invalid patterns need a
    test. For three variants with valid patterns ``{0, 1}`` and ``{1, 2}``, both pairs listed as
    invalid leave only ``(0, 1, 0)`` and ``(0, 1, 2)`` when unlisted patterns are unrestricted.
    """
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    maximum_states = _validate_work_limit(maximum_states, "maximum_states")
    if not _is_component_pattern_sequence(patterns):
        if isinstance(assignment_schemes, ComponentAssignmentSchemes):
            raise TypeError("single-component patterns require a flat assignment sequence")
        return _assignment_schemes_from_commonality_single(
            patterns,
            is_valid,
            _flat_assignment_schemes(assignment_schemes),
            unspecified_are_invalid,
            order,
            maximum_schemes,
            maximum_patterns,
            maximum_states,
        )
    assert isinstance(patterns, Sequence)
    component_patterns = tuple(patterns)
    validity = _validity_by_component(is_valid, len(component_patterns))
    candidates = _assignments_by_component(assignment_schemes, len(component_patterns))
    results: list[tuple[AssignmentScheme, ...]] = []
    remaining_schemes = maximum_schemes
    remaining_patterns = maximum_patterns
    for index, component_pattern in enumerate(component_patterns):
        result = _assignment_schemes_from_commonality_single(
            component_pattern,
            validity[index],
            candidates[index],
            unspecified_are_invalid,
            order,
            remaining_schemes,
            remaining_patterns,
            maximum_states,
        )
        results.append(result)
        if remaining_schemes is not None:
            remaining_schemes -= len(result)
        if remaining_patterns is not None:
            remaining_patterns -= np.asarray(component_pattern).shape[0]
    return ComponentAssignmentSchemes(tuple(results))


def _validity_by_component(
    is_valid: object | None,
    number_components: int,
) -> tuple[object | None, ...]:
    """Return one validity mask (or None, meaning all valid) per component type.

    Repeat a shared one-dimensional mask, split a matrix with one row per component, or keep one
    entry per component. Empty inputs mean that every pattern is valid.

    Parameters
    ----------
    is_valid : object | None
        ``None``, a shared Boolean vector, a matrix with one row per component, or a sequence
        with one entry per component.
    number_components : int
        Positive number of component types.

    Returns
    -------
    tuple[object | None, ...]
        One mask or ``None`` per component type.

    Raises
    ------
    TypeError
        If ``is_valid`` is neither an array nor a sequence.
    ValueError
        If the matrix rows or sequence entries do not match ``number_components``.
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
    is_valid: object | None,
    assignment_schemes: Sequence[AssignmentScheme] | None,
    unspecified_are_invalid: bool,
    order: OrderMode,
    maximum_schemes: int | None,
    maximum_patterns: int | None,
    maximum_states: int | None,
) -> tuple[AssignmentScheme, ...]:
    """Return one component's assignments that satisfy its sharing restrictions.

    Without candidates, generate them by pruned search. With candidates, test each candidate
    against the minimal invalid patterns and, optionally, the listed-subset requirement.

    An invalid pattern is minimal when it contains no smaller invalid pattern. Testing only
    minimal patterns is sufficient, because a group that contains an invalid pattern also
    contains a minimal one.

    Parameters
    ----------
    patterns : object
        Binary matrix with one row per commonality pattern and one column per variant.
    is_valid : object | None
        Boolean label per pattern row. ``None`` or an empty mask marks every row valid.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Candidates to filter. ``None`` or an empty sequence generates the candidates.
    unspecified_are_invalid : bool
        If True, every nonsingleton subset of a group must be a listed pattern.
    order : {"by_groups", "rgs"}
        Order of generated schemes. Supplied candidates keep their order.
    maximum_schemes, maximum_patterns, maximum_states : int | None
        Positive limits on results, pattern rows, and visited states, or ``None``.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Assignments in which no group contains an invalid pattern and, when requested, every
        nonsingleton subset of each group is listed.

    Raises
    ------
    ValueError
        If the matrix is not binary, the mask length differs from the row count, or a
        candidate width differs from the variant count.
    OverflowError
        If a work limit is exceeded.
    """
    binary = _pattern_matrix(patterns)
    if binary.size == 0:
        return ()
    _enforce_work_limit(binary.shape[0], maximum_patterns, "commonality filtering")
    if is_valid is None or np.asarray(is_valid).size == 0:
        valid = np.ones(binary.shape[0], dtype=np.bool_)
    else:
        valid = _binary_labels(is_valid, binary.shape[0], "is_valid")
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
    for pattern in sorted(binary[~valid], key=lambda row: int(np.sum(row))):
        if not any(np.all(previous <= pattern) for previous in minimal_invalid):
            minimal_invalid.append(np.asarray(pattern, dtype=np.bool_))

    def allowed(scheme: AssignmentScheme) -> bool:
        """Return whether no group shares an invalid or, optionally, an unlisted subset."""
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

    Each stack entry holds the labels so far and the member set of every group. Adding a variant to
    a group is rejected when the group then contains an invalid pattern, or, with
    ``unspecified_are_invalid``, when one of its ``2**m - m - 1`` nonsingleton subsets is unlisted.
    Both conditions persist in every larger group, so the whole branch can be skipped.

    Parameters
    ----------
    patterns : BoolArray, shape (n_patterns, n_variants)
        Commonality pattern rows.
    valid : BoolArray, shape (n_patterns,)
        True for a pattern that variants may share.
    unspecified_are_invalid : bool
        If True, every nonsingleton subset of a group must be a listed pattern.
    maximum_schemes : int | None
        Positive limit on completed assignments, or ``None``.
    maximum_states : int | None
        Positive limit on visited stack entries, or ``None``.

    Returns
    -------
    list[tuple[int, ...]]
        Zero-based group labels of the accepted assignments, in depth-first order.

    Raises
    ------
    OverflowError
        If a work limit is exceeded.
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


# ---------- packing values


@overload
def vectors_for_assignment_scheme(
    patterns: BoolArray,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]: ...


@overload
def vectors_for_assignment_scheme(
    patterns: Sequence[object],
    assignment: Sequence[AssignmentScheme],
    *pattern_values: object,
) -> ComponentAssignmentVectorization: ...


def vectors_for_assignment_scheme(
    patterns: object,
    assignment: AssignmentScheme | Sequence[AssignmentScheme],
    *pattern_values: object,
) -> tuple[np.ndarray, ...] | ComponentAssignmentVectorization:
    """Pack pattern-row values in assignment-group order.

    For each group, find the unique pattern row whose true entries are exactly the group members.
    Concatenate that row's values from each value matrix. The packed vector therefore has one
    block per shared component, in group-label order.

    Parameters
    ----------
    patterns : object
        Boolean pattern matrix with one column per variant, or one matrix per component type.
    assignment : AssignmentScheme | Sequence[AssignmentScheme]
        One scheme for one matrix, or one scheme per component.
    *pattern_values : object
        Matrices with one value row per pattern row. For several components, each value input is a
        sequence with one matrix per component.

    Returns
    -------
    tuple[np.ndarray, ...] | ComponentAssignmentVectorization
        One packed vector per value input, or a result grouped by component.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.

    Notes
    -----
    For patterns ``[[1, 1, 0], [0, 0, 1]]``, assignment ``(0, 0, 1)``, and values
    ``[[10, 20], [30, 40]]``, the packed vector is ``[10, 20, 30, 40]``.
    """
    if not _is_component_pattern_sequence(patterns):
        if not isinstance(assignment, AssignmentScheme):
            raise TypeError("single-component patterns require one AssignmentScheme")
        return _vectors_for_assignment_scheme_single(patterns, assignment, *pattern_values)
    assert isinstance(patterns, Sequence)
    component_patterns = tuple(patterns)
    if isinstance(assignment, AssignmentScheme):
        raise ValueError("multi-component patterns require one assignment per component")
    component_assignments = tuple(assignment)
    if len(component_assignments) != len(component_patterns):
        raise ValueError("assignment must contain one scheme per component type")
    values_by_input = _pattern_values_by_component(pattern_values, len(component_patterns))
    return ComponentAssignmentVectorization(
        tuple(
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
    )


def _vectors_for_assignment_scheme_single(
    patterns: object,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]:
    """Pack one component's value rows in assignment-group order.

    Reject duplicate pattern rows and memberships that no pattern row lists.

    Parameters
    ----------
    patterns : object
        Binary matrix with unique rows and one column per variant.
    assignment : AssignmentScheme
        Assignment whose width equals the variant count.
    *pattern_values : object
        Two-dimensional arrays with one value row per pattern row.

    Returns
    -------
    tuple[numpy.ndarray, ...]
        One vector per value input: the rows of the assignment groups concatenated in group
        order.

    Raises
    ------
    ValueError
        If the widths differ, a pattern row repeats, a value array is misaligned, or a group
        has no matching pattern row.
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
    """Return each value input as a tuple with one matrix per component type.

    Parameters
    ----------
    pattern_values : tuple[object, ...]
        Value inputs, each a sequence with one matrix per component type.
    number_components : int
        Number of component types.

    Returns
    -------
    tuple[tuple[object, ...], ...]
        One tuple of component matrices per value input.

    Raises
    ------
    TypeError
        If a value input is an array, text, or not a sequence.
    ValueError
        If a value input has a matrix count other than ``number_components``.
    """
    normalized: list[tuple[object, ...]] = []
    for value in pattern_values:
        if isinstance(value, (np.ndarray, str, bytes)) or not isinstance(value, Sequence):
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
) -> AssignmentVectorization: ...


@overload
def vectors_for_assignment_schemes(
    patterns: Sequence[object],
    *pattern_values: object,
    assignments: ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> ComponentAssignmentVectorization: ...


def vectors_for_assignment_schemes(
    patterns: object,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> AssignmentVectorization | ComponentAssignmentVectorization:
    """Pack pattern values for several assignments, supplied or generated from the patterns.

    Without assignments, generate every scheme whose groups match pattern rows exactly, as
    :func:`restricted_assignment_schemes` does, in ``"by_groups"`` order. Then pack each value input
    for every scheme as :func:`vectors_for_assignment_scheme` does.

    Parameters
    ----------
    patterns : object
        Boolean pattern matrix with one column per variant, or one matrix per component type.
    *pattern_values : object
        Matrices with one value row per pattern row; for several components, one matrix per
        component in each value input.
    assignments : object
        Flat schemes for one matrix, or one sequence (or None) per component. ``None`` or an empty
        sequence generates the schemes.
    maximum_schemes : int | None, default=100000
        Maximum number of schemes across components. ``None`` removes the limit.

    Returns
    -------
    AssignmentVectorization | ComponentAssignmentVectorization
        Arrays indexed first by assignment, or one such record per component.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types, or
        maximum_schemes is neither an integer nor None.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid, or
        maximum_schemes is below one.
    OverflowError
        Generated or selected schemes exceed maximum_schemes.
    """
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    if not _is_component_pattern_sequence(patterns):
        if isinstance(assignments, ComponentAssignmentSchemes):
            raise TypeError("single-component patterns require a flat assignment sequence")
        return _vectors_for_assignment_schemes_single(
            patterns,
            pattern_values,
            _flat_assignment_schemes(assignments),
            maximum_schemes,
        )
    assert isinstance(patterns, Sequence)
    component_patterns = tuple(patterns)
    selected_by_component = _assignments_by_component(assignments, len(component_patterns))
    values_by_input = _pattern_values_by_component(pattern_values, len(component_patterns))
    components: list[AssignmentVectorization] = []
    remaining = maximum_schemes
    for index, component_pattern in enumerate(component_patterns):
        component_result = _vectors_for_assignment_schemes_single(
            component_pattern,
            tuple(values[index] for values in values_by_input),
            selected_by_component[index],
            remaining,
        )
        components.append(component_result)
        if remaining is not None:
            remaining -= len(component_result.assignments)
    return ComponentAssignmentVectorization(tuple(components))


def _vectors_for_assignment_schemes_single(
    patterns: object,
    pattern_values: tuple[object, ...],
    assignments: Sequence[AssignmentScheme] | None,
    maximum_schemes: int | None,
) -> AssignmentVectorization:
    """Pack one component's values for its supplied or generated schemes.

    Parameters
    ----------
    patterns : object
        Binary matrix with one row per pattern and one column per variant.
    pattern_values : tuple[object, ...]
        Value matrices with one row per pattern row.
    assignments : Sequence[AssignmentScheme] | None
        Schemes to pack. ``None`` or an empty sequence generates the restricted schemes in
        ``"by_groups"`` order.
    maximum_schemes : int | None
        Positive limit on the number of schemes, or ``None``.

    Returns
    -------
    AssignmentVectorization
        The schemes and, for each scheme, one packed vector per value input.

    Raises
    ------
    ValueError
        If a pattern, a value array, or a scheme is invalid.
    OverflowError
        If the scheme count exceeds ``maximum_schemes``.
    """
    normalized = _pattern_matrix(patterns)
    selected = (
        _restricted_assignment_schemes_single(normalized, "by_groups", maximum_schemes, None)
        if assignments is None or len(assignments) == 0
        else tuple(assignments)
    )
    _enforce_work_limit(len(selected), maximum_schemes, "assignment vectorization")
    packed = tuple(
        _vectors_for_assignment_scheme_single(normalized, assignment, *pattern_values)
        for assignment in selected
    )
    return AssignmentVectorization(selected, packed)
