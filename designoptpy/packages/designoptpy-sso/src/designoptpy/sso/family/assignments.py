# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Count, enumerate, restrict, and pack product-family assignments.

An assignment gives each product variant a group label. Variants with the same label share one
component design. Mathematically, an assignment is a set partition of the variants.
This module covers the complete discrete assignment space:

- counting partitions with Stirling and Bell numbers;
- enumerating every partition, eagerly, one at a time, or within a budget of search states;
- enumerating binary vectors and commonality patterns;
- restricting partitions to allowed commonality patterns;
- relabeling arbitrary group labels in canonical order;
- packing pattern values into assignment vectors.

A commonality pattern is a Boolean row with one entry per variant. Its true entries select variants
that may share one component design.

Labels are stored as a restricted-growth string (RGS). The first label is zero. Each later label is
an existing label or the next unused label. Each partition therefore has exactly one label string.
The number of partitions of ``n`` variants is the Bell number ``B(n)``. It grows faster than
exponentially: ``B(10) = 115975`` and ``B(15) = 1382958545``. A complete eager enumeration has no
item cap: it costs time and memory proportional to ``B(n) * n`` and raises ``MemoryError`` when the
result does not fit. Estimate the count with :func:`bell_number` first.
:func:`enumerate_assignment_schemes` bounds the work instead: its ``evaluation_budget`` limits the
visited search states, and its result says whether the enumeration is complete. A prefix of an
``iter_*`` generator, taken with :func:`itertools.islice`, bounds only the number of returned
items. Restricted searches prune a partial assignment as soon as one of its groups cannot become
an allowed pattern. They can therefore solve cases whose Bell number is far too large to
enumerate. Their ``evaluation_budget`` limits the visited search states, in the same unit, and
returns the schemes found so far with an explicit completion flag. The two enumeration orders are
``"by-groups"`` (increasing group count, then labels) and ``"restricted-growth"`` (depth-first
generation order).

Functions that accept a single pattern matrix describe one component type. A sequence of matrices
describes independent component types, which share one evaluation budget.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from math import comb
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer

type OrderMode = Literal["by-groups", "restricted-growth"]
type EnumerationStopReason = Literal["completed", "evaluation-budget"]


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
        """Normalize integer labels and validate their restricted-growth order.

        No call-time inputs.

        The method reads ``groups`` from this assignment and converts it to a tuple of
        integers.
        Labels are nonnegative, start at zero, and can introduce only the next unused label.
        This restricted-growth rule gives each set partition one canonical label vector.

        Returns
        -------
        None
            No return value.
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
        """Return the number of distinct groups, or zero for an empty assignment.

        No call-time inputs.

        Returns
        -------
        int
            Maximum canonical group label plus one, or zero for an empty assignment.
            Restricted-growth labels contain no skipped group numbers.
        """
        return max(self.groups, default=-1) + 1

    @property
    def memberships(self) -> tuple[tuple[int, ...], ...]:
        """Return one tuple of zero-based variant indices per group, in label order.

        No call-time inputs.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            One tuple of zero-based variant indices per group, in increasing group-label
            order. Variant order follows the assignment vector.
        """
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
        """Copy component sequences to tuples and require AssignmentScheme entries.

        No call-time inputs.

        The method reads ``schemes_by_component`` and requires AssignmentScheme entries in
        each component sequence. It stores tuples to retain component and scheme order. This
        constructor checks entry types; it does not compare variant counts across components.

        Returns
        -------
        None
            No return value.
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

        No call-time inputs.

        Returns
        -------
        int
            Number of component assignment collections, including empty collections.
        """
        return len(self.schemes_by_component)


@dataclass(frozen=True, slots=True)
class RestrictedAssignmentEnumeration[SchemesT]:
    """Schemes of a restricted assignment search and the completion status of that search.

    A finite evaluation budget can stop the search before it visits every search state. The
    schemes found until then are complete assignments whose groups all match allowed rows; the
    status says whether other schemes can exist.

    Attributes
    ----------
    schemes : tuple[AssignmentScheme, ...] or ComponentAssignmentSchemes
        Schemes of one component type, or schemes grouped by component type. After a budget
        stop, the component types that the search did not reach have empty scheme tuples.
    complete : bool
        Whether the search visited every state. It describes the requested work, not
        feasibility.
    stop_reason : {"completed", "evaluation-budget"}
        Why the search ended.
    visited_states : int
        Search states entered, across all component types. A search state is one partial
        assignment.
    """

    schemes: SchemesT
    complete: bool
    stop_reason: EnumerationStopReason
    visited_states: int


@dataclass(frozen=True, slots=True)
class AssignmentEnumeration:
    """Schemes of a budgeted unrestricted enumeration and the completion status of that search.

    :func:`enumerate_assignment_schemes` returns this record. A finite evaluation budget can stop
    the search before it visits every search state. The schemes found until then are a prefix
    of the complete enumeration in the requested order.

    Attributes
    ----------
    schemes : tuple[AssignmentScheme, ...]
        Canonical schemes found, in the order of :func:`iter_assignment_schemes`.
    complete : bool
        Whether the search visited every state, so that ``schemes`` holds every partition. It
        describes the requested work only.
    stop_reason : {"completed", "evaluation-budget"}
        Why the search ended.
    visited_states : int
        Search states entered. A search state is one partial assignment: a restricted-growth
        prefix of length one or more. The empty partition of zero variants is one state.
    """

    schemes: tuple[AssignmentScheme, ...]
    complete: bool
    stop_reason: EnumerationStopReason
    visited_states: int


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
        """Return the assignment schemes of every component, in component order.

        No call-time inputs.

        Returns
        -------
        ComponentAssignmentSchemes
            Assignment collections extracted in the stored component order.
        """
        return ComponentAssignmentSchemes(
            tuple(component.assignments for component in self.components)
        )


# ---------- input rules


def _validate_evaluation_budget(value: int | None, name: str) -> int | None:
    """Return an optional work budget: a nonnegative integer, or None, which means no limit.

    A budget counts units of work, for example visited search states or processed assignments.
    Zero is valid: it requests no work and returns an empty, incomplete result.

    Parameters
    ----------
    value : int or None
        Candidate budget.
    name : str
        Budget name used in the error messages.

    Returns
    -------
    int or None
        The budget as a built-in nonnegative integer, or None.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or is neither an integer nor None.
    ValueError
        If ``value`` is a negative integer.
    """
    return None if value is None else validate_integer(value, name, minimum=0)


def _normalize_order_mode(order: str) -> OrderMode:
    """Return ``"by-groups"`` or ``"restricted-growth"``; reject every other spelling.

    ``"by-groups"`` sorts assignments by group count, then by labels.
    ``"restricted-growth"`` keeps the depth-first restricted-growth generation order.
    Both orders contain the same assignments.

    Parameters
    ----------
    order : str
        Requested order.

    Returns
    -------
    OrderMode
        ``"by-groups"`` or ``"restricted-growth"``.

    Raises
    ------
    ValueError
        If ``order`` is another value.
    """
    if order == "by-groups":
        return "by-groups"
    if order == "restricted-growth":
        return "restricted-growth"
    raise ValueError("order must be 'by-groups' or 'restricted-growth'")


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

    Parameters
    ----------
    value : object
        Candidate Boolean pattern matrix or collection of matrices.

    Returns
    -------
    bool
        False for arrays, strings, bytes, nonsequences, and rectangular 2-D numeric
        sequences. True for other sequences, including ragged component matrices.
        This selects dispatch; it does not validate individual pattern entries.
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

    The generator uses the recurrence ``S(m, k) = k S(m - 1, k) + S(m - 1, k - 1)``. The new
    element either joins
    one of the ``k`` existing groups or opens a new group. ``S(0, 0) = 1`` starts the recurrence.

    Parameters
    ----------
    n_elements : int
        Nonnegative number of labeled elements. Zero yields no rows.

    Yields
    ------
    list[int]
        Row ``m`` with ``m + 1`` exact integer entries. Entry ``k`` counts the partitions of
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

    For zero elements, the function returns the conventional ``S(0, 0) = B(0) = 1`` as a
    one-entry row and table.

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
    order: OrderMode = "by-groups",
) -> Iterator[AssignmentScheme]:
    """Yield every set partition once, without storing the complete collection.

    Generate restricted-growth strings by depth-first search and yield one canonical assignment at
    a time. ``"by-groups"`` runs one pruned search per group count, from one group to
    ``n_variants`` groups. The iterator does not compute a Bell number first, so a caller can
    consume a short prefix of a huge space, for example with :func:`itertools.islice`.

    Parameters
    ----------
    n_variants : int
        Number of product variants in each assignment.
    order : {"by-groups", "restricted-growth"}
        ``"by-groups"`` yields increasing group count, then label order.
        ``"restricted-growth"`` yields restricted-growth generation order.

    Yields
    ------
    AssignmentScheme
        Canonical assignments in the requested repeatable order; ``B(n_variants)`` in total.

    Raises
    ------
    TypeError
        The count is not an integer.
    ValueError
        The count or the order violates its input rule.

    Notes
    -----
    The search stack holds ``O(n_variants)`` entries, so memory does not grow with the number of
    yielded schemes. Complete consumption takes time proportional to ``B(n_variants) * n_variants``.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    normalized_order = _normalize_order_mode(order)
    strings: Iterator[tuple[int, ...]]
    if n_variants == 0:
        strings = iter(((),))
    elif normalized_order == "restricted-growth":
        strings = _restricted_growth_strings(n_variants)
    else:
        strings = (
            labels
            for groups in range(1, n_variants + 1)
            for labels in _restricted_growth_strings(n_variants, groups)
        )
    for labels in strings:
        yield AssignmentScheme(labels)


def all_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by-groups",
) -> tuple[AssignmentScheme, ...]:
    """Return every set partition of ``n_variants`` as restricted-growth strings.

    The function collects :func:`iter_assignment_schemes` into a tuple. There is no item cap:
    the call runs until the tuple is complete or raises ``MemoryError``.

    Parameters
    ----------
    n_variants : int
        Number of product variants in each assignment.
    order : {"by-groups", "restricted-growth"}
        ``"by-groups"`` sorts by group count, then labels. ``"restricted-growth"`` keeps
        generation order.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        All ``B(n_variants)`` canonical schemes in the requested order.

    Raises
    ------
    TypeError
        The count is not an integer.
    ValueError
        The count or the order violates its input rule.
    MemoryError
        The complete tuple does not fit in memory.

    Notes
    -----
    Time and memory grow as ``B(n_variants) * n_variants``: ``B(10) = 115975``, ``B(13)`` is
    about 2.8e7, and ``B(15)`` about 1.4e9. Check :func:`bell_number` before a large request.
    :func:`enumerate_assignment_schemes` bounds the work with a state budget and reports
    whether the result is complete; a prefix of :func:`iter_assignment_schemes` bounds only the
    number of returned schemes.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    order = _normalize_order_mode(order)
    return tuple(iter_assignment_schemes(n_variants, order=order))


def enumerate_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by-groups",
    evaluation_budget: int | None = None,
) -> AssignmentEnumeration:
    """Enumerate every set partition within a budget of visited search states.

    The function builds restricted-growth strings by depth-first search and counts each search
    state once, when the search enters it. A search state is one partial assignment, a prefix
    of length ``L >= 1``. Resuming a state to try its next label costs nothing. A state of
    length ``n_variants`` yields its scheme when the search enters it.

    - ``"restricted-growth"`` runs one traversal from the root state ``(0,)``. A state of length
      ``L < n_variants`` with largest label ``m`` has the children labels ``0, ..., m + 1``, in
      increasing order. The complete traversal visits ``B(1) + ... + B(n_variants)`` states.
    - ``"by-groups"`` runs one traversal per target group count ``t = 1, ..., n_variants``,
      each from the root. The search enters a child of length ``L`` with ``g`` groups only when
      ``g <= t`` and ``g + (n_variants - L) >= t``; the other positions could not reach ``t``
      groups otherwise. A skipped child costs nothing. The counts add over the targets.

    Immediately before the search enters a state, it stops when ``visited_states`` equals
    ``evaluation_budget``. A search that needs exactly ``evaluation_budget`` states completes.

    Parameters
    ----------
    n_variants : int
        Nonnegative number of product variants in each assignment.
    order : {"by-groups", "restricted-growth"}, default="by-groups"
        ``"by-groups"`` yields increasing group count, then label order.
        ``"restricted-growth"`` yields restricted-growth generation order. Both orders equal
        the order of :func:`iter_assignment_schemes`.
    evaluation_budget : int | None, default=None
        Maximum number of entered search states. ``None`` means no limit; ``0`` enters no
        state and returns no scheme.

    Returns
    -------
    AssignmentEnumeration
        The schemes found, ``complete``, ``stop_reason`` (``"completed"`` or
        ``"evaluation-budget"``), and ``visited_states``. A budget stop returns a prefix of the
        complete enumeration in the same order. ``n_variants = 0`` enters one state, the empty
        partition: it gives ``((),)`` with a budget of at least one, and no scheme with a
        budget of zero.

    Raises
    ------
    TypeError
        The count or the budget is a Boolean or not an integer.
    ValueError
        The count or the budget is negative, or the order is another value.

    Notes
    -----
    The complete counts are ``1, 4, 12, 35, 110`` states (``"by-groups"``) and
    ``1, 3, 8, 23, 75`` states (``"restricted-growth"``) for one to five variants. The
    group-count traversals visit more states, because each target repeats the shared prefixes.
    A partial result holds no checkpoint, so a later call cannot resume it. The search stack
    holds ``O(n_variants**2)`` entries; the returned tuple grows with the schemes found.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    evaluation_budget = _validate_evaluation_budget(evaluation_budget, "evaluation_budget")
    normalized_order = _normalize_order_mode(order)
    if n_variants == 0:
        if evaluation_budget == 0:
            return AssignmentEnumeration((), False, "evaluation-budget", 0)
        return AssignmentEnumeration((AssignmentScheme(()),), True, "completed", 1)
    targets: tuple[int | None, ...] = (
        (None,) if normalized_order == "restricted-growth" else tuple(range(1, n_variants + 1))
    )
    schemes: list[AssignmentScheme] = []
    labels = [0] * n_variants
    visited = 0
    for target in targets:
        # Each frame (length, maximum, label) is one state to enter: write ``label`` at position
        # ``length - 1``. Children are pushed in decreasing label order, so they are entered in
        # increasing order, and a state's subtree is complete before its next sibling.
        stack = [(1, 0, 0)]
        while stack:
            length, maximum, label = stack.pop()
            if evaluation_budget is not None and visited == evaluation_budget:
                return AssignmentEnumeration(tuple(schemes), False, "evaluation-budget", visited)
            visited += 1
            labels[length - 1] = label
            if length == n_variants:
                schemes.append(AssignmentScheme(tuple(labels)))
                continue
            for child in range(maximum + 1, -1, -1):
                child_maximum = max(maximum, child)
                groups = child_maximum + 1
                if target is not None and (
                    groups > target or groups + n_variants - (length + 1) < target
                ):
                    continue
                stack.append((length + 1, child_maximum, child))
    return AssignmentEnumeration(tuple(schemes), True, "completed", visited)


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

    Each array holds equal-width blocks along its final axis, one block per distinct original
    label. The blocks follow the ascending order of the distinct labels: for ``N`` distinct labels
    and ``K`` columns per block, the label of rank ``j`` (zero-based, ascending) owns the columns
    ``j * K`` to ``(j + 1) * K - 1``. The label values themselves need not be consecutive, so
    gapped labels such as ``[9, 5, 9]`` need no array columns for the unused values. The function
    relabels the groups by first appearance (see :func:`canonicalize_assignment`) and moves each
    block to the position of its new label, so each group keeps its own values. Leading array
    dimensions are preserved.

    Example: labels ``[9, 5, 9]`` with the array ``[[50, 51, 90, 91]]`` (label 5 owns columns 0-1,
    label 9 owns columns 2-3) give the labels ``(0, 1, 0)`` and ``[[90, 91, 50, 51]]``. For the
    labels ``0, ..., N - 1``, the rank of a label equals its value.

    Parameters
    ----------
    groups : array_like
        Nonempty one-dimensional array of finite nonnegative integer group labels in variant
        order.
    *grouped_arrays : array_like
        Arrays with at least one dimension, whose final-axis length is a multiple of the number
        of distinct labels. A one-dimensional array is one row of blocks.

    Returns
    -------
    tuple[AssignmentScheme, tuple[np.ndarray, ...]]
        Canonical scheme and the reordered arrays, with the shapes and data types of the inputs.

    Raises
    ------
    ValueError
        The labels are not a nonempty one-dimensional real array, are not finite integers, or are
        negative. An array is zero-dimensional or its final-axis length does not divide evenly by
        the number of distinct labels.
    """
    values = np.asarray(groups)
    if values.ndim != 1 or values.size == 0 or np.iscomplexobj(values):
        raise ValueError("groups must be a nonempty one-dimensional real array")
    numeric = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(numeric)) or not np.array_equal(numeric, np.rint(numeric)):
        raise ValueError("groups must contain finite integer labels")
    integer = np.asarray(numeric, dtype=np.int64)
    # Distinct labels in first-appearance order: entry ``g`` becomes canonical label ``g``.
    unique = tuple(dict.fromkeys(integer.tolist()))
    assignment = canonicalize_assignment(integer)
    # The blocks of an array follow the ascending distinct labels, so a label owns the block of
    # its rank, not of its value.
    rank = {label: position for position, label in enumerate(sorted(unique))}
    reordered: list[np.ndarray] = []
    for value in grouped_arrays:
        array = np.asarray(value)
        if array.ndim == 0 or array.shape[-1] % len(unique) != 0:
            raise ValueError("grouped array columns must divide evenly by the group count")
        width = array.shape[-1] // len(unique)
        output = np.empty_like(array)
        for new_group, old_group in enumerate(unique):
            old_block = rank[old_group]
            old_slice = slice(old_block * width, (old_block + 1) * width)
            new_slice = slice(new_group * width, (new_group + 1) * width)
            output[..., new_slice] = array[..., old_slice]
        reordered.append(output)
    return assignment, tuple(reordered)


# ---------- binary vectors and patterns


def all_binary_vectors(n_elements: int, n_ones: int) -> BoolArray:
    """Return every Boolean row of length ``n_elements`` with exactly ``n_ones`` true entries.

    The function chooses every combination of ``n_ones`` indices in lexicographic order and
    marks them true. The result holds ``C(n_elements, n_ones) * n_elements`` Boolean entries.
    There is no item cap: the call raises ``MemoryError`` when the result does not fit.

    Parameters
    ----------
    n_elements : int
        Length of each vector.
    n_ones : int
        Required number of true entries. More than ``n_elements`` gives zero rows.

    Returns
    -------
    BoolArray
        Matrix with shape ``(C(n_elements, n_ones), n_elements)``.

    Raises
    ------
    TypeError
        A count is not an integer.
    ValueError
        A count is negative.
    MemoryError
        The matrix does not fit in memory.
    """
    n_elements = validate_integer(n_elements, "n_elements", minimum=0)
    n_ones = validate_integer(n_ones, "n_ones", minimum=0)
    if n_ones > n_elements:
        return np.empty((0, n_elements), dtype=np.bool_)
    result = np.zeros((comb(n_elements, n_ones), n_elements), dtype=np.bool_)
    for row, active in enumerate(combinations(range(n_elements), n_ones)):
        result[row, list(active)] = True
    return result


def iter_binary_vectors(n_elements: int, n_ones: int) -> Iterator[BoolArray]:
    """Yield the rows of :func:`all_binary_vectors` one at a time, in the same order.

    Parameters
    ----------
    n_elements : int
        Length of each vector.
    n_ones : int
        Required number of true entries.

    Yields
    ------
    BoolArray
        One independently owned vector; ``C(n_elements, n_ones)`` in total.

    Raises
    ------
    TypeError
        A count is not an integer.
    ValueError
        A count is negative.
    """
    n_elements = validate_integer(n_elements, "n_elements", minimum=0)
    n_ones = validate_integer(n_ones, "n_ones", minimum=0)
    if n_ones > n_elements:
        return
    for active in combinations(range(n_elements), n_ones):
        vector = np.zeros(n_elements, dtype=np.bool_)
        vector[list(active)] = True
        yield vector


def all_commonality_patterns(
    n_variants: int,
    *,
    exclude_singletons: bool = False,
    sort_by_shared_count: bool = True,
) -> BoolArray:
    """Return every nonempty subset of product variants as a Boolean pattern row.

    Each row selects variants that may share one component. The matrix has ``2**n - 1`` rows
    (``2**n - 1 - n`` without singletons) and ``n`` columns. There is no item cap: the call
    raises ``MemoryError`` when the result does not fit.

    Parameters
    ----------
    n_variants : int
        Number of product variants, one column each.
    exclude_singletons : bool
        If true, omit rows that select exactly one variant. The all-false row is always omitted.
    sort_by_shared_count : bool
        If true, stably order rows by decreasing number of selected variants. Otherwise keep
        Boolean-product order.

    Returns
    -------
    BoolArray
        Pattern matrix with one column per variant.

    Raises
    ------
    TypeError
        The count is not an integer.
    ValueError
        The count is negative.
    MemoryError
        The matrix does not fit in memory.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    if n_variants == 0:
        return np.empty((0, 0), dtype=np.bool_)
    # Each of the 2**n rows needs n bytes for its Booleans and 8 bytes for its uint64 row index,
    # its row sum, and its sort position. NumPy raises ValueError, not MemoryError, for an array
    # larger than the largest index, so this size check comes before every allocation. The
    # first test avoids the integer arithmetic of a huge count.
    if n_variants >= 63 or 2**n_variants * max(n_variants, 8) > np.iinfo(np.intp).max:
        raise MemoryError(f"the 2**{n_variants} commonality patterns do not fit in memory")
    rows = np.arange(2**n_variants, dtype=np.uint64)
    patterns = np.empty((rows.size, n_variants), dtype=np.bool_)
    # Bit n - 1 - j of the row index selects variant j. This is the Boolean-product order of
    # itertools.product((False, True), repeat=n), in which the last column changes fastest.
    for column in range(n_variants):
        patterns[:, column] = (rows >> np.uint64(n_variants - 1 - column)) & np.uint64(1)
    counts = np.sum(patterns, axis=1)
    keep = counts > (1 if exclude_singletons else 0)
    patterns, counts = patterns[keep], counts[keep]
    if sort_by_shared_count:
        patterns = patterns[np.argsort(-counts, kind="stable")]
    return patterns


def iter_commonality_patterns(
    n_variants: int,
    *,
    exclude_singletons: bool = False,
    sort_by_shared_count: bool = True,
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

    Yields
    ------
    BoolArray
        One independently owned pattern.

    Raises
    ------
    TypeError
        The count is not an integer.
    ValueError
        The count is negative.
    """
    n_variants = validate_integer(n_variants, "n_variants", minimum=0)
    minimum = 1 if exclude_singletons else 0

    def active_indices() -> Iterator[tuple[int, ...]]:
        """Yield the selected indices of each pattern in the requested order.

        No call-time inputs.

        Yields
        ------
        tuple[int, ...]
            Zero-based active variant indices of each eligible pattern. Patterns have
            more active entries than the enclosing minimum. Shared-count order enumerates
            larger patterns first; the other mode follows Boolean product order.
        """
        if not sort_by_shared_count:
            for values in product((False, True), repeat=n_variants):
                if sum(values) > minimum:
                    yield tuple(index for index, value in enumerate(values) if value)
            return
        for cardinality in range(n_variants, minimum, -1):
            for inactive in combinations(range(n_variants), n_variants - cardinality):
                skipped = set(inactive)
                yield tuple(index for index in range(n_variants) if index not in skipped)

    for active in active_indices():
        vector = np.zeros(n_variants, dtype=np.bool_)
        vector[list(active)] = True
        yield vector


def increase_binary_cardinality(binary_vectors: ArrayLike) -> BoolArray:
    """Return the unique rows formed by activating one additional entry of each input row.

    Every input row must have the same number of true entries. The result is sorted by descending
    binary value. Level-wise commonality validation uses this step to grow feasible patterns by
    one variant.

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
    width = vectors.shape[1]
    if width > 63:
        # A row code needs one bit per column; wider rows activate entries one by one.
        expanded: set[tuple[bool, ...]] = set()
        for vector in vectors:
            for index in np.flatnonzero(~vector):
                candidate = vector.copy()
                candidate[index] = True
                expanded.add(tuple(bool(value) for value in candidate))
        return np.asarray(sorted(expanded, reverse=True), dtype=np.bool_)
    # Column j is bit width - 1 - j of an integer row code, so the descending code order is the
    # descending binary order with the first column most significant. Activating the inactive
    # entry j of a row sets bit width - 1 - j of its code.
    weights = np.uint64(1) << np.arange(width - 1, -1, -1, dtype=np.uint64)
    codes = np.bitwise_or.reduce(np.where(vectors, weights, np.uint64(0)), axis=1)
    grown = np.unique((codes[:, None] | weights[None, :])[~vectors])[::-1]
    rows: BoolArray = (grown[:, None] & weights[None, :]) != 0
    return rows


# ---------- allowed patterns


@overload
def restricted_assignment_schemes(
    allowed_patterns: BoolArray,
    *,
    order: OrderMode = "by-groups",
    evaluation_budget: int | None = None,
) -> RestrictedAssignmentEnumeration[tuple[AssignmentScheme, ...]]:
    """Enumerate canonical assignments allowed by one Boolean pattern matrix.

    Parameters
    ----------
    allowed_patterns : ndarray of bool, shape (n_patterns, n_variants)
        Allowed group memberships. Empty and duplicate rows are discarded.
    order : {"by-groups", "restricted-growth"}, default="by-groups"
        Sort by group count then labels, or retain restricted-growth generation order.
    evaluation_budget : int or None, default=None
        Nonnegative visited-state cap. None leaves the search uncapped; zero visits no state.

    Returns
    -------
    RestrictedAssignmentEnumeration[tuple[AssignmentScheme, ...]]
        Found schemes, visited-state count, and completion evidence. A budget stop
        returns the schemes found so far with complete=False and evaluation-budget status.

    Notes
    -----
    Pruned depth-first search extends a canonical group-label vector only while each
    partial group can match an allowed row. A complete group must equal a row exactly.
    An incomplete enumeration does not establish that no further schemes exist.
    """
    ...


@overload
def restricted_assignment_schemes(
    allowed_patterns: Sequence[object],
    *,
    order: OrderMode = "by-groups",
    evaluation_budget: int | None = None,
) -> RestrictedAssignmentEnumeration[ComponentAssignmentSchemes]:
    """Enumerate allowed assignments separately for several component types.

    Parameters
    ----------
    allowed_patterns : Sequence of Boolean matrices
        One (n_patterns, n_variants) matrix per independent component type.
        Empty and duplicate rows of each matrix are discarded.
    order : {"by-groups", "restricted-growth"}, default="by-groups"
        Sort each component by group count then labels, or retain generation order.
    evaluation_budget : int or None, default=None
        Nonnegative visited-state cap shared across components. None leaves it uncapped.

    Returns
    -------
    RestrictedAssignmentEnumeration[ComponentAssignmentSchemes]
        Schemes in component order, total visited states, and completion evidence.
        A budget stop sets complete=False; components not searched receive empty tuples.

    Notes
    -----
    Each component uses pruned depth-first search of canonical group labels. Its groups
    must match allowed rows exactly. Empty results after a budget stop do not certify
    that the corresponding component has no allowed assignment.
    """
    ...


def restricted_assignment_schemes(
    allowed_patterns: object,
    *,
    order: OrderMode = "by-groups",
    evaluation_budget: int | None = None,
) -> (
    RestrictedAssignmentEnumeration[tuple[AssignmentScheme, ...]]
    | RestrictedAssignmentEnumeration[ComponentAssignmentSchemes]
):
    """Return the assignments whose groups all match allowed pattern rows exactly.

    Drop empty and duplicate pattern rows. Then build restricted-growth strings by pruned
    depth-first search: discard a partial assignment as soon as one of its groups cannot grow into
    an allowed row. At a completed assignment, every group must equal an allowed row. A finite
    ``evaluation_budget`` stops the search before it enters the next state; the schemes found
    until then are returned with ``complete=False``.

    Parameters
    ----------
    allowed_patterns : object
        Boolean pattern matrix with one column per variant, or a sequence of such matrices, one per
        independent component type.
    order : {"by-groups", "restricted-growth"}
        ``"by-groups"`` sorts by group count, then labels. ``"restricted-growth"`` keeps
        generation order.
    evaluation_budget : int | None, default=None
        Maximum number of visited search states, shared across all component types. A search
        state is one partial assignment. ``None`` means no limit; ``0`` visits no state.

    Returns
    -------
    RestrictedAssignmentEnumeration
        Schemes for one matrix, or schemes grouped by component for a sequence of matrices,
        with ``complete``, ``stop_reason`` (``"completed"`` or ``"evaluation-budget"``), and
        ``visited_states``. Component types after a budget stop receive empty scheme tuples.

    Raises
    ------
    TypeError
        The budget is neither an integer nor None.
    ValueError
        Patterns, order, or the budget violate their input rules.

    Notes
    -----
    The complete partition space of 16 variants has ``B(16) > 10**10`` members. With sliding
    windows of four variants as allowed rows, pruning finds the single valid assignment directly.
    One work measure, the visited search states, bounds the search; the number of retained
    schemes is a result, not a limit. The pruning tests each partial group against the allowed
    rows that contain its members and exclude the variants of the other groups.
    """
    evaluation_budget = _validate_evaluation_budget(evaluation_budget, "evaluation_budget")
    order = _normalize_order_mode(order)
    if not _is_component_pattern_sequence(allowed_patterns):
        schemes, complete, visited = _restricted_assignment_schemes_single(
            allowed_patterns, order, evaluation_budget
        )
        return RestrictedAssignmentEnumeration(
            schemes, complete, "completed" if complete else "evaluation-budget", visited
        )
    assert isinstance(allowed_patterns, Sequence)
    results: list[tuple[AssignmentScheme, ...]] = []
    visited_total = 0
    complete = True
    for pattern in allowed_patterns:
        if not complete:
            _pattern_matrix(pattern, "allowed_patterns")
            results.append(())
            continue
        remaining = None if evaluation_budget is None else evaluation_budget - visited_total
        component, complete, visited = _restricted_assignment_schemes_single(
            pattern, order, remaining
        )
        results.append(component)
        visited_total += visited
    return RestrictedAssignmentEnumeration(
        ComponentAssignmentSchemes(tuple(results)),
        complete,
        "completed" if complete else "evaluation-budget",
        visited_total,
    )


def _restricted_assignment_schemes_single(
    allowed_patterns: object,
    order: OrderMode,
    evaluation_budget: int | None,
) -> tuple[tuple[AssignmentScheme, ...], bool, int]:
    """Return the restricted schemes of one component type in the requested order.

    Parameters
    ----------
    allowed_patterns : object
        Binary matrix with one row per allowed group pattern and one column per variant.
    order : {"by-groups", "restricted-growth"}
        Group-count order or restricted-growth generation order.
    evaluation_budget : int | None
        Nonnegative limit on visited search states, or ``None``.

    Returns
    -------
    tuple[tuple[AssignmentScheme, ...], bool, int]
        The assignments found, whose groups all equal allowed rows; whether the search
        completed; and the visited states. An empty matrix gives ``()``, complete, and zero.

    Raises
    ------
    ValueError
        If the matrix is not binary.
    """
    patterns = _pattern_matrix(allowed_patterns, "allowed_patterns")
    if patterns.size == 0:
        return (), True, 0
    allowed = _normalize_allowed_patterns(patterns)
    groups, complete, visited = _generate_allowed_assignment_schemes(
        patterns.shape[1], allowed, evaluation_budget
    )
    if order == "by-groups":
        groups.sort(key=lambda labels: (max(labels, default=-1) + 1, labels))
    return tuple(AssignmentScheme(labels) for labels in groups), complete, visited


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
    evaluation_budget: int | None,
) -> tuple[list[tuple[int, ...]], bool, int]:
    """Enumerate restricted-growth strings whose groups match allowed rows, by pruned search.

    For each partial group, the search tracks the allowed rows that contain all of its members
    and none of the variants assigned to other groups. When a variant joins one group, the
    search removes rows that require it from every other group. A new group cannot contain
    previously assigned variants. If a group has no candidate row left, or no candidate row is
    large enough, the search discards the branch. At a completed assignment, it requires each
    group size to equal the size of one of its candidate rows.

    The candidate rows of a group form a bit set: bit ``r`` of an integer marks allowed row ``r``.
    Set intersection is then one bitwise AND. Restricted-growth labels start at 0 and introduce
    each new group with the next unused label. Depth-first search completes one partial assignment
    before it returns to an alternative.

    A search state is one partial assignment. The budget counts each state once, when the search
    enters it. Resuming a state to try its
    next label is free. The empty partition of zero variants is one state.

    Parameters
    ----------
    n_variants : int
        Nonnegative number of product variants.
    allowed : BoolArray, shape (n_allowed, n_variants)
        Nonempty unique allowed rows from :func:`_normalize_allowed_patterns`.
    evaluation_budget : int | None
        Nonnegative limit on entered search states, or ``None``.

    Returns
    -------
    tuple[list[tuple[int, ...]], bool, int]
        Zero-based restricted-growth strings found, in generation (``"restricted-growth"``)
        order; whether the search completed; and the entered states.
    """
    if n_variants == 0:
        if evaluation_budget == 0:
            return [], False, 0
        return [()], True, 1
    if allowed.shape[0] == 0:
        return [], True, 0
    column_masks: list[int] = []
    for variant in range(n_variants):
        mask = 0
        for row in np.flatnonzero(allowed[:, variant]).tolist():
            mask |= 1 << row
        column_masks.append(mask)
    if any(mask == 0 for mask in column_masks):
        return [], True, 0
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
    complete = True
    while stack:
        (
            position,
            n_groups,
            next_group,
            undo_group,
            undo_compatible,
            undo_size,
            undo_append,
        ) = stack.pop()
        # A frame with next_group == 0 enters a new state; later frames of it resume the state.
        if next_group == 0:
            if evaluation_budget is not None and visited_states >= evaluation_budget:
                complete = False
                break
            visited_states += 1
        if position == n_variants:
            if all(size_eq[group_size[group]] & compatible[group] for group in range(n_groups)):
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
    return schemes, complete, visited_states


# ---------- packing values


@overload
def vectors_for_assignment_scheme(
    patterns: BoolArray,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]:
    """Pack one component's pattern values in canonical assignment-group order.

    Parameters
    ----------
    patterns : ndarray of bool, shape (n_patterns, n_variants)
        Unique group-membership rows.
    assignment : AssignmentScheme
        Canonical labels for the n_variants variants.
    *pattern_values : array_like
        Zero or more value matrices, each with n_patterns rows. Values may have any
        NumPy-compatible dtype; this operation does not interpret their numeric units.

    Returns
    -------
    tuple of ndarray
        One flat vector per value matrix, containing the matching row for each group
        in group-label order. No value matrices gives an empty tuple.

    Notes
    -----
    For each value matrix, every group must match exactly one pattern row. Concatenating
    those rows preserves the association between shared groups and their design values.
    """
    ...


@overload
def vectors_for_assignment_scheme(
    patterns: Sequence[object],
    assignment: Sequence[AssignmentScheme],
    *pattern_values: object,
) -> ComponentAssignmentVectorization:
    """Pack one assignment per component from separate pattern-value matrices.

    Parameters
    ----------
    patterns : Sequence of Boolean matrices
        Unique group-membership rows for each component type.
    assignment : Sequence[AssignmentScheme]
        One canonical assignment per component, in the same order as patterns.
    *pattern_values : Sequence of matrices
        Zero or more value inputs. Each input supplies one matrix per component;
        each matrix has one row per corresponding pattern row.

    Returns
    -------
    ComponentAssignmentVectorization
        One AssignmentVectorization per component, with the supplied scheme and one
        packed vector per value input. Component and input orders remain unchanged.

    Notes
    -----
    Each component matches its assignment groups to exact Boolean pattern rows, then
    concatenates their value rows in group-label order. This operation packs evidence;
    it does not optimize or validate the physical meaning of the stored values.
    """
    ...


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

    The function rejects duplicate pattern rows and memberships that no pattern row lists.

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
    _check_pattern_width(binary, assignment)
    return _pack_pattern_values(
        _pattern_rows(binary), _pattern_value_arrays(pattern_values, binary), assignment
    )


def _check_pattern_width(binary: BoolArray, assignment: AssignmentScheme) -> None:
    """Require one pattern column per variant of ``assignment``.

    Parameters
    ----------
    binary : BoolArray, shape (n_patterns, n_variants)
        Pattern matrix.
    assignment : AssignmentScheme
        Assignment to pack.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If the pattern width differs from the assignment width.
    """
    if binary.shape[1] != len(assignment.groups):
        raise ValueError("patterns must be a binary matrix matching assignment width")


def _pattern_rows(binary: BoolArray) -> dict[bytes, int]:
    """Return the row index of every pattern, keyed by the bytes of its Boolean row.

    Parameters
    ----------
    binary : BoolArray, shape (n_patterns, n_variants)
        Pattern matrix.

    Returns
    -------
    dict[bytes, int]
        Row index of each pattern. The key of a row is ``row.tobytes()`` of the canonical
        Boolean row: one byte, 0 or 1, per variant.

    Raises
    ------
    ValueError
        If a pattern row repeats.
    """
    row_by_pattern: dict[bytes, int] = {}
    # A NumPy Boolean can store any nonzero byte as true. The comparison stores every true
    # value as byte 1, so equal patterns have equal keys, also for the lookup of a membership.
    for row, pattern in enumerate(np.ascontiguousarray(binary != 0)):
        key = pattern.tobytes()
        if key in row_by_pattern:
            raise ValueError("patterns must be unique")
        row_by_pattern[key] = row
    return row_by_pattern


def _pattern_value_arrays(
    pattern_values: tuple[object, ...], binary: BoolArray
) -> tuple[np.ndarray, ...]:
    """Return the value inputs as arrays after checking one value row per pattern row.

    Parameters
    ----------
    pattern_values : tuple[object, ...]
        Value matrices with one row per pattern row.
    binary : BoolArray, shape (n_patterns, n_variants)
        Pattern matrix.

    Returns
    -------
    tuple[numpy.ndarray, ...]
        One two-dimensional array per value input.

    Raises
    ------
    ValueError
        If a value input is not a matrix with one row per pattern.
    """
    arrays = tuple(np.asarray(value) for value in pattern_values)
    for array in arrays:
        if array.ndim != 2 or array.shape[0] != binary.shape[0]:
            raise ValueError("pattern values must have one matrix row per pattern")
    return arrays


def _pack_pattern_values(
    row_by_pattern: dict[bytes, int],
    arrays: tuple[np.ndarray, ...],
    assignment: AssignmentScheme,
) -> tuple[np.ndarray, ...]:
    """Pack the value rows of the assignment groups in group order.

    Parameters
    ----------
    row_by_pattern : dict[bytes, int]
        Pattern row of each Boolean pattern (see :func:`_pattern_rows`).
    arrays : tuple[numpy.ndarray, ...]
        Checked value arrays with one row per pattern row.
    assignment : AssignmentScheme
        Assignment whose width equals the pattern width.

    Returns
    -------
    tuple[numpy.ndarray, ...]
        One vector per value array: the rows of the groups concatenated in group order. Without
        value arrays, the result is empty and the memberships are not looked up.

    Raises
    ------
    ValueError
        If a group of the assignment matches no pattern row.
    """
    if not arrays:
        return ()
    selected_rows: list[int] = []
    for membership in assignment.memberships:
        pattern = np.zeros(len(assignment.groups), dtype=np.bool_)
        pattern[list(membership)] = True
        row = row_by_pattern.get(pattern.tobytes())
        if row is None:
            raise ValueError("assignment membership is absent from the supplied patterns")
        selected_rows.append(row)
    return tuple(
        np.concatenate([array[row] for row in selected_rows])
        if selected_rows
        else np.empty(0, dtype=array.dtype)
        for array in arrays
    )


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
) -> AssignmentVectorization:
    """Pack one component's pattern values for supplied or generated assignments.

    Parameters
    ----------
    patterns : ndarray of bool, shape (n_patterns, n_variants)
        Unique group-membership rows.
    *pattern_values : array_like
        Zero or more value matrices with n_patterns rows and arbitrary compatible dtype.
    assignments : Sequence[AssignmentScheme] or None, default=None
        Schemes to pack. None or an empty sequence generates every allowed scheme.

    Returns
    -------
    AssignmentVectorization
        Selected schemes and one tuple of packed value vectors per scheme.
        Each tuple is empty when no value matrices are supplied.

    Notes
    -----
    Generated schemes use a complete uncapped restricted search in "by-groups" order.
    The partition count can grow rapidly. To bound enumeration, first call
    restricted_assignment_schemes with evaluation_budget and pass its found schemes.
    """
    ...


@overload
def vectors_for_assignment_schemes(
    patterns: Sequence[object],
    *pattern_values: object,
    assignments: ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
) -> ComponentAssignmentVectorization:
    """Pack separate component values for supplied or generated assignment collections.

    Parameters
    ----------
    patterns : Sequence of Boolean matrices
        Unique group-membership rows for each component type.
    *pattern_values : Sequence of matrices
        Zero or more value inputs, each with one matrix per component and one row
        per corresponding pattern row.
    assignments : ComponentAssignmentSchemes, sequence, or None, default=None
        Component scheme collections, or one sequence or None per component.
        None or an empty component sequence generates that component's allowed schemes.

    Returns
    -------
    ComponentAssignmentVectorization
        One record per component, retaining its schemes and packed vectors in input order.

    Notes
    -----
    Missing schemes use complete uncapped restricted enumeration for that component.
    Supply schemes from an explicitly budgeted restricted_assignment_schemes call to
    control enumeration work. Each packed block matches one group's exact pattern row.
    """
    ...


def vectors_for_assignment_schemes(
    patterns: object,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme]
    | ComponentAssignmentSchemes
    | Sequence[Sequence[AssignmentScheme] | None]
    | None = None,
) -> AssignmentVectorization | ComponentAssignmentVectorization:
    """Pack pattern values for several assignments, supplied or generated from the patterns.

    Without assignments, the function runs the complete restricted search of
    :func:`restricted_assignment_schemes`. It takes every scheme whose groups match pattern rows
    exactly, in ``"by-groups"`` order. It then packs each value input for every scheme as
    :func:`vectors_for_assignment_scheme` does. To bound the search, run
    :func:`restricted_assignment_schemes` with an ``evaluation_budget`` and pass its schemes.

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

    Returns
    -------
    AssignmentVectorization | ComponentAssignmentVectorization
        Arrays indexed first by assignment, or one such record per component.

    Raises
    ------
    TypeError
        Component collections or assignment entries have incompatible types.
    ValueError
        Pattern width, unique rows, membership, or value-array alignment is invalid.
    """
    if not _is_component_pattern_sequence(patterns):
        if isinstance(assignments, ComponentAssignmentSchemes):
            raise TypeError("single-component patterns require a flat assignment sequence")
        return _vectors_for_assignment_schemes_single(
            patterns,
            pattern_values,
            _flat_assignment_schemes(assignments),
        )
    assert isinstance(patterns, Sequence)
    component_patterns = tuple(patterns)
    selected_by_component = _assignments_by_component(assignments, len(component_patterns))
    values_by_input = _pattern_values_by_component(pattern_values, len(component_patterns))
    return ComponentAssignmentVectorization(
        tuple(
            _vectors_for_assignment_schemes_single(
                component_pattern,
                tuple(values[index] for values in values_by_input),
                selected_by_component[index],
            )
            for index, component_pattern in enumerate(component_patterns)
        )
    )


def _vectors_for_assignment_schemes_single(
    patterns: object,
    pattern_values: tuple[object, ...],
    assignments: Sequence[AssignmentScheme] | None,
) -> AssignmentVectorization:
    """Pack one component's values for its supplied or generated schemes.

    Parameters
    ----------
    patterns : object
        Binary matrix with one row per pattern and one column per variant.
    pattern_values : tuple[object, ...]
        Value matrices with one row per pattern row.
    assignments : Sequence[AssignmentScheme] | None
        Schemes to pack. ``None`` or an empty sequence generates every restricted scheme in
        ``"by-groups"`` order.

    Returns
    -------
    AssignmentVectorization
        The schemes and, for each scheme, one packed vector per value input.

    Raises
    ------
    ValueError
        If a pattern, a value array, or a scheme is invalid.
    """
    normalized = _pattern_matrix(patterns)
    selected = (
        _restricted_assignment_schemes_single(normalized, "by-groups", None)[0]
        if assignments is None or len(assignments) == 0
        else tuple(assignments)
    )
    # The pattern lookup and the checked value arrays are the same for every scheme. They are
    # built at the first scheme, so that a call without schemes still checks nothing more.
    prepared: tuple[dict[bytes, int], tuple[np.ndarray, ...]] | None = None
    packed: list[tuple[np.ndarray, ...]] = []
    for assignment in selected:
        _check_pattern_width(normalized, assignment)
        if prepared is None:
            prepared = (
                _pattern_rows(normalized),
                _pattern_value_arrays(pattern_values, normalized),
            )
        packed.append(_pack_pattern_values(*prepared, assignment))
    return AssignmentVectorization(selected, tuple(packed))
