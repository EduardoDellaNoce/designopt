"""Enumerate product-family assignments and sharing patterns within configured limits.

Functions return complete collections or yield results one at a time.
Assignments are set partitions: each group identifies variants that share one component design.
Bell and Stirling numbers count these partitions. Restricted searches discard partial groups that
cannot match allowed patterns.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import combinations, product
from math import comb
from typing import Literal, overload

import numpy as np

from designopt.core.arrays import BoolArray, IntArray
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    BellNumberResult,
    ComponentAssignmentSchemes,
    _is_component_pattern_sequence,
    _pattern_matrix,
)

type OrderMode = Literal["by_groups", "rgs", "byComponentVariants", "byGroups"]

DEFAULT_MAXIMUM_SCHEMES = 100_000
"""Maximum assignment schemes built in memory by default."""

DEFAULT_MAXIMUM_PATTERNS = 100_000
"""Maximum commonality patterns built in memory by default."""

_ORDER_MODE_ALIASES: dict[str, Literal["by_groups", "rgs"]] = {
    "by_groups": "by_groups",
    "rgs": "rgs",
    "byComponentVariants": "by_groups",
    "byGroups": "by_groups",
}


def _normalize_order_mode(order: str) -> Literal["by_groups", "rgs"]:
    """Map the documented order spellings to the two Python sort modes.

    Look up the exact snake-case or CamelCase spelling in the alias table.
    Other capitalization or separators are not accepted.
    Group-count order and restricted-growth string (RGS) order preserve the same set of assignments.
    Restricted-growth labels start at 0 and introduce each new group with the next unused label.

    Parameters
    ----------
    order : str
        ``"by_groups"``/``"rgs"`` (Python spellings) or the CamelCase
        ``"byComponentVariants"``/``"byGroups"`` aliases.

    Returns
    -------
    Literal['by_groups', 'rgs']
        The normalized Python sort mode.

    Raises
    ------
    ValueError
        The order is not one of the documented spellings.
    """

    try:
        return _ORDER_MODE_ALIASES[order]
    except KeyError:
        raise ValueError(
            "order must be 'by_groups', 'rgs', 'byComponentVariants', or 'byGroups'"
        ) from None


def _validate_nonnegative_integer(value: int, name: str) -> None:
    """Require a nonnegative Python integer.

    Reject Boolean values although Python treats bool as an integer subclass. Counts must represent
    discrete quantities rather than logical flags.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _validate_work_limit(value: int | None, name: str) -> int | None:
    """Return a validated positive work limit or None.

    None disables the limit. Reject zero, negative values, Boolean values, and nonintegers so each
    finite limit permits a positive amount of work.
    """

    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{name} must be a positive integer or None")
    return value


def _enforce_work_limit(count: int, maximum: int | None, operation: str) -> None:
    """Raise an error if the measured work count exceeds a finite limit.

    If the limit is None, permit the count. Enumeration and search callers supply counts at their
    own allocation or operation boundaries.
    """

    if maximum is not None and count > maximum:
        raise OverflowError(f"{operation} would create {count} items; limit is {maximum}")


def compute_bell_number(n_elements: int) -> BellNumberResult:
    """Return a Bell number, its final Stirling row, and the preceding rows.

    Return the partition count, final Stirling row, and table for the requested set size. Stirling
    numbers count partitions into a fixed number of nonempty groups. Summing the final row gives the
    Bell number.

    For zero elements, the conventional ``S(0, 0) = B(0) = 1`` is returned
    as a one-entry row and table.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.

    Returns
    -------
    BellNumberResult
        Partition count for n_elements, with its Stirling row and table.

    Raises
    ------
    ValueError
        n_elements is Boolean, noninteger, or negative.
    """

    _validate_nonnegative_integer(n_elements, "n_elements")
    if n_elements == 0:
        return BellNumberResult(1, (1,), ((1,),))
    table = [[0] * n_elements for _ in range(n_elements)]
    table[0][0] = 1
    for size in range(2, n_elements + 1):
        for groups in range(1, size + 1):
            if groups in (1, size):
                table[size - 1][groups - 1] = 1
            else:
                table[size - 1][groups - 1] = (
                    groups * table[size - 2][groups - 1] + table[size - 2][groups - 2]
                )
    row = tuple(table[-1])
    return BellNumberResult(
        sum(row),
        row,
        tuple(tuple(entry for entry in table_row) for table_row in table),
    )


def stirling_numbers(n_elements: int) -> tuple[int, ...]:
    """Return ``S(n, k)`` for every possible number of nonempty groups.

    Return the final row from compute_bell_number. Its entries count partitions into one through
    n_elements nonempty groups. The zero-element case uses the single entry S(0, 0) = 1.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.

    Returns
    -------
    tuple[int, ...]
        Final Stirling row for the requested set size.

    Raises
    ------
    ValueError
        n_elements is Boolean, noninteger, or negative.
    """

    return compute_bell_number(n_elements).stirling_row


def bell_number(n_elements: int) -> int:
    """Return the number of set partitions of ``n_elements``.

    Return the sum of the final Stirling row from compute_bell_number. This counts every set
    partition regardless of its number of groups.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.

    Returns
    -------
    int
        Bell number stored in this combinatorial table.

    Raises
    ------
    ValueError
        n_elements is Boolean, noninteger, or negative.
    """

    return compute_bell_number(n_elements).number


def _bell_number_with_limit(n_elements: int, maximum: int | None) -> int:
    """Return a Bell number while stopping once a finite limit is exceeded.

    Build successive Stirling rows and sum each row. If an intermediate Bell count exceeds the
    limit, stop before counting or allocating the full assignment collection.




    """

    if maximum is None:
        return bell_number(n_elements)
    row = [1]
    for size in range(1, n_elements + 1):
        next_row = [0] * (size + 1)
        for groups in range(1, size + 1):
            same_groups = groups * row[groups] if groups < len(row) else 0
            next_row[groups] = same_groups + row[groups - 1]
        row = next_row
        count = sum(row)
        if count > maximum:
            if size == n_elements:
                _enforce_work_limit(count, maximum, "assignment enumeration")
            raise OverflowError(
                "assignment enumeration exceeds "
                f"the {maximum}-item limit by {size} of {n_elements} variants"
            )
    return sum(row)


def all_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> tuple[AssignmentScheme, ...]:
    """Enumerate set partitions exactly once as restricted-growth strings.

    Check the Bell-number count before building the result tuple. The default limit prevents storing
    too many assignments in memory. Pass None to disable that limit explicitly.

    The default count limit protects against building an excessively large assignment collection.
    Pass ``None`` to disable the limit explicitly.
    A restricted-growth string lists group labels in variant order, starting at 0.
    Each next label uses an existing group or the next unused label. This avoids duplicate group
    renamings.

    Parameters
    ----------
    n_variants : int
        Number of product variants represented by each pattern or assignment.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of results built in memory. If ``None``, disable this limit.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Every canonical scheme of width ``n_variants`` in the requested order.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """
    _validate_nonnegative_integer(n_variants, "n_variants")
    order = _normalize_order_mode(order)
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    count = _bell_number_with_limit(n_variants, maximum_schemes)
    _enforce_work_limit(count, maximum_schemes, "assignment enumeration")
    return tuple(
        iter_assignment_schemes(
            n_variants,
            order=order,
            maximum_schemes=maximum_schemes,
        )
    )


def iter_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
) -> Iterator[AssignmentScheme]:
    """Yield set partitions without storing the complete result.

    Generate labels with an iterative depth-first search and yield one canonical assignment at a
    time. Streaming avoids storing the complete partition collection, but the finite stream limit
    still bounds emitted results.

    The iterator does not calculate a Bell number before yielding.
    Consume only the prefix needed for the current search.
    If a request would exceed maximum_schemes, raise OverflowError before yielding that item.
    Restricted-growth labels start at 0 and introduce each new group with the next unused label.
    Depth-first search completes one partial assignment before trying its next alternative.

    Parameters
    ----------
    n_variants : int
        Number of product variants represented by each assignment.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` yields increasing group count and then label order;
        ``"rgs"`` yields restricted-growth generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of schemes yielded; ``None`` explicitly disables the
        stream budget.

    Yields
    ------
    AssignmentScheme
        Canonical assignments in the requested repeatable order.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """

    _validate_nonnegative_integer(n_variants, "n_variants")
    normalized_order = _normalize_order_mode(order)
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    yielded = 0

    def _emit(prefix: tuple[int, ...]) -> Iterator[AssignmentScheme]:
        """Yield one budget-checked assignment.

        Parameters
        ----------
        prefix : tuple of int
            Complete canonical restricted-growth string to construct.

        Yields
        ------
        AssignmentScheme
            Validated assignment corresponding to ``prefix``.
        """

        nonlocal yielded
        if maximum_schemes is not None and yielded >= maximum_schemes:
            raise OverflowError(
                f"assignment enumeration exceeds the {maximum_schemes}-scheme limit"
            )
        yielded += 1
        yield AssignmentScheme(prefix)

    def _iter_rgs_prefixes() -> Iterator[tuple[int, ...]]:
        """Yield restricted-growth strings with iterative state proportional to the variant count.

        Yields
        ------
        tuple of int
            One canonical restricted-growth string in depth-first order.
        """

        labels = [0] * n_variants
        stack = [(1, 0, 0)]
        while stack:
            position, maximum, candidate = stack.pop()
            if position == n_variants:
                yield tuple(labels)
                continue
            if candidate > maximum + 1:
                continue
            stack.append((position, maximum, candidate + 1))
            labels[position] = candidate
            stack.append((position + 1, max(maximum, candidate), 0))

    def _iter_group_count_prefixes(target_groups: int) -> Iterator[tuple[int, ...]]:
        """Yield strings with one group count using iterative depth-first search.

        Parameters
        ----------
        target_groups : int
            Exact number of distinct labels required in each yielded string.

        Yields
        ------
        tuple of int
            One canonical restricted-growth string with ``target_groups`` labels.
        """

        labels = [0] * n_variants
        stack = [(1, 0, 0)]
        while stack:
            position, maximum, candidate = stack.pop()
            current_groups = maximum + 1
            remaining = n_variants - position
            if current_groups > target_groups or current_groups + remaining < target_groups:
                continue
            if position == n_variants:
                yield tuple(labels)
                continue
            if candidate > maximum + 1:
                continue
            stack.append((position, maximum, candidate + 1))
            labels[position] = candidate
            stack.append((position + 1, max(maximum, candidate), 0))

    if n_variants == 0:
        yield from _emit(())
    elif normalized_order == "rgs":
        for prefix in _iter_rgs_prefixes():
            yield from _emit(prefix)
    else:
        for target_groups in range(1, n_variants + 1):
            for prefix in _iter_group_count_prefixes(target_groups):
                yield from _emit(prefix)


def all_binary_vectors(
    n_elements: int,
    n_ones: int,
    *,
    maximum_vectors: int | None = DEFAULT_MAXIMUM_PATTERNS,
    maximum_elements: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> BoolArray:
    """Enumerate binary rows with exactly ``n_ones`` active entries.

    Choose every combination of n_ones coordinate indices and mark those entries true. Check both
    row count and total Boolean-entry limits before allocating the output.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.
    n_ones : int
        Required number of true entries in each binary vector.
    maximum_vectors : int | None, default=100000
        Maximum number of results built in memory. If ``None``, disable this limit.
    maximum_elements : int | None, default=100000
        Maximum Boolean entries in the complete output collection; ``None`` explicitly
        disables the allocation-size guard.

    Returns
    -------
    BoolArray
        Binary matrix containing every vector of the requested length.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """
    _validate_nonnegative_integer(n_elements, "n_elements")
    _validate_nonnegative_integer(n_ones, "n_ones")
    maximum_vectors = _validate_work_limit(maximum_vectors, "maximum_vectors")
    maximum_elements = _validate_work_limit(maximum_elements, "maximum_elements")
    if n_ones > n_elements:
        return np.empty((0, n_elements), dtype=np.bool_)
    count = comb(n_elements, n_ones)
    _enforce_work_limit(count, maximum_vectors, "binary-vector enumeration")
    _enforce_work_limit(count * n_elements, maximum_elements, "binary-vector allocation")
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
    maximum_elements: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> Iterator[BoolArray]:
    """Yield fixed-cardinality binary vectors with bounded streaming work.

    Generate combinations of active coordinate indices and allocate one independent Boolean row per
    result. The stream-count limit and per-row size limit bound different resources.

    Parameters
    ----------
    n_elements : int
        Number of entries in each yielded vector.
    n_ones : int
        Required number of true entries in each vector.
    maximum_vectors : int | None, default=100000
        Maximum number of vectors yielded; ``None`` disables the stream-count
        budget.
    maximum_elements : int | None, default=100000
        Maximum entries in one yielded vector; ``None`` disables the row-size
        budget.

    Yields
    ------
    BoolArray
        One independently owned binary vector in complete enumeration order.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """

    _validate_nonnegative_integer(n_elements, "n_elements")
    _validate_nonnegative_integer(n_ones, "n_ones")
    maximum_vectors = _validate_work_limit(maximum_vectors, "maximum_vectors")
    maximum_elements = _validate_work_limit(maximum_elements, "maximum_elements")
    _enforce_work_limit(n_elements, maximum_elements, "binary-vector row allocation")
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
    """Return a binary-pattern count while stopping at a finite work limit.

    Count the eligible nonempty variant subsets before enumeration. If the finite pattern limit is
    exceeded, raise before allocating the complete pattern matrix.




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
    """Enumerate nonempty binary sharing patterns.

    Return all nonempty subsets of product variants as Boolean rows. Every selected subset
    represents variants that may share one component. Optional singleton removal excludes sharing
    patterns with only one member.

    Parameters
    ----------
    n_variants : int
        Number of product variants represented by each pattern or assignment.
    exclude_singletons : bool
        If true, omit patterns that select exactly one product variant; the
        all-false pattern is always omitted.
    sort_by_shared_count : bool
        If true, stably order rows by decreasing number of selected variants;
        otherwise retain binary-product enumeration order.
    maximum_patterns : int | None, default=100000
        Maximum number of results built in memory. If ``None``, disable this limit.

    Returns
    -------
    BoolArray
        Boolean pattern matrix with one variant per column, excluding the
        all-false row and optionally singleton rows.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """
    _validate_nonnegative_integer(n_variants, "n_variants")
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    count = _commonality_pattern_count_with_limit(
        n_variants,
        exclude_singletons=exclude_singletons,
        maximum_patterns=maximum_patterns,
    )
    _enforce_work_limit(count, maximum_patterns, "commonality-pattern enumeration")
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
    maximum_elements: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> Iterator[BoolArray]:
    """Yield nonempty sharing patterns without building all subsets in memory.

    Yield one subset-membership row at a time. Coordinate combinations provide the requested
    cardinality order without allocating all subset rows.

    Parameters
    ----------
    n_variants : int
        Number of entries in each yielded pattern.
    exclude_singletons : bool
        Whether to omit patterns selecting exactly one variant.
    sort_by_shared_count : bool
        If true, match decreasing selected-member count used by complete enumeration. Otherwise
        match
        Boolean-product enumeration order.
    maximum_patterns : int | None, default=100000
        Maximum number of patterns yielded; ``None`` disables the stream-count
        budget.
    maximum_elements : int | None, default=100000
        Maximum entries in one yielded pattern; ``None`` disables the row-size
        budget.

    Yields
    ------
    BoolArray
        One independently owned commonality pattern in complete enumeration order.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """

    _validate_nonnegative_integer(n_variants, "n_variants")
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    maximum_elements = _validate_work_limit(maximum_elements, "maximum_elements")
    _enforce_work_limit(n_variants, maximum_elements, "commonality-pattern row allocation")
    minimum = 1 if exclude_singletons else 0
    yielded = 0

    def _emit(active: tuple[int, ...]) -> Iterator[BoolArray]:
        """Yield one budget-checked Boolean pattern.

        Parameters
        ----------
        active : tuple of int
            Zero-based indices set true in the emitted pattern.

        Yields
        ------
        BoolArray
            Independently owned Boolean vector for ``active``.
        """

        nonlocal yielded
        if maximum_patterns is not None and yielded >= maximum_patterns:
            raise OverflowError(
                f"commonality-pattern enumeration exceeds the {maximum_patterns}-pattern limit"
            )
        yielded += 1
        vector = np.zeros(n_variants, dtype=np.bool_)
        vector[list(active)] = True
        yield vector

    def _iter_cardinality_active(cardinality: int) -> Iterator[tuple[int, ...]]:
        """Yield active indices in binary order with state proportional to the variant count.

        Parameters
        ----------
        cardinality : int
            Exact number of active indices required.

        Yields
        ------
        tuple of int
            Active indices in Boolean-product order.
        """

        inactive_count = n_variants - cardinality
        for inactive in combinations(range(n_variants), inactive_count):
            inactive_set = set(inactive)
            yield tuple(index for index in range(n_variants) if index not in inactive_set)

    if sort_by_shared_count:
        for cardinality in range(n_variants, minimum, -1):
            for active in _iter_cardinality_active(cardinality):
                yield from _emit(active)
        return
    for values in product((False, True), repeat=n_variants):
        if sum(values) <= minimum:
            continue
        active = tuple(index for index, value in enumerate(values) if value)
        yield from _emit(active)


@overload
def restricted_assignment_schemes(
    allowed_patterns: BoolArray,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_states: int | None = None,
) -> tuple[AssignmentScheme, ...]:
    """Return restricted assignments for one component type.

    Keep a partial group only while it can still match an allowed sharing-pattern row. Exact
    membership matching at completed assignments prevents unsupported component sharing.

    Parameters
    ----------
    allowed_patterns : BoolArray
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of results built in memory. If ``None``, disable this limit.
    maximum_states : int | None, default=None
        Maximum partial search frames processed per component. This work limit
        is independent of the retained-result limit. None leaves work uncapped.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Canonical schemes whose every membership occurs in ``allowed_patterns``.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """

    ...


@overload
def restricted_assignment_schemes(
    allowed_patterns: Sequence[object],
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_states: int | None = None,
) -> ComponentAssignmentSchemes:
    """Return restricted assignments for multiple component types.

    Keep a partial group only while it can still match an allowed sharing-pattern row. Exact
    membership matching at completed assignments prevents unsupported component sharing.

    Parameters
    ----------
    allowed_patterns : Sequence[object]
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.
    maximum_schemes : int | None, default=100000
        Maximum total number of results built in memory; ``None`` disables the guard.
    maximum_states : int | None, default=None
        Maximum partial search frames processed per component. None leaves
        this work uncapped, independently of maximum_schemes.

    Returns
    -------
    ComponentAssignmentSchemes
        Allowed schemes grouped in the same order as the component matrices.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """

    ...


def restricted_assignment_schemes(
    allowed_patterns: object,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    maximum_states: int | None = None,
) -> tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes:
    """Generate schemes whose every membership is explicitly allowed.

    Keep a partial group only while it can still match an allowed sharing-pattern row. Exact
    membership matching at completed assignments prevents unsupported component sharing.

    A single matrix preserves the original tuple return.  A sequence of
    matrices is treated as independent component types and returns an
    explicit :class:`ComponentAssignmentSchemes` aggregate.

    Schemes are built directly by a pruned backtracking (depth-first) search
    over restricted-growth strings: Discard a partial scheme as soon as a group cannot grow into an
    allowed pattern.
    This skips the complete Bell(``n``) partition collection for infeasible branches.  Allowed
    patterns
    are normalized first by dropping empty and duplicate rows.

    Parameters
    ----------
    allowed_patterns : object
        Boolean sharing patterns with one variant per column. A sequence contains one matrix per
        component.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.
    maximum_schemes : int | None, default=100000
        Maximum number of results built in memory across returned components; ``None``
        explicitly disables the guard.
    maximum_states : int | None, default=None
        Maximum partial search frames processed for each component. A frame
        expands or resumes a partial assignment. This limits search work,
        separately from completed results retained in memory. None disables it.

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Schemes for one component matrix, or a component-indexed aggregate
        when a sequence of matrices is supplied.

    Raises
    ------
    ValueError
        Counts, order, or work limits violate their documented input rules.
    OverflowError
        The requested collection or emitted stream exceeds a configured cap.
    """

    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    maximum_states = _validate_work_limit(maximum_states, "maximum_states")
    if _is_component_pattern_sequence(allowed_patterns):
        assert isinstance(allowed_patterns, Sequence)
        results: list[tuple[AssignmentScheme, ...]] = []
        remaining = maximum_schemes
        for pattern in allowed_patterns:
            component = _restricted_assignment_schemes_single(
                pattern,
                order=order,
                maximum_schemes=remaining,
                maximum_states=maximum_states,
            )
            results.append(component)
            if remaining is not None:
                remaining -= len(component)
        return ComponentAssignmentSchemes(tuple(results))
    return _restricted_assignment_schemes_single(
        allowed_patterns,
        order=order,
        maximum_schemes=maximum_schemes,
        maximum_states=maximum_states,
    )


def _normalize_allowed_patterns(patterns: BoolArray) -> BoolArray:
    """Drop empty and duplicate allowed rows, keeping first-occurrence order.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing rows with one variant per column.

    Returns
    -------
    BoolArray
        Rows selecting at least one variant, without repetitions.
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
    """Enumerate restricted-growth strings by pruned depth-first search.

    Track the allowed pattern rows that contain each partial group's members.
    When a variant joins one group, remove rows requiring it from every other
    group's candidates. A new group cannot require previously assigned variants.
    If no candidate row remains for a group, discard that search branch.
    At a completed assignment, require every group to match an allowed row exactly.
    The implementation stores candidate rows as a bit set, which encodes their indices in integer
    bits.
    Restricted-growth labels start at 0 and introduce each new group with the next unused label.
    Depth-first search completes one partial assignment before returning to an alternative.

    Parameters
    ----------
    n_variants : int
        Number of product variants represented by each pattern or assignment.
    allowed : BoolArray
        Normalized Boolean sharing rows with one variant per column.
    maximum_schemes : int | None
        Maximum number of completed schemes retained by the search.
    maximum_states : int | None, default=None
        Maximum partial search frames processed. This counts expansion and
        continuation frames independently of completed results.

    Returns
    -------
    list[tuple[int, ...]]
        Zero-based restricted-growth strings in generation (``"rgs"``) order.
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


def _restricted_assignment_schemes_single(
    allowed_patterns: object,
    *,
    order: OrderMode,
    maximum_schemes: int | None,
    maximum_states: int | None = None,
) -> tuple[AssignmentScheme, ...]:
    """Generate restricted schemes for one component type.

    Normalize allowed rows, generate assignments by pruning incompatible partial groups, and apply
    the requested order. Every completed group must exactly match an allowed row.




    """

    order = _normalize_order_mode(order)
    patterns = _pattern_matrix(allowed_patterns, "allowed_patterns")
    if patterns.size == 0:
        return ()
    allowed = _normalize_allowed_patterns(patterns)
    groups = _generate_allowed_assignment_schemes(
        patterns.shape[1],
        allowed,
        maximum_schemes,
        maximum_states,
    )
    if order == "by_groups":
        groups.sort(key=lambda labels: (max(labels, default=-1) + 1, labels))
    return tuple(AssignmentScheme(labels) for labels in groups)


def canonicalize_assignment(groups: IntArray) -> AssignmentScheme:
    """Relabel arbitrary group identifiers in first-occurrence order.

    Assign the next group label when an input label first appears. Repeated input labels keep the
    same canonical label. This removes label-name differences without changing group membership.

    Parameters
    ----------
    groups : IntArray
        Nonnegative integer group labels in variant order. Input labels need not be canonical.

    Returns
    -------
    AssignmentScheme
        Restricted-growth labels assigned by first occurrence of each input label.

    Raises
    ------
    ValueError
        groups is not a vector of nonnegative integer labels.
    """
    raw = np.asarray(groups)
    if raw.ndim != 1 or (raw.size and not np.issubdtype(raw.dtype, np.integer)) or np.any(raw < 0):
        raise ValueError("groups must be a vector of nonnegative integer labels")
    values = np.asarray(raw, dtype=np.int64)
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
    repeatable and follows descending binary-row order.

    Parameters
    ----------
    binary_vectors : object
        Binary pattern rows aligned by variant.

    Returns
    -------
    BoolArray
        All unique rows with one additional true entry, ordered by descending
        binary value. Full-cardinality or empty input returns an empty matrix
        with shape ``(0, n_variants)``.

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


def canonicalize_assignment_with_arrays(
    groups: object,
    *grouped_arrays: object,
) -> tuple[AssignmentScheme, tuple[np.ndarray, ...]]:
    """Canonicalize group labels and reorder matching block-column arrays.

    Relabel groups by first appearance and apply the same permutation to the arrays' final-axis
    blocks. Keeping the label and block permutations aligned preserves each group's design data.

    Each additional array is interpreted as equal-width blocks indexed by the
    original group labels.  The returned blocks follow first-appearance order.
    Arbitrary leading dimensions are preserved.

    Parameters
    ----------
    groups : object
        Nonnegative integer group labels in variant order. Input labels need not be canonical.
    *grouped_arrays : object
        Ordered grouped arrays retained for downstream processing.

    Returns
    -------
    tuple[AssignmentScheme, tuple[np.ndarray, ...]]
        Canonical scheme followed by arrays whose group-width column blocks
        have been reordered into the same first-occurrence order.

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
