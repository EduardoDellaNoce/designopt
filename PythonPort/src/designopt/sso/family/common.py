"""Combinatorial commonality and assignment-scheme utilities.

An assignment scheme is a zero-based restricted-growth string: the first
variant belongs to group zero and each subsequent label is at most one greater
than all preceding labels.  This canonical encoding enumerates set partitions
without permuted duplicates.  Commonality patterns are Boolean variant-by-
component arrays, while vectorization helpers pack one value row per shared
group.  Public indices and group labels are zero based throughout the package;
overloads distinguish one component type from componentwise aggregates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product
from typing import Literal, overload

import numpy as np

from designopt.core.arrays import BoolArray as BoolArray
from designopt.core.arrays import IntArray as IntArray

type OrderMode = Literal["by_groups", "rgs", "byComponentVariants", "byGroups"]

_ORDER_MODE_ALIASES: dict[str, Literal["by_groups", "rgs"]] = {
    "by_groups": "by_groups",
    "rgs": "rgs",
    # The CamelCase spellings "byComponentVariants" and "byGroups" both fold onto
    # the "by_groups" sort.
    "byComponentVariants": "by_groups",
    "byGroups": "by_groups",
}


def _normalize_order_mode(order: str) -> Literal["by_groups", "rgs"]:
    """Fold CamelCase and Python ``OrderMode`` spellings onto the two sort modes.

    Parameters
    ----------
    order : str
        ``"by_groups"``/``"rgs"`` (Python spellings) or the CamelCase
        ``"byComponentVariants"``/``"byGroups"`` aliases.

    Returns
    -------
    Literal['by_groups', 'rgs']
        The normalized Python sort mode.
    """

    try:
        return _ORDER_MODE_ALIASES[order]
    except KeyError:
        raise ValueError(
            "order must be 'by_groups', 'rgs', 'byComponentVariants', or 'byGroups'"
        ) from None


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


@dataclass(frozen=True, slots=True)
class AssignmentVectorization:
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


@dataclass(frozen=True, slots=True)
class ComponentAssignmentVectorization:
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


def _validate_nonnegative_integer(value: int, name: str) -> None:
    """Validate nonnegative integer and raise on contract violations."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def compute_bell_number(n_elements: int) -> BellNumberResult:
    """Compute a Bell number and the complete Stirling triangle up to it.

    For zero elements, the conventional ``S(0, 0) = B(0) = 1`` is returned
    as a one-entry row and table.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.

    Returns
    -------
    BellNumberResult
        Bell number counting partitions of a set of size ``number``.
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

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.

    Returns
    -------
    tuple[int, ...]
        Stirling-number table through the requested order.
    """

    return compute_bell_number(n_elements).stirling_row


def bell_number(n_elements: int) -> int:
    """Return the number of set partitions of ``n_elements``.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.

    Returns
    -------
    int
        Bell number stored in this combinatorial table.
    """

    return compute_bell_number(n_elements).number


def all_assignment_schemes(
    n_variants: int,
    *,
    order: OrderMode = "by_groups",
    maximum_schemes: int | None = None,
) -> tuple[AssignmentScheme, ...]:
    """Enumerate set partitions exactly once as restricted-growth strings.

    Set ``maximum_schemes`` to impose an application-specific memory guard.
    The default is unlimited.

    Parameters
    ----------
    n_variants : int
        Number of product variants represented by each pattern or assignment.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.
    maximum_schemes : int | None
        Count or limit controlling maximum schemes.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Every canonical scheme of width ``n_variants`` in the requested order.
    """
    _validate_nonnegative_integer(n_variants, "n_variants")
    order = _normalize_order_mode(order)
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
        """Recursively enumerate canonical assignment prefixes.

        Parameters
        ----------
        prefix : tuple[int, ...]
            Partially constructed canonical assignment prefix.
        maximum : int
            Largest group label currently permitted by restricted-growth enumeration.
        """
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
    """Enumerate binary rows with exactly ``n_ones`` active entries.

    Parameters
    ----------
    n_elements : int
        Number of labeled elements to partition or enumerate.
    n_ones : int
        Required number of true entries in each binary vector.

    Returns
    -------
    BoolArray
        Binary matrix containing every vector of the requested length.
    """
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
    """Enumerate nonempty binary sharing patterns.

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

    Returns
    -------
    BoolArray
        Boolean pattern matrix with one variant per column, excluding the
        all-false row and optionally singleton rows.
    """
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
    if patterns.ndim != 2 or np.any((patterns != 0) & (patterns != 1)):
        raise ValueError(f"{name} must be a two-dimensional binary matrix")
    return np.asarray(patterns, dtype=np.bool_)


@overload
def restricted_assignment_schemes(
    allowed_patterns: BoolArray,
    *,
    order: OrderMode = "by_groups",
) -> tuple[AssignmentScheme, ...]:
    """Return restricted assignments for one component type.

    Parameters
    ----------
    allowed_patterns : BoolArray
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.

    Returns
    -------
    tuple[AssignmentScheme, ...]
        Canonical schemes whose every membership occurs in ``allowed_patterns``.
    """

    ...


@overload
def restricted_assignment_schemes(
    allowed_patterns: Sequence[object],
    *,
    order: OrderMode = "by_groups",
) -> ComponentAssignmentSchemes:
    """Return restricted assignments for multiple component types.

    Parameters
    ----------
    allowed_patterns : Sequence[object]
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.

    Returns
    -------
    ComponentAssignmentSchemes
        Allowed schemes grouped in the same order as the component matrices.
    """

    ...


def restricted_assignment_schemes(
    allowed_patterns: object,
    *,
    order: OrderMode = "by_groups",
) -> tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes:
    """Generate schemes whose every membership is explicitly allowed.

    A single matrix preserves the original tuple return.  A sequence of
    matrices is treated as independent component types and returns an
    explicit :class:`ComponentAssignmentSchemes` aggregate.

    Schemes are built directly by a pruned backtracking (depth-first) search
    over restricted-growth strings: a partial scheme is abandoned as soon as
    one of its groups can no longer grow into any allowed pattern, so the
    complete set of Bell(``n``) schemes is never enumerated.  Allowed patterns
    are normalized first by dropping empty and duplicate rows.

    Parameters
    ----------
    allowed_patterns : object
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    order : Literal['by_groups', 'rgs']
        ``"by_groups"`` sorts by group count then labels; ``"rgs"`` keeps
        restricted-growth generation order.

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Schemes for one component matrix, or a component-indexed aggregate
        when a sequence of matrices is supplied.
    """

    if _is_component_pattern_sequence(allowed_patterns):
        assert isinstance(allowed_patterns, Sequence)
        return ComponentAssignmentSchemes(
            tuple(
                _restricted_assignment_schemes_single(pattern, order=order)
                for pattern in allowed_patterns
            )
        )
    return _restricted_assignment_schemes_single(allowed_patterns, order=order)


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
) -> list[tuple[int, ...]]:
    """Enumerate restricted-growth strings by pruned depth-first search.

    Each partially built group keeps the bit set of allowed rows that still
    contain every one of its variants.  A branch dies as soon as a group has
    no compatible row left, or no compatible row large enough to cover the
    group once the current variant joins it, so complete schemes are never
    materialized for infeasible branches.  A finished scheme is accepted only
    when every group matches one allowed row exactly, which the leaf test
    checks by requiring a compatible row of exactly the group cardinality.

    Parameters
    ----------
    n_variants : int
        Number of product variants represented by each pattern or assignment.
    allowed : BoolArray
        Normalized Boolean sharing rows with one variant per column.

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
    size_eq = [0] * (n_variants + 2)
    for row, size in enumerate(np.sum(allowed, axis=1).tolist()):
        size_eq[size] |= 1 << row
    size_at_least = [0] * (n_variants + 2)
    for size in range(n_variants, 0, -1):
        size_at_least[size] = size_at_least[size + 1] | size_eq[size]

    schemes: list[tuple[int, ...]] = []
    current = [0] * n_variants
    compatible: list[int] = [column_masks[0]]
    group_size: list[int] = [1]

    def search(position: int) -> None:
        """Extend the partial restricted-growth string at *position*.

        Parameters
        ----------
        position : int
            Index of the product variant to assign next.
        """

        n_groups = len(compatible)
        if position == n_variants:
            for group in range(n_groups):
                if not size_eq[group_size[group]] & compatible[group]:
                    return
            schemes.append(tuple(current))
            return
        column = column_masks[position]
        for group in range(n_groups):
            new_compatible = compatible[group] & column
            new_size = group_size[group] + 1
            if not new_compatible or not size_at_least[new_size] & new_compatible:
                continue
            current[position] = group
            previous = compatible[group]
            compatible[group] = new_compatible
            group_size[group] = new_size
            search(position + 1)
            compatible[group] = previous
            group_size[group] = new_size - 1
        current[position] = n_groups
        compatible.append(column)
        group_size.append(1)
        search(position + 1)
        compatible.pop()
        group_size.pop()

    search(1)
    return schemes


def _restricted_assignment_schemes_single(
    allowed_patterns: object,
    *,
    order: OrderMode,
) -> tuple[AssignmentScheme, ...]:
    """Generate restricted schemes for one component type."""

    order = _normalize_order_mode(order)
    patterns = _pattern_matrix(allowed_patterns, "allowed_patterns")
    if patterns.size == 0:
        return ()
    allowed = _normalize_allowed_patterns(patterns)
    groups = _generate_allowed_assignment_schemes(patterns.shape[1], allowed)
    if order == "by_groups":
        groups.sort(key=lambda labels: (max(labels, default=-1) + 1, labels))
    return tuple(AssignmentScheme(labels) for labels in groups)


def canonicalize_assignment(groups: IntArray) -> AssignmentScheme:
    """Relabel arbitrary group identifiers in first-occurrence order.

    Parameters
    ----------
    groups : IntArray
        Zero-based restricted-growth group labels in variant order.

    Returns
    -------
    AssignmentScheme
        Restricted-growth labels assigned by first occurrence of each input label.
    """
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

    Parameters
    ----------
    groups : object
        Zero-based restricted-growth group labels in variant order.
    *grouped_arrays : object
        Ordered grouped arrays retained for downstream processing.

    Returns
    -------
    tuple[AssignmentScheme, tuple[np.ndarray, ...]]
        Canonical scheme followed by arrays whose group-width column blocks
        have been reordered into the same first-occurrence order.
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


@overload
def assignment_schemes_from_commonality(
    patterns: BoolArray,
    *,
    is_valid: object | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    unspecified_are_invalid: bool = True,
    cadence_removal: int = 10,
    order: OrderMode = "by_groups",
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

    Returns
    -------
    tuple[AssignmentScheme, ...] | ComponentAssignmentSchemes
        Filtered flat schemes for one component or a component-indexed aggregate.
    """

    if _is_component_pattern_sequence(patterns):
        assert isinstance(patterns, Sequence)
        component_patterns = tuple(patterns)
        validity = _validity_by_component(is_valid, len(component_patterns))
        candidates = _assignments_by_component(
            assignment_schemes,
            len(component_patterns),
        )
        return ComponentAssignmentSchemes(
            tuple(
                _assignment_schemes_from_commonality_single(
                    component_pattern,
                    is_valid=validity[index],
                    assignment_schemes=candidates[index],
                    unspecified_are_invalid=unspecified_are_invalid,
                    cadence_removal=cadence_removal,
                    order=order,
                )
                for index, component_pattern in enumerate(component_patterns)
            )
        )
    if isinstance(assignment_schemes, ComponentAssignmentSchemes):
        raise TypeError("single-component patterns require a flat assignment sequence")
    return _assignment_schemes_from_commonality_single(
        patterns,
        is_valid=is_valid,
        assignment_schemes=_flat_assignment_schemes(assignment_schemes),
        unspecified_are_invalid=unspecified_are_invalid,
        cadence_removal=cadence_removal,
        order=order,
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


def _assignment_schemes_from_commonality_single(
    patterns: object,
    *,
    is_valid: object | None,
    assignment_schemes: Sequence[AssignmentScheme] | None,
    unspecified_are_invalid: bool,
    cadence_removal: int,
    order: OrderMode,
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


@overload
def vectors_for_assignment_scheme(
    patterns: BoolArray,
    assignment: AssignmentScheme,
    *pattern_values: object,
) -> tuple[np.ndarray, ...]:
    """Pack one component type for one assignment scheme.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignment : AssignmentScheme
        Canonical scheme whose memberships select pattern rows.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    tuple[np.ndarray, ...]
        One packed vector per ``pattern_values`` input, with group blocks in
        assignment-label order.
    """

    ...


@overload
def vectors_for_assignment_scheme(
    patterns: Sequence[object],
    assignment: Sequence[AssignmentScheme],
    *pattern_values: object,
) -> ComponentAssignmentVectorization:
    """Pack multiple component types for one assignment each.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignment : Sequence[AssignmentScheme]
        One canonical scheme for each component pattern matrix.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    ComponentAssignmentVectorization
        Packed values grouped first by component and then by input array.
    """

    ...


def vectors_for_assignment_scheme(
    patterns: object,
    assignment: AssignmentScheme | Sequence[AssignmentScheme],
    *pattern_values: object,
) -> tuple[np.ndarray, ...] | ComponentAssignmentVectorization:
    """Pack values for one assignment per represented component type.

    Single-component inputs preserve the tuple-of-arrays return.  For a
    sequence of component pattern matrices, every pattern-value input must be
    a sequence with one matrix per component and the result is explicitly
    grouped by component.

    Parameters
    ----------
    patterns : object
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignment : AssignmentScheme | Sequence[AssignmentScheme]
        One scheme for a single pattern matrix, or one scheme per component.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    tuple[np.ndarray, ...] | ComponentAssignmentVectorization
        Packed input arrays for one component, or a component-indexed
        vectorization aggregate for multiple components.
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
    """Pack pattern values for one component and one assignment."""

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


def _pattern_values_by_component(
    pattern_values: tuple[object, ...],
    number_components: int,
) -> tuple[tuple[object, ...], ...]:
    """Validate the outer component dimension of every pattern-value input."""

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
) -> AssignmentVectorization:
    """Pack one component type for several assignments.

    Parameters
    ----------
    patterns : BoolArray
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignments : Sequence[AssignmentScheme] | None
        Schemes to pack; ``None`` generates every scheme supported by ``patterns``.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    AssignmentVectorization
        Selected schemes and packed values in assignment-major order.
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
    """Pack multiple component types for several assignments each.

    Parameters
    ----------
    patterns : Sequence[object]
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignments : object
        Optional schemes grouped by component; ``None`` generates supported schemes.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    ComponentAssignmentVectorization
        Per-component schemes and packed values in component input order.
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
    """Pack pattern values for supplied or automatically generated schemes.

    When ``assignments`` is omitted, every scheme whose memberships exactly
    match rows in ``patterns`` is generated.  Each pattern-value input is
    transformed independently for every scheme.

    Parameters
    ----------
    patterns : object
        Boolean sharing rows with one variant per column; sequences group matrices by component.
    assignments : object
        Optional flat or component-grouped schemes; omitted entries are generated.
    *pattern_values : object
        Matrices with one value row per pattern, packed in assignment-membership order.

    Returns
    -------
    AssignmentVectorization | ComponentAssignmentVectorization
        Assignment-major packed arrays for one component, or a component-major
        aggregate for multiple component types.
    """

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
        for index, component_pattern in enumerate(component_patterns):
            selected = selected_by_component[index]
            component_result = _vectors_for_assignment_schemes_single(
                component_pattern,
                *(values[index] for values in values_by_input),
                assignments=selected,
            )
            components.append(component_result)
        return ComponentAssignmentVectorization(tuple(components))
    if isinstance(assignments, ComponentAssignmentSchemes):
        raise TypeError("single-component patterns require a flat assignment sequence")
    return _vectors_for_assignment_schemes_single(
        patterns,
        *pattern_values,
        assignments=_flat_assignment_schemes(assignments),
    )


def _vectors_for_assignment_schemes_single(
    patterns: object,
    *pattern_values: object,
    assignments: Sequence[AssignmentScheme] | None,
) -> AssignmentVectorization:
    """Pack pattern values for all selected schemes of one component type."""

    normalized = _pattern_matrix(patterns)
    selected = (
        _restricted_assignment_schemes_single(normalized, order="by_groups")
        if assignments is None or len(assignments) == 0
        else tuple(assignments)
    )
    packed = tuple(
        _vectors_for_assignment_scheme_single(
            normalized,
            assignment,
            *pattern_values,
        )
        for assignment in selected
    )
    return AssignmentVectorization(selected, packed)
