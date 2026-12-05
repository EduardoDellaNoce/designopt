# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test product-family partition counts, assignment enumeration, and commonality restrictions."""

from __future__ import annotations

import pickle
from itertools import islice

import numpy as np
import pytest

from designoptpy.sso.family import (
    AssignmentScheme,
    BellNumberResult,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    canonicalize_assignment,
    canonicalize_assignment_with_arrays,
    compute_bell_number,
    enumerate_assignment_schemes,
    increase_binary_cardinality,
    iter_assignment_schemes,
    iter_binary_vectors,
    iter_commonality_patterns,
    restricted_assignment_schemes,
    stirling_numbers,
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
)


def test_stirling_and_bell_numbers() -> None:
    """Stirling and Bell counts agree with the enumerated partitions."""

    # Four variants give Stirling counts (1, 7, 6, 1), whose sum is the Bell count 15.
    assert stirling_numbers(4) == (1, 7, 6, 1)
    assert bell_number(5) == 52
    assert len(all_assignment_schemes(4)) == 15


def test_bell_result_exposes_row_and_complete_stirling_table() -> None:
    """The Bell result holds the count, the current Stirling row, and the full table."""

    result = compute_bell_number(4)
    assert isinstance(result, BellNumberResult)
    assert result.number == 15
    assert result.stirling_row == (1, 7, 6, 1)
    assert result.stirling_table == ((1, 0, 0, 0), (1, 1, 0, 0), (1, 3, 1, 0), (1, 7, 6, 1))
    assert compute_bell_number(0).stirling_table == ((1,),)


def test_empty_partition_has_one_assignment() -> None:
    """The empty set has one partition and one zero-order Stirling value."""

    assert bell_number(0) == 1
    assert stirling_numbers(0) == (1,)
    assert all_assignment_schemes(0) == (AssignmentScheme(()),)


def test_three_variant_partitions_and_order_validation() -> None:
    """Three variants give five restricted-growth partitions; an unknown order raises."""

    assert {scheme.groups for scheme in all_assignment_schemes(3)} == {
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
    }
    assert all_assignment_schemes(4, order="restricted-growth") != all_assignment_schemes(4)
    with pytest.raises(ValueError, match="order"):
        all_assignment_schemes(3, order="invalid")  # type: ignore[arg-type]


def test_assignment_stream_returns_calculated_three_variant_partitions() -> None:
    """The stream returns the five three-variant partitions in restricted-growth order."""

    actual = tuple(
        scheme.groups for scheme in iter_assignment_schemes(3, order="restricted-growth")
    )

    assert actual == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2))


def test_arbitrary_group_labels_are_canonicalized() -> None:
    """Canonical labels keep which variants share a group."""

    assert canonicalize_assignment(np.array([3, 5, 3, 2, 5])).groups == (0, 1, 0, 2, 1)


def test_block_reordering_preserves_assignment_values() -> None:
    """Canonical relabeling moves each value block with its group."""

    assignment, arrays = canonicalize_assignment_with_arrays(
        np.array([1, 1, 0]),
        np.array([[30.0, 40.0, 10.0, 20.0]]),
    )
    assert assignment.groups == (0, 0, 1)
    np.testing.assert_allclose(arrays[0], [[10.0, 20.0, 30.0, 40.0]], rtol=1e-12, atol=1e-12)


def test_gapped_labels_move_companion_blocks_by_label_rank() -> None:
    """Gapped group labels move companion blocks by label rank, not label value."""
    # Label 5 has rank 0 (columns 0-1) and label 9 has rank 1 (columns 2-3).
    # First-appearance relabeling makes 9 the group 0, so its block moves first.
    assignment, arrays = canonicalize_assignment_with_arrays(
        np.array([9, 5, 9]), np.array([[50, 51, 90, 91]]), np.array([5, 9])
    )
    assert assignment.groups == (0, 1, 0)
    np.testing.assert_array_equal(arrays[0], [[90, 91, 50, 51]])
    np.testing.assert_array_equal(arrays[1], [9, 5])
    # The labels [7, 3, 7, 4] have the ranks [2, 0, 2, 1], so both give the same result.
    for labels in ([7, 3, 7, 4], [2, 0, 2, 1]):
        assignment, arrays = canonicalize_assignment_with_arrays(
            np.array(labels), np.array([[0, 1, 10, 11, 20, 21]]), np.array([[5, 6, 7]])
        )
        assert assignment.groups == (0, 1, 0, 2)
        np.testing.assert_array_equal(arrays[0], [[20, 21, 0, 1, 10, 11]])
        np.testing.assert_array_equal(arrays[1], [[7, 5, 6]])
    with pytest.raises(ValueError, match="divide evenly"):
        canonicalize_assignment_with_arrays(np.array([9, 5, 9]), np.array([[50, 51, 90]]))


def test_binary_vectors_and_patterns() -> None:
    """Enumerate two-of-four binary vectors and non-singleton patterns of three variants."""

    assert all_binary_vectors(4, 2).shape == (6, 4)
    assert all_commonality_patterns(3, exclude_singletons=True).shape == (4, 3)
    vectors = all_binary_vectors(4, 2)
    assert {tuple(row) for row in vectors} == {
        (1, 1, 0, 0),
        (1, 0, 1, 0),
        (1, 0, 0, 1),
        (0, 1, 1, 0),
        (0, 1, 0, 1),
        (0, 0, 1, 1),
    }
    patterns = all_commonality_patterns(3, exclude_singletons=True)
    assert {tuple(row) for row in patterns} == {(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)}


def test_common_combinatorial_boundaries_and_validation() -> None:
    """Zero and full cardinalities give one vector; nonbinary growth input raises."""

    np.testing.assert_array_equal(
        all_binary_vectors(3, 0),
        np.zeros((1, 3), dtype=np.bool_),
    )
    np.testing.assert_array_equal(
        all_binary_vectors(3, 3),
        np.ones((1, 3), dtype=np.bool_),
    )
    assert all_binary_vectors(3, 4).shape == (0, 3)
    with pytest.raises(ValueError, match="binary"):
        increase_binary_cardinality([[1, 2, 0]])


def test_binary_cardinality_growth_is_unique_and_deterministic() -> None:
    """Growth activates one more entry and merges children shared by several parents."""

    result = increase_binary_cardinality(np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]]))
    np.testing.assert_array_equal(
        sorted(map(tuple, result)),
        sorted(((True, True, False, True), (True, False, True, True), (False, True, True, True))),
    )


def test_lazy_enumerators_match_eager_order_and_support_prefixes() -> None:
    """Lazy enumerators match the eager order and yield prefixes of huge spaces."""

    for order in ("by-groups", "restricted-growth"):
        assert tuple(iter_assignment_schemes(5, order=order)) == all_assignment_schemes(
            5, order=order
        )
    np.testing.assert_array_equal(
        np.stack(tuple(iter_binary_vectors(5, 2))),
        all_binary_vectors(5, 2),
    )
    for sorted_patterns in (False, True):
        np.testing.assert_array_equal(
            np.stack(
                tuple(
                    iter_commonality_patterns(
                        5,
                        exclude_singletons=True,
                        sort_by_shared_count=sorted_patterns,
                    )
                )
            ),
            all_commonality_patterns(
                5,
                exclude_singletons=True,
                sort_by_shared_count=sorted_patterns,
            ),
        )

    huge = iter_assignment_schemes(30)
    prefix = tuple(islice(huge, 5))
    assert len(prefix) == 5
    assert prefix[0].groups == (0,) * 30
    assert prefix[1].groups == (0,) * 29 + (1,)
    assert len({scheme.groups for scheme in prefix}) == 5
    assert next(huge).groups not in {scheme.groups for scheme in prefix}


def test_lazy_prefixes_respect_restricted_singleton_groups() -> None:
    """Streamed first entries and singleton-only restricted covers have the expected members."""

    width = 12
    for order in ("restricted-growth", "by-groups"):
        scheme = next(iter_assignment_schemes(width, order=order))
        assert scheme.groups == (0,) * width
    pattern = next(iter_commonality_patterns(width, sort_by_shared_count=True))
    assert pattern.shape == (width,)
    assert np.all(pattern)
    restricted = restricted_assignment_schemes(np.eye(8, dtype=np.bool_), order="restricted-growth")
    assert restricted.schemes == (AssignmentScheme(tuple(range(8))),)


def test_eager_enumerations_have_no_item_cap() -> None:
    """Complete pattern and vector requests above 100,000 items are not truncated."""

    # 17 variants have 2**17 - 1 = 131071 nonempty patterns; 20 positions have
    # C(20, 10) = 184756 vectors with ten true entries.
    assert all_commonality_patterns(17).shape == (131071, 17)
    assert all_binary_vectors(20, 10).shape == (184756, 20)


# 60 variants need more bytes than the largest array index; 20,000 give a count with more
# than 4,300 decimal digits, which a decimal conversion in the message cannot handle.
@pytest.mark.parametrize("n_variants", [60, 20_000])
def test_unrepresentable_pattern_counts_raise_memory_error(n_variants: int) -> None:
    """A pattern matrix too large for any array raises ``MemoryError``, not ``ValueError``."""
    with pytest.raises(MemoryError, match="do not fit in memory"):
        all_commonality_patterns(n_variants)


@pytest.mark.parametrize("order", ["by-groups", "restricted-growth"])
def test_overlapping_pairs_require_an_allowed_remaining_singleton(order: str) -> None:
    """Pairs 01 and 12 each give one partition when their remaining singleton is allowed."""
    patterns = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=bool)
    result = restricted_assignment_schemes(patterns, order=order)  # type: ignore[arg-type]
    assert tuple(scheme.groups for scheme in result.schemes) == ((0, 0, 1), (0, 1, 1))


@pytest.mark.parametrize("order", ["by-groups", "restricted-growth"])
def test_complete_three_variant_patterns_have_five_manual_partitions(order: str) -> None:
    """All nonempty patterns of three variants admit all five partitions."""
    patterns = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        dtype=bool,
    )
    result = restricted_assignment_schemes(patterns, order=order)  # type: ignore[arg-type]
    assert tuple(scheme.groups for scheme in result.schemes) == (
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
    )


def test_independent_pairs_allow_four_manual_partitions() -> None:
    """Two disjoint pairs that can each share or split give four partitions."""
    patterns = np.array(
        [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=bool,
    )
    result = restricted_assignment_schemes(patterns)
    assert tuple(scheme.groups for scheme in result.schemes) == (
        (0, 0, 1, 1),
        (0, 0, 1, 2),
        (0, 1, 2, 2),
        (0, 1, 2, 3),
    )


@pytest.mark.parametrize("rows", [0, 1])
def test_restricted_search_of_zero_variants_returns_the_empty_partition(rows: int) -> None:
    """Zero variants give the empty partition, as the unrestricted enumeration does."""
    result = restricted_assignment_schemes(np.zeros((rows, 0), dtype=np.bool_))
    unrestricted = enumerate_assignment_schemes(0)
    assert result.schemes == unrestricted.schemes == (AssignmentScheme(()),)
    assert result.complete and result.visited_states == 1


def test_normalization_and_infeasible_inputs() -> None:
    """Empty and duplicate patterns are normalized; uncovered variants give no assignment."""

    normalized = np.array([[1, 1, 0], [0, 0, 1]], dtype=np.bool_)
    redundant = np.array(
        [[0, 0, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]],
        dtype=np.bool_,
    )
    assert restricted_assignment_schemes(redundant).schemes == (AssignmentScheme((0, 0, 1)),)
    assert (
        restricted_assignment_schemes(redundant).schemes
        == restricted_assignment_schemes(normalized).schemes
    )
    assert restricted_assignment_schemes(normalized).schemes == (AssignmentScheme((0, 0, 1)),)
    assert restricted_assignment_schemes(np.zeros((2, 3), dtype=np.bool_)).schemes == ()
    assert restricted_assignment_schemes(np.array([[1, 1, 0]], dtype=np.bool_)).schemes == ()
    assert restricted_assignment_schemes(np.array([[1]], dtype=np.bool_)).schemes == (
        AssignmentScheme((0,)),
    )
    with pytest.raises(ValueError, match="order"):
        restricted_assignment_schemes(normalized, order="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("order", ["by-groups", "restricted-growth"])
def test_complete_patterns_restrict_to_every_assignment_scheme(order: str) -> None:
    """Allowing every pattern leaves all fifteen four-variant partitions."""
    complete = all_commonality_patterns(4, sort_by_shared_count=False)
    assert restricted_assignment_schemes(complete, order=order).schemes == all_assignment_schemes(  # type: ignore[arg-type]
        4,
        order=order,  # type: ignore[arg-type]
    )


def test_pruning_solves_a_case_brute_force_cannot_enumerate() -> None:
    """Sixteen variants restricted to length-four windows give the one disjoint cover."""

    n_variants = 16
    window = 4
    rows = np.zeros((n_variants - window + 1, n_variants), dtype=np.bool_)
    for start in range(rows.shape[0]):
        rows[start, start : start + window] = True
    assert bell_number(n_variants) > 10**9
    result = restricted_assignment_schemes(rows)
    assert result.schemes == (AssignmentScheme((0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)),)
    assert result.complete


def test_restricted_budget_stops_before_the_next_search_state() -> None:
    """A state budget stops the restricted search and reports incomplete work."""
    # Eight singleton-only variants enter one search state per variant position.
    complete = restricted_assignment_schemes(np.eye(8, dtype=bool))
    assert complete.schemes == (AssignmentScheme((0, 1, 2, 3, 4, 5, 6, 7)),)
    assert complete.complete and complete.stop_reason == "completed"
    assert complete.visited_states == 8
    partial = restricted_assignment_schemes(np.eye(8, dtype=bool), evaluation_budget=7)
    assert partial.schemes == ()
    assert not partial.complete and partial.stop_reason == "evaluation-budget"
    assert partial.visited_states == 7
    with pytest.raises(ValueError, match="evaluation_budget"):
        restricted_assignment_schemes(np.eye(8, dtype=bool), evaluation_budget=-1)


_BY_GROUPS_THREE_PREFIX = (0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 4, 5)
_RESTRICTED_GROWTH_THREE_PREFIX = (0, 0, 0, 1, 2, 2, 3, 4, 5)


@pytest.mark.parametrize(
    ("n_variants", "order", "budget", "n_schemes", "complete"),
    [
        *(
            (3, "by-groups", budget, count, budget == 12)
            for budget, count in enumerate(_BY_GROUPS_THREE_PREFIX)
        ),
        *(
            (3, "restricted-growth", budget, count, budget == 8)
            for budget, count in enumerate(_RESTRICTED_GROWTH_THREE_PREFIX)
        ),
        (3, "by-groups", None, 5, True),
        (3, "restricted-growth", None, 5, True),
        (0, "by-groups", 0, 0, False),
        (0, "restricted-growth", None, 1, True),
        (1, "by-groups", 0, 0, False),
        (1, "restricted-growth", 1, 1, True),
    ],
)
def test_budgeted_enumeration_returns_the_group_count_prefix_and_state_count(
    n_variants: int,
    order: str,
    budget: int | None,
    n_schemes: int,
    complete: bool,
) -> None:
    """A state budget returns a prefix of the complete enumeration and counts entered states."""
    result = enumerate_assignment_schemes(
        n_variants,
        order=order,  # type: ignore[arg-type]
        evaluation_budget=budget,
    )
    expected = all_assignment_schemes(n_variants, order=order)  # type: ignore[arg-type]
    assert result.schemes == expected[:n_schemes]
    assert result.complete is complete
    assert result.stop_reason == ("completed" if complete else "evaluation-budget")
    # A search state is one partial assignment, counted when the search enters it.
    # Restricted growth enters (0), (0, 0), (0, 0, 0), (0, 0, 1), (0, 1), and the three
    # completions of (0, 1): eight states. The group-count order runs one pruned traversal
    # per target group count: 3 + 6 + 3 = 12 states. Zero variants enter one state.
    complete_states = {0: 1, 1: 1, 3: 12 if order == "by-groups" else 8}[n_variants]
    assert result.visited_states == (complete_states if budget is None else budget)


def test_assignment_order_names_are_exact() -> None:
    """Only the hyphenated order names are accepted, and both match the iterator order."""
    # Four variants take 35 states by group count and B(1) + B(2) + B(3) + B(4) = 23 by
    # restricted growth.
    for order, states in (("by-groups", 35), ("restricted-growth", 23)):
        result = enumerate_assignment_schemes(4, order=order)  # type: ignore[arg-type]
        assert result.schemes == tuple(iter_assignment_schemes(4, order=order))  # type: ignore[arg-type]
        assert result.visited_states == states
        assert restricted_assignment_schemes(np.eye(2, dtype=bool), order=order).complete  # type: ignore[arg-type]
    for old in ("by_groups", "rgs"):
        message = "order must be 'by-groups' or 'restricted-growth'"
        with pytest.raises(ValueError, match=message):
            enumerate_assignment_schemes(3, order=old)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=message):
            all_assignment_schemes(3, order=old)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=message):
            restricted_assignment_schemes(np.eye(2, dtype=bool), order=old)  # type: ignore[arg-type]


def test_restricted_budget_is_shared_across_component_types() -> None:
    """Component types share one state budget; later types get no schemes after it ends."""
    patterns = [np.ones((1, 8), dtype=bool), np.eye(3, dtype=bool)]
    complete = restricted_assignment_schemes(patterns)
    assert complete.schemes.schemes_by_component == (
        (AssignmentScheme((0,) * 8),),
        (AssignmentScheme((0, 1, 2)),),
    )
    assert complete.visited_states == 11
    partial = restricted_assignment_schemes(patterns, evaluation_budget=8)
    assert partial.schemes.schemes_by_component == ((AssignmentScheme((0,) * 8),), ())
    assert not partial.complete
    assert partial.visited_states == 8


def test_restricted_assignments_support_independent_component_types() -> None:
    """Each component pattern matrix restricts its own assignment schemes."""

    patterns = (
        np.array([[1, 1, 0], [0, 0, 1]], dtype=np.bool_),
        np.array([[1, 0, 1], [0, 1, 0]], dtype=np.bool_),
    )
    result = restricted_assignment_schemes(patterns).schemes
    assert isinstance(result, ComponentAssignmentSchemes)
    assert result.schemes_by_component == (
        (AssignmentScheme((0, 0, 1)),),
        (AssignmentScheme((0, 1, 0)),),
    )


def test_component_scheme_record_owns_nested_sequences_after_pickle() -> None:
    """Caller edits do not change stored component schemes, also after pickling."""
    shared = AssignmentScheme((0, 0))
    inputs = [[shared]]
    record = ComponentAssignmentSchemes(inputs)  # type: ignore[arg-type]
    inputs[0].append(AssignmentScheme((0, 1)))
    inputs.append([])
    assert record.schemes_by_component == ((shared,),)
    assert pickle.loads(pickle.dumps(record)).schemes_by_component == ((shared,),)
    with pytest.raises(TypeError, match="AssignmentScheme"):
        ComponentAssignmentSchemes([[(0, 0)]])  # type: ignore[arg-type]


def test_vectorization_supports_multiple_inputs_and_automatic_schemes() -> None:
    """A unique allowed scheme groups the blocks of every input array in the same order."""

    patterns = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
    lower = np.array([[10, 20], [30, 40]])
    upper = np.array([[11, 22], [33, 44]])
    result = vectors_for_assignment_schemes(patterns, lower, upper)
    assert result.assignments == (AssignmentScheme((0, 0, 1)),)
    assert len(result.values_by_assignment) == 1
    np.testing.assert_array_equal(
        result.values_by_assignment[0][0],
        [10, 20, 30, 40],
    )
    np.testing.assert_array_equal(
        result.values_by_assignment[0][1],
        [11, 22, 33, 44],
    )


def test_vector_packing_reads_the_logical_value_of_boolean_patterns() -> None:
    """Pattern lookup uses logical Boolean values, not raw storage bytes."""
    # A Boolean view of uint8 data holds any nonzero byte as true: [[255]] is [[True]], and
    # [[1], [2]] is one pattern listed twice.
    true_byte = np.array([[255]], dtype=np.uint8).view(np.bool_)
    single = vectors_for_assignment_scheme(true_byte, AssignmentScheme((0,)), np.array([[7.0]]))
    np.testing.assert_array_equal(single[0], [7.0])
    repeated = np.array([[1], [2]], dtype=np.uint8).view(np.bool_)
    with pytest.raises(ValueError, match="patterns must be unique"):
        vectors_for_assignment_scheme(repeated, AssignmentScheme((0,)), np.array([[7.0], [8.0]]))


def test_vector_packing_supports_multiple_components_and_inputs() -> None:
    """Packing keeps component, scheme, and input dimensions separate."""

    patterns = (
        np.array([[1, 1, 0], [0, 0, 1]], dtype=np.bool_),
        np.array([[1, 0, 1], [0, 1, 0]], dtype=np.bool_),
    )
    assignments = ComponentAssignmentSchemes(
        (
            (AssignmentScheme((0, 0, 1)),),
            (AssignmentScheme((0, 1, 0)),),
        )
    )
    lower = (np.array([[10, 20], [30, 40]]), np.array([[50], [60]]))
    upper = (np.array([[11, 22], [33, 44]]), np.array([[55], [66]]))
    result = vectors_for_assignment_schemes(
        patterns,
        lower,
        upper,
        assignments=assignments,
    )
    assert isinstance(result, ComponentAssignmentVectorization)
    np.testing.assert_array_equal(result.components[0].values_by_assignment[0][0], [10, 20, 30, 40])
    np.testing.assert_array_equal(result.components[0].values_by_assignment[0][1], [11, 22, 33, 44])
    np.testing.assert_array_equal(result.components[1].values_by_assignment[0][0], [50, 60])
    singular = vectors_for_assignment_scheme(
        patterns,
        (AssignmentScheme((0, 0, 1)), AssignmentScheme((0, 1, 0))),
        lower,
    )
    assert isinstance(singular, ComponentAssignmentVectorization)
    np.testing.assert_array_equal(
        singular.components[0].values_by_assignment[0][0], [10, 20, 30, 40]
    )
    np.testing.assert_array_equal(singular.components[1].values_by_assignment[0][0], [50, 60])
