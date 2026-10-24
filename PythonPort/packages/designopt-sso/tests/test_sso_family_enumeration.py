"""Test product-family partition counts, assignment enumeration, and commonality restrictions.

An assignment scheme partitions product variants into groups that share one component design.
Restricted growth string (RGS) labels number the groups by their first occurrence. A commonality
pattern lists the variants that one shared design can serve.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from itertools import islice

import numpy as np
import pytest

from designopt.sso.family import (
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
    """Count partitions by group count and by their total.

    A Stirling count gives partitions into a specified number of nonempty, unlabeled groups.
    Four variants give counts (1, 7, 6, 1), whose sum is the Bell count 15.
    The Bell count for five variants is 52.
    """

    assert stirling_numbers(4) == (1, 7, 6, 1)
    assert bell_number(5) == 52
    assert len(all_assignment_schemes(4)) == 15


def test_bell_result_exposes_row_and_complete_stirling_table() -> None:
    """Return fifteen partitions and the Stirling counts for one through four groups.

    Stirling numbers count partitions into a fixed number of nonempty groups.
    The row 1, 7, 6, 1 sums to the Bell number 15. Preceding rows retain
    smaller-set counts; the empty set has one partition.
    """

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
    """All five literal partitions preserve zero-based restricted-growth labels."""

    assert {scheme.groups for scheme in all_assignment_schemes(3)} == {
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
    }
    assert all_assignment_schemes(4, order="rgs") != all_assignment_schemes(4)
    with pytest.raises(ValueError, match="order"):
        all_assignment_schemes(3, order="invalid")  # type: ignore[arg-type]


def test_assignment_stream_returns_calculated_three_variant_partitions() -> None:
    """Return all five partitions in the requested restricted growth string (RGS) order.

    RGS labels number groups by their first occurrence, which removes duplicate partitions.
    """

    actual = tuple(scheme.groups for scheme in iter_assignment_schemes(3, order="rgs"))

    assert actual == ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2))


def test_arbitrary_group_labels_are_canonicalized() -> None:
    """Canonical labels preserve the original equivalence relation."""

    assert canonicalize_assignment(np.array([3, 5, 3, 2, 5])).groups == (0, 1, 0, 2, 1)


def test_block_reordering_preserves_assignment_values() -> None:
    """Canonical group relabeling moves each corresponding value block."""

    assignment, arrays = canonicalize_assignment_with_arrays(
        np.array([1, 1, 0]),
        np.array([[30.0, 40.0, 10.0, 20.0]]),
    )
    assert assignment.groups == (0, 0, 1)
    np.testing.assert_allclose(arrays[0], [[10.0, 20.0, 30.0, 40.0]], rtol=1e-12, atol=1e-12)


def test_binary_vectors_and_patterns() -> None:
    """Enumerate two-of-four choices and shared subsets of three variants.

    Choosing two positions from four gives six binary vectors.
    Three variants have three shared pairs and one shared triple after removing singletons.
    """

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
    """Zero and full cardinalities give unique vectors. Invalid binary inputs are rejected."""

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
    """Each result activates exactly one additional entry."""

    result = increase_binary_cardinality(np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]]))
    np.testing.assert_array_equal(
        sorted(map(tuple, result)),
        sorted(((True, True, False, True), (True, False, True, True), (False, True, True, True))),
    )


def test_lazy_enumerators_match_eager_order_and_support_prefixes() -> None:
    """Functions that produce results one at a time preserve exact order without precomputing
    total spaces.
    """

    for order in ("by_groups", "rgs"):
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
    """Partially consumed result sequences and restricted covers retain their requested
    membership.
    """

    width = 12
    for order in ("rgs", "by_groups"):
        scheme = next(iter_assignment_schemes(width, order=order))
        assert scheme.groups == (0,) * width
    pattern = next(iter_commonality_patterns(width, sort_by_shared_count=True))
    assert pattern.shape == (width,)
    assert np.all(pattern)
    restricted = restricted_assignment_schemes(np.eye(8, dtype=np.bool_), order="rgs")
    assert restricted.schemes == (AssignmentScheme(tuple(range(8))),)


def test_eager_enumerations_have_no_item_cap() -> None:
    """Complete pattern and vector requests above the former 100,000-item default succeed.

    Seventeen variants have ``2**17 - 1 = 131071`` nonempty patterns, and twenty positions have
    ``C(20, 10) = 184756`` vectors with ten true entries.
    """

    assert all_commonality_patterns(17).shape == (131071, 17)
    assert all_binary_vectors(20, 10).shape == (184756, 20)


@pytest.mark.parametrize("order", ["by_groups", "rgs"])
def test_overlapping_pairs_require_an_allowed_remaining_singleton(order: str) -> None:
    """Pairs 01 and 12 each give one partition when their remaining singleton is allowed."""
    patterns = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=bool)
    result = restricted_assignment_schemes(patterns, order=order)  # type: ignore[arg-type]
    assert tuple(scheme.groups for scheme in result.schemes) == ((0, 0, 1), (0, 1, 1))


@pytest.mark.parametrize("order", ["by_groups", "rgs"])
def test_complete_three_variant_patterns_have_five_manual_partitions(order: str) -> None:
    """Three variants have one whole group, three pair partitions, and all singletons."""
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
    """Each disjoint pair can share or split, giving four combinations."""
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


def test_normalization_and_infeasible_inputs() -> None:
    """Empty rows and duplicates are normalized. Uncovered variants cannot form assignments."""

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


@pytest.mark.parametrize("order", ["by_groups", "rgs"])
def test_complete_patterns_restrict_to_every_assignment_scheme(order: str) -> None:
    """Allowing every commonality pattern leaves all fifteen four-variant partitions."""
    complete = all_commonality_patterns(4, sort_by_shared_count=False)
    assert restricted_assignment_schemes(complete, order=order).schemes == all_assignment_schemes(  # type: ignore[arg-type]
        4,
        order=order,  # type: ignore[arg-type]
    )


def test_pruning_solves_a_case_brute_force_cannot_enumerate() -> None:
    """Sixteen variants restricted to sliding windows stay tractable."""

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
    """Eight singleton-only variants enter one search state per variant position.

    The complete search enters eight states and finds the single analytic scheme. A budget of
    seven stops before the final state, so it keeps no scheme and reports incomplete work.
    """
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


def test_restricted_budget_is_shared_across_component_types() -> None:
    """The whole-family matrix uses eight states; the second component then gets none.

    Component types after the budget stop receive empty scheme tuples.
    """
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
    """A sequence of matrices supplies separate component inputs."""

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
    """Caller edits cannot change immutable stored schemes before or after serialization."""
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
    """The pattern-vector helper expands a unique supported assignment into grouped values."""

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


def test_vector_packing_supports_multiple_components_and_inputs() -> None:
    """Packed bounds preserve component, scheme, and input dimensions."""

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
