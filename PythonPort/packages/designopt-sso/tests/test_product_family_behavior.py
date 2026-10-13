"""Test public product-family compatibility helpers and heuristics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core.geometry import Box
from designopt.sso.family import (
    AssignmentScheme,
    CliqueSearchOptions,
    CliqueSelectionMethod,
    CommonDesignOptions,
    CommonDesignResult,
    RandomGroupingOptions,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    all_inclusive_bounds,
    assignment_schemes_from_commonality,
    bell_number,
    box_commonality,
    canonicalize_assignment,
    canonicalize_assignment_with_arrays,
    clique_compatible_groups,
    common_bounds,
    component_cumulative_score,
    component_product_family_constraints,
    find_common_design,
    group_boxes,
    group_intervals,
    increase_binary_cardinality,
    random_compatible_groups,
    restricted_assignment_schemes,
    score_compatible_groups,
    stirling_numbers,
    validate_component_commonality,
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
)
from designopt.sso.regions import AnalyticalRegion, BoundingBoxRegion


@dataclass(frozen=True)
class ScoredBoxRegion:
    """Box-shaped region exposing the legacy product-family required interface."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]

    def contains(self, designs: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Classify designs against the interval bounds."""

        return np.all((designs >= self.lower_bounds) & (designs <= self.upper_bounds), axis=1)


class ProductFamilyBehaviorTests(unittest.TestCase):
    """Verify helper transformations, direct region integration, and heuristics."""

    def test_binary_cardinality_growth_is_unique_and_deterministic(self) -> None:
        """Each result activates exactly one additional entry."""

        result = increase_binary_cardinality(np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]]))
        np.testing.assert_array_equal(
            sorted(map(tuple, result)),
            sorted(
                ((True, True, False, True), (True, False, True, True), (False, True, True, True))
            ),
        )

    def test_common_combinatorial_boundaries_and_validation(self) -> None:
        """Zero and full cardinalities give unique vectors. Invalid binary inputs are rejected."""

        np.testing.assert_array_equal(
            all_binary_vectors(3, 0),
            np.zeros((1, 3), dtype=np.bool_),
        )
        np.testing.assert_array_equal(
            all_binary_vectors(3, 3),
            np.ones((1, 3), dtype=np.bool_),
        )
        self.assertEqual(all_binary_vectors(3, 4).shape, (0, 3))
        with self.assertRaisesRegex(ValueError, "binary"):
            increase_binary_cardinality([[1, 2, 0]])

    def test_empty_partition_has_one_assignment(self) -> None:
        """The empty set has one partition and one zero-order Stirling value."""

        self.assertEqual(bell_number(0), 1)
        self.assertEqual(stirling_numbers(0), (1,))
        self.assertEqual(all_assignment_schemes(0), (AssignmentScheme(()),))

    def test_three_variant_partitions_and_order_validation(self) -> None:
        """All five literal partitions preserve zero-based restricted-growth labels."""

        self.assertEqual(
            {scheme.groups for scheme in all_assignment_schemes(3)},
            {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)},
        )
        self.assertNotEqual(
            all_assignment_schemes(4, order="rgs"),
            all_assignment_schemes(4),
        )
        with self.assertRaisesRegex(ValueError, "order"):
            all_assignment_schemes(3, order="invalid")  # type: ignore[arg-type]

    def test_arbitrary_group_labels_are_canonicalized(self) -> None:
        """Canonical labels preserve the original equivalence relation."""

        self.assertEqual(
            canonicalize_assignment(np.array([3, 5, 3, 2, 5])).groups,
            (0, 1, 0, 2, 1),
        )

    def test_order_mode_accepts_documented_group_order_spellings(self) -> None:
        """byComponentVariants and byGroups select the documented group order."""

        by_groups = all_assignment_schemes(4)
        self.assertEqual(all_assignment_schemes(4, order="byComponentVariants"), by_groups)
        self.assertEqual(all_assignment_schemes(4, order="byGroups"), by_groups)
        complete = all_commonality_patterns(4, sort_by_shared_count=False)
        restricted_by_groups = restricted_assignment_schemes(complete)
        self.assertEqual(
            restricted_assignment_schemes(complete, order="byComponentVariants"),
            restricted_by_groups,
        )
        self.assertEqual(
            restricted_assignment_schemes(complete, order="byGroups"),
            restricted_by_groups,
        )
        with self.assertRaisesRegex(ValueError, "order"):
            all_assignment_schemes(3, order="byComponentVariant")  # type: ignore[arg-type]

    def test_restricted_assignment_normalization_ordering_and_missing_variants(self) -> None:
        """Restricted schemes normalize patterns and preserve both order modes."""

        normalized = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
        redundant = np.array(
            [[0, 0, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]],
            dtype=bool,
        )
        self.assertEqual(
            restricted_assignment_schemes(redundant),
            restricted_assignment_schemes(normalized),
        )
        self.assertEqual(
            restricted_assignment_schemes(np.array([[1, 1, 0]], dtype=bool)),
            (),
        )
        self.assertEqual(
            restricted_assignment_schemes(np.zeros((2, 3), dtype=bool)),
            (),
        )
        complete = all_commonality_patterns(4, sort_by_shared_count=False)
        self.assertEqual(
            restricted_assignment_schemes(complete),
            all_assignment_schemes(4),
        )
        self.assertEqual(
            restricted_assignment_schemes(complete, order="rgs"),
            all_assignment_schemes(4, order="rgs"),
        )

    def test_vectorization_supports_multiple_inputs_and_automatic_schemes(self) -> None:
        """The pattern-vector helper expands a unique supported assignment into grouped values."""

        patterns = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
        lower = np.array([[10, 20], [30, 40]])
        upper = np.array([[11, 22], [33, 44]])
        result = vectors_for_assignment_schemes(patterns, lower, upper)
        self.assertEqual(result.assignments, (AssignmentScheme((0, 0, 1)),))
        self.assertEqual(len(result.values_by_assignment), 1)
        np.testing.assert_array_equal(
            result.values_by_assignment[0][0],
            [10, 20, 30, 40],
        )
        np.testing.assert_array_equal(
            result.values_by_assignment[0][1],
            [11, 22, 33, 44],
        )

    def test_assignment_filter_accepts_validity_candidates_and_cadence(self) -> None:
        """Direct candidate filtering applies validity masks and supports the configured cadence."""

        patterns = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
        candidates = (
            AssignmentScheme((0, 0, 1)),
            AssignmentScheme((0, 1, 1)),
            AssignmentScheme((0, 1, 2)),
        )
        result = assignment_schemes_from_commonality(
            patterns,
            is_valid=np.array([True, False]),
            assignment_schemes=candidates,
            unspecified_are_invalid=False,
            cadence_removal=1,
        )
        self.assertEqual(result, (candidates[0], candidates[2]))

    def test_assignment_filter_transform_and_block_reordering(self) -> None:
        """Pattern restrictions retain supported assignments and their grouped vectors."""

        patterns = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
        schemes = assignment_schemes_from_commonality(patterns, cadence_removal=1)
        self.assertEqual(
            tuple(item.groups for item in schemes),
            ((0, 0, 1), (0, 1, 2)),
        )
        transformed = vectors_for_assignment_scheme(
            patterns,
            schemes[0],
            np.array([[10.0, 20.0], [30.0, 40.0]]),
        )[0]
        np.testing.assert_allclose(transformed, [10.0, 20.0, 30.0, 40.0], rtol=1e-12, atol=1e-12)

    def test_block_reordering_preserves_assignment_values(self) -> None:
        """Canonical group relabeling moves each corresponding value block."""

        assignment, arrays = canonicalize_assignment_with_arrays(
            np.array([1, 1, 0]),
            np.array([[30.0, 40.0, 10.0, 20.0]]),
        )
        self.assertEqual(assignment.groups, (0, 0, 1))
        np.testing.assert_allclose(arrays[0], [[10.0, 20.0, 30.0, 40.0]], rtol=1e-12, atol=1e-12)

    def test_product_family_accepts_native_solution_space_regions(self) -> None:
        """No adapter is needed between solution space and product-family regions."""

        regions = (
            BoundingBoxRegion(
                Box(np.array([0.0]), np.array([2.0])),
                Box(np.array([0.0]), np.array([1.0])),
            ),
            BoundingBoxRegion(
                Box(np.array([0.0]), np.array([2.0])),
                Box(np.array([0.5]), np.array([1.5])),
            ),
        )
        scores = component_cumulative_score(np.array([[0.75], [1.75]]), regions)
        self.assertLess(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)
        result = validate_component_commonality(regions)
        self.assertEqual(result.patterns.shape, (3, 2))
        self.assertEqual(result.failed_patterns.shape, (0, 2))
        self.assertEqual({tuple(row) for row in result.patterns}, {(1, 0), (0, 1), (1, 1)})
        for pattern, design in zip(result.patterns, result.designs, strict=True):
            for selected, region in zip(pattern, regions, strict=True):
                if selected:
                    self.assertTrue(region.classify(np.asarray(design)[None, :]).is_inside[0])

    def test_commonality_validation_prunes_failed_supersets_exactly(self) -> None:
        """Level-wise validation preserves valid and minimal failed patterns."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.5]), np.array([1.5])),
            ScoredBoxRegion(np.array([2.0]), np.array([3.0])),
        )
        result = validate_component_commonality(
            regions,
            common_design_options=CommonDesignOptions(
                known_designs=np.array([[0.5], [1.0], [2.5], [0.75]]),
                check_existing_samples=False,
                stop_when_existing_feasible=True,
            ),
        )
        expected = {
            (1, 0, 0): (0.5, 0.0, 1.0),
            (0, 1, 0): (1.0, 0.5, 1.5),
            (0, 0, 1): (2.5, 2.0, 3.0),
            (1, 1, 0): (0.75, 0.5, 1.0),
        }
        observed = {
            tuple(pattern): (float(design[0]), float(lower[0]), float(upper[0]))
            for pattern, design, lower, upper in zip(
                result.patterns,
                result.designs,
                result.lower_bounds,
                result.upper_bounds,
                strict=True,
            )
        }
        self.assertEqual(len(result.patterns), len(expected))
        self.assertEqual(observed.keys(), expected.keys())
        for pattern, values in observed.items():
            np.testing.assert_allclose(values, expected[pattern], atol=1e-12)
        failed = {tuple(row) for row in result.failed_patterns}
        self.assertEqual(len(result.failed_patterns), len(failed))
        self.assertEqual(failed, {(1, 0, 1), (0, 1, 1)})

    def test_component_constraints_include_region_and_user_parts(self) -> None:
        """The public constraint builder vectorizes each assignment block."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
        )
        constraints = component_product_family_constraints(
            np.array([[0.5], [2.0]]),
            regions,
            AssignmentScheme((0, 0)),
            constraint_function=lambda design, *, limit: design - limit,
            constraint_options={"limit": 0.75},
        )
        self.assertEqual(constraints.shape, (2, 2))
        self.assertLess(constraints[0, 0], 0.0)
        self.assertGreater(constraints[1, 0], 0.0)
        np.testing.assert_allclose(constraints, [[-0.5, -0.25], [np.sqrt(2.0), 1.25]], atol=1e-12)

    def test_component_constraints_place_coverage_before_excess_constraints(self) -> None:
        """All solution space columns precede every user-constraint column."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.5]), np.array([1.5])),
            ScoredBoxRegion(np.array([2.0]), np.array([3.0])),
        )
        constraints = component_product_family_constraints(
            np.array([0.75, 2.5]),
            regions,
            AssignmentScheme((0, 0, 1)),
            constraint_function=lambda design, *, limit: design - limit,
            constraint_options={"limit": 2.0},
            use_variant_score=False,
        )
        np.testing.assert_allclose(
            constraints,
            [[-0.25, -0.5, -1.25, 0.5]],
        )

    def test_component_bounds_and_common_design_edge_contracts(self) -> None:
        """Intersection, enclosure, empty, disjoint, and shared cases are explicit."""

        regions = (
            ScoredBoxRegion(np.array([0.5, 0.25]), np.array([2.5, 3.5])),
            ScoredBoxRegion(np.array([1.5, 0.0]), np.array([3.5, 2.5])),
        )
        lower, upper = common_bounds(regions) or (None, None)
        np.testing.assert_allclose(lower, [1.5, 0.25])
        np.testing.assert_allclose(upper, [2.5, 2.5])
        inclusive_lower, inclusive_upper = all_inclusive_bounds(regions)
        np.testing.assert_allclose(inclusive_lower, [0.5, 0.0])
        np.testing.assert_allclose(inclusive_upper, [3.5, 3.5])
        self.assertIsNone(
            common_bounds(
                (
                    ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
                    ScoredBoxRegion(np.array([2.0]), np.array([3.0])),
                )
            )
        )

    def test_empty_and_disjoint_regions_have_no_common_design(self) -> None:
        """No witness is fabricated for empty or disjoint region inputs."""

        empty = find_common_design(())
        self.assertFalse(empty.feasible)
        self.assertIsNone(empty.design)
        disjoint = find_common_design(
            (
                ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
                ScoredBoxRegion(np.array([2.0]), np.array([3.0])),
            )
        )
        self.assertFalse(disjoint.feasible)
        self.assertIsNone(disjoint.design)

    def test_interval_grouping_handles_closed_and_degenerate_intervals(self) -> None:
        """Closed endpoints can share, including a singleton degenerate interval."""

        closed = group_intervals(np.array([[0.0, 1.0], [1.0, 2.0]]))
        self.assertEqual(closed.assignment.groups, (0, 0))
        np.testing.assert_allclose(closed.bounds, [[1.0], [1.0]])
        degenerate = group_intervals(np.array([[2.0], [2.0]]))
        self.assertEqual(degenerate.assignment.groups, (0,))
        np.testing.assert_allclose(degenerate.bounds, [[2.0], [2.0]])

    def test_multidimensional_box_grouping_exposes_shared_bounds(self) -> None:
        """The box heuristic handles component dimensions together."""

        boxes = np.array(
            [
                [[0.0, 0.5, 2.0], [0.0, 0.25, 2.0]],
                [[1.0, 1.5, 3.0], [1.0, 1.25, 3.0]],
            ]
        )
        grouping = group_boxes(boxes, ((0, 1),))[0]
        self.assertEqual(grouping.assignment.groups, (0, 0, 1))
        self.assertEqual(grouping.bounds.shape, (2, 2, 2))
        np.testing.assert_allclose(grouping.bounds[:, :, 0], [[0.5, 0.25], [1.0, 1.0]])

    def test_box_commonality_and_grouping_match_each_component_independently(self) -> None:
        """Independent interval intersections determine each component's shared bounds."""

        boxes = np.array(
            [
                [[0.0, 0.5, 2.0], [0.0, 2.0, 0.5]],
                [[1.0, 1.5, 3.0], [1.0, 3.0, 1.5]],
            ]
        )
        grouping = group_boxes(boxes, ((0,), (1,)))
        self.assertEqual(grouping[0].assignment.groups, (0, 0, 1))
        self.assertEqual(grouping[1].assignment.groups, (0, 1, 0))
        np.testing.assert_allclose(grouping[0].bounds[:, 0, :], [[0.5, 2.0], [1.0, 3.0]])
        np.testing.assert_allclose(grouping[1].bounds[:, 0, :], [[0.5, 2.0], [1.0, 3.0]])

        workflow_boxes = np.empty((2, 3, 3), dtype=np.float64)
        workflow_boxes[:, :, 0] = [[0.2, 0.2, 0.2], [0.8, 0.3, 0.7]]
        workflow_boxes[:, :, 1] = [[0.2, 0.5, 0.4], [0.8, 0.6, 0.5]]
        workflow_boxes[:, :, 2] = [[0.2, 0.8, 0.1], [0.8, 0.9, 0.2]]
        patterns = np.array(
            [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            dtype=bool,
        )
        commonality = box_commonality(workflow_boxes, ((0, 1), (2,)), patterns)
        self.assertEqual(commonality[0].patterns.shape, (0, 3))
        np.testing.assert_array_equal(commonality[1].patterns, patterns[:2])
        np.testing.assert_allclose(commonality[1].lower_bounds, [[0.4], [0.2]])
        np.testing.assert_allclose(commonality[1].upper_bounds, [[0.5], [0.2]])

    def test_clique_random_and_score_heuristics_return_feasible_covers(self) -> None:
        """Clique, random, and score grouping return feasible covers of the variants."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.25]), np.array([1.25])),
            ScoredBoxRegion(np.array([2.0]), np.array([3.0])),
        )
        clique = clique_compatible_groups(
            regions,
            options=CliqueSearchOptions(method=CliqueSelectionMethod.REPEAT_SEARCH),
        )
        random = random_compatible_groups(
            regions,
            options=RandomGroupingOptions(number_samples=500, maximum_sampling_attempts=3),
            rng=np.random.default_rng(7),
        )
        score = score_compatible_groups(regions)
        for result in (clique, random, score):
            self.assertEqual(result.assignment.number_of_groups, 2)
            self.assertEqual(len(result.designs), 2)
            for variant, group in enumerate(result.assignment.groups):
                witness = np.asarray(result.designs[group])[None, :]
                self.assertTrue(regions[variant].contains(witness)[0])
        self.assertEqual(clique.diagnostics.requested_method, "repeat-search")
        self.assertEqual(clique.diagnostics.selected_method, "repeat-search")
        self.assertEqual(clique.diagnostics.number_product_variants, 3)
        self.assertEqual(clique.diagnostics.number_component_variants, 2)
        self.assertIsNotNone(clique.diagnostics.elapsed_seconds)

    def test_random_grouping_forwards_sampler_options(self) -> None:
        """Custom samplers receive their configured positional options."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
        )
        markers: list[int] = []

        def sampler(
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            number_samples: int,
            rng: np.random.Generator,
            *,
            marker: int,
        ) -> NDArray[np.float64]:
            del rng
            markers.append(marker)
            return np.repeat(((lower + upper) / 2.0)[None, :], number_samples, axis=0)

        result = random_compatible_groups(
            regions,
            options=RandomGroupingOptions(number_samples=4, maximum_sampling_attempts=1),
            sampler=sampler,
            sampler_options={"marker": 23},
        )
        self.assertEqual(result.assignment.groups, (0, 0))
        self.assertTrue(markers)
        self.assertEqual(set(markers), {23})
        np.testing.assert_allclose(result.designs, [[0.5]], atol=1e-12)

    def test_random_grouping_empty_input_returns_no_groups_or_designs(self) -> None:
        """An empty variant set yields an empty assignment and no group designs."""

        empty = random_compatible_groups(())
        self.assertEqual(empty.assignment.groups, ())
        self.assertEqual(empty.designs, ())

    def test_random_grouping_resolves_frequency_and_score_ties(self) -> None:
        """Controlled equally frequent patterns use scores to select feasible groups."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([2.0])),
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([1.0]), np.array([2.0])),
        )

        def pattern_sampler(
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            number_samples: int,
            rng: np.random.Generator,
        ) -> NDArray[np.float64]:
            del rng
            self.assertEqual(number_samples, 4)
            fractions = np.array([0.125, 0.25, 0.75, 0.875])[:, None]
            return lower + fractions * (upper - lower)

        grouping = random_compatible_groups(
            regions,
            options=RandomGroupingOptions(number_samples=4, maximum_sampling_attempts=1),
            sampler=pattern_sampler,
        )
        self.assertEqual(grouping.assignment.groups, (0, 0, 1))
        np.testing.assert_allclose(grouping.designs, [[0.5], [1.25]])
        np.testing.assert_allclose(grouping.bounds, [[[0.0], [1.0]], [[1.0], [2.0]]])

    def test_random_grouping_stops_at_configured_retry_budget(self) -> None:
        """Unavailable witnesses exhaust the explicitly configured sampling budget."""

        retry_calls = 0

        def infeasible_sampler(
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            number_samples: int,
            rng: np.random.Generator,
        ) -> NDArray[np.float64]:
            nonlocal retry_calls
            del lower, upper, rng
            retry_calls += 1
            return np.zeros((number_samples, 1))

        with self.assertRaisesRegex(RuntimeError, "did not find"):
            random_compatible_groups(
                (
                    AnalyticalRegion(
                        Box(np.array([0.0]), np.array([1.0])),
                        score_function=lambda designs: np.maximum(
                            0.4 - designs[:, 0],
                            designs[:, 0] - 0.6,
                        ),
                    ),
                ),
                options=RandomGroupingOptions(
                    number_samples=2,
                    maximum_sampling_attempts=2,
                ),
                sampler=infeasible_sampler,
            )
        self.assertEqual(retry_calls, 2)

    def test_clique_accepts_complete_common_design_options(self) -> None:
        """Clique searches route the same common-design configuration as score search."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.25]), np.array([1.25])),
        )
        result = clique_compatible_groups(
            regions,
            common_design_options=CommonDesignOptions(
                known_designs=np.array([[0.5]]),
                check_existing_samples=False,
                stop_when_existing_feasible=True,
            ),
        )
        self.assertEqual(result.assignment.groups, (0, 0))
        np.testing.assert_allclose(result.designs, [[0.5]])

    def test_score_grouping_exposes_inner_common_design_options(self) -> None:
        """The improved subset search can configure its common-design checks."""

        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([0.25]), np.array([1.25])),
            ScoredBoxRegion(np.array([2.0]), np.array([3.0])),
        )
        result = score_compatible_groups(
            regions,
            common_design_options=CommonDesignOptions(
                known_designs=np.array([[0.5], [2.5]]),
                check_existing_samples=False,
                check_score_optimization=False,
            ),
        )
        self.assertEqual(result.assignment.groups, (0, 0, 1))
        np.testing.assert_allclose(result.designs, [[0.5], [2.5]])

    def test_clique_option_thresholds_are_validated(self) -> None:
        """Automatic method thresholds cannot be reversed."""

        with self.assertRaisesRegex(ValueError, "threshold"):
            CliqueSearchOptions(
                auto_repeat_search_maximum_variants=9,
                auto_depth_level_maximum_variants=8,
            )

    def test_clique_auto_thresholds_select_three_method_ranges(self) -> None:
        """Two thresholds divide variant counts into three automatic method ranges.

        Counts up to two use repeat search; three or four use depth-level search.
        Larger counts use pure backtracking.
        """

        options = CliqueSearchOptions(
            auto_repeat_search_maximum_variants=2, auto_depth_level_maximum_variants=4
        )
        self.assertEqual(options.resolve(2), CliqueSelectionMethod.REPEAT_SEARCH)
        self.assertEqual(options.resolve(3), CliqueSelectionMethod.DEPTH_LEVEL)
        self.assertEqual(options.resolve(5), CliqueSelectionMethod.PURE_BACKTRACKING)

    def test_unresolved_singletons_raise_for_each_clique_method(self) -> None:
        """Every explicit method rejects a failed singleton witness search."""

        region = ScoredBoxRegion(np.array([2.0]), np.array([3.0]))

        def infeasible_finder(
            selected: tuple[ScoredBoxRegion, ...],
        ) -> CommonDesignResult:
            del selected
            return CommonDesignResult(False, None, np.inf, 1)

        for method in (
            CliqueSelectionMethod.PURE_BACKTRACKING,
            CliqueSelectionMethod.DEPTH_LEVEL,
            CliqueSelectionMethod.REPEAT_SEARCH,
        ):
            with self.assertRaisesRegex(ValueError, "common_design"):
                clique_compatible_groups(
                    (region, region),
                    common_design_finder=infeasible_finder,
                    options=CliqueSearchOptions(method=method),
                )

    def test_clique_auto_selection_is_exercised_for_every_method(self) -> None:
        """Automatic thresholds drive the actual clique algorithm, not just resolution."""

        regions = tuple(ScoredBoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))
        for repeat, depth, expected in (
            (3, 4, "repeat-search"),
            (1, 3, "depth-level"),
            (1, 2, "pure-backtracking"),
        ):
            result = clique_compatible_groups(
                regions,
                options=CliqueSearchOptions(
                    auto_repeat_search_maximum_variants=repeat,
                    auto_depth_level_maximum_variants=depth,
                ),
            )
            self.assertEqual(result.assignment.groups, (0, 0, 0))
            self.assertEqual(result.diagnostics.requested_method, "auto")
            self.assertEqual(result.diagnostics.selected_method, expected)
            for variant, group in enumerate(result.assignment.groups):
                self.assertTrue(
                    regions[variant].contains(np.asarray(result.designs[group])[None, :])[0]
                )


if __name__ == "__main__":
    unittest.main()
