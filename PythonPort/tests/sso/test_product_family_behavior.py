"""Tests for public product-family compatibility helpers and heuristics.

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
from designopt.sso.regions import BoundingBoxRegion


@dataclass(frozen=True)
class ScoredBoxRegion:
    """Box-shaped region exposing the legacy product-family protocol."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]

    def contains(self, designs: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Classify designs against the interval bounds."""

        return np.all((designs >= self.lower_bounds) & (designs <= self.upper_bounds), axis=1)


@dataclass(frozen=True)
class AnalyticalIntervalRegion:
    """One-dimensional feasible interval inside a wider sampling envelope."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]
    feasible_lower: float
    feasible_upper: float

    def classify(
        self,
        designs: NDArray[np.float64],
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
        """Return exact signed distance from the feasible interval."""

        score = np.maximum(
            self.feasible_lower - designs[:, 0],
            designs[:, 0] - self.feasible_upper,
        )
        return score <= 0.0, score


class ProductFamilyBehaviorTests(unittest.TestCase):
    """Verify helper transformations, direct region integration, and heuristics."""

    def test_binary_cardinality_growth_is_unique_and_deterministic(self) -> None:
        """Each result activates exactly one additional entry."""

        result = increase_binary_cardinality(np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]]))
        np.testing.assert_array_equal(
            result,
            np.array([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]], dtype=bool),
        )

    def test_common_combinatorial_boundaries_and_validation(self) -> None:
        """Combinatorial helpers handle boundary inputs and reject invalid inputs."""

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
        self.assertEqual(bell_number(0), 1)
        self.assertEqual(stirling_numbers(0), (1,))
        self.assertEqual(all_assignment_schemes(0), (AssignmentScheme(()),))
        self.assertEqual(
            tuple(scheme.groups for scheme in all_assignment_schemes(3)),
            ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)),
        )
        self.assertNotEqual(
            all_assignment_schemes(4, order="rgs"),
            all_assignment_schemes(4),
        )
        with self.assertRaisesRegex(ValueError, "order"):
            all_assignment_schemes(3, order="invalid")  # type: ignore[arg-type]
        self.assertEqual(
            canonicalize_assignment(np.array([3, 5, 3, 2, 5])).groups,
            (0, 1, 0, 2, 1),
        )

    def test_order_mode_accepts_camel_case_alias_spellings(self) -> None:
        """The byComponentVariants/byGroups OrderMode aliases are accepted."""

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
        """The pattern-vector helper generates schemes and accepts multiple inputs."""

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
        """Direct candidate filtering honors the validity, candidate, and cadence options."""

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
        """Pattern filters, vector transforms, and block reordering give expected values."""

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
        np.testing.assert_array_equal(transformed, [10.0, 20.0, 30.0, 40.0])
        assignment, arrays = canonicalize_assignment_with_arrays(
            np.array([1, 1, 0]),
            np.array([[30.0, 40.0, 10.0, 20.0]]),
        )
        self.assertEqual(assignment.groups, (0, 0, 1))
        np.testing.assert_array_equal(arrays[0], [[10.0, 20.0, 30.0, 40.0]])

    def test_product_family_accepts_native_solution_space_regions(self) -> None:
        """No adapter is needed between solution-space and product-family regions."""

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
        np.testing.assert_array_equal(
            result.patterns,
            np.array(
                [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]],
                dtype=bool,
            ),
        )
        np.testing.assert_allclose(result.designs, [[0.5], [1.0], [2.5], [0.75]])
        np.testing.assert_allclose(result.lower_bounds, [[0.0], [0.5], [2.0], [0.5]])
        np.testing.assert_allclose(result.upper_bounds, [[1.0], [1.5], [3.0], [1.0]])
        np.testing.assert_array_equal(
            result.failed_patterns,
            np.array([[1, 0, 1], [0, 1, 1]], dtype=bool),
        )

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

    def test_component_constraint_columns_put_solution_space_columns_first(self) -> None:
        """All solution-space columns precede every user-constraint column."""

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
        """Multicomponent box workflows match each component solved independently."""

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
        """The clique, random, and score heuristics are available and deterministic."""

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
        self.assertEqual(clique.diagnostics.requested_method, "repeat-search")
        self.assertEqual(clique.diagnostics.selected_method, "repeat-search")
        self.assertEqual(clique.diagnostics.number_product_variants, 3)
        self.assertEqual(clique.diagnostics.number_component_variants, 2)
        self.assertIsNotNone(clique.diagnostics.elapsed_seconds)

    def test_random_grouping_forwards_sampler_options(self) -> None:
        """Custom samplers receive the configured sampler options."""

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
        self.assertEqual(markers, [23])

    def test_random_grouping_empty_tie_breaking_and_bounded_retry(self) -> None:
        """Empty output, frequency/score ties, and retry failure behave as documented."""

        empty = random_compatible_groups(())
        self.assertEqual(empty.assignment.groups, ())
        self.assertEqual(empty.designs, ())
        regions = (
            ScoredBoxRegion(np.array([0.0]), np.array([2.0])),
            ScoredBoxRegion(np.array([0.0]), np.array([1.0])),
            ScoredBoxRegion(np.array([1.0]), np.array([2.0])),
        )
        sample_calls = 0

        def pattern_sampler(
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            number_samples: int,
            rng: np.random.Generator,
        ) -> NDArray[np.float64]:
            nonlocal sample_calls
            del rng
            sample_calls += 1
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
        self.assertEqual(sample_calls, 2)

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
                    AnalyticalIntervalRegion(
                        np.array([0.0]),
                        np.array([1.0]),
                        0.4,
                        0.6,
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

    def test_clique_auto_thresholds_and_infeasible_singleton_fallback(self) -> None:
        """All automatic method branches and finite singleton fallback are retained."""

        options = CliqueSearchOptions()
        self.assertEqual(options.resolve(8), CliqueSelectionMethod.REPEAT_SEARCH)
        self.assertEqual(options.resolve(9), CliqueSelectionMethod.DEPTH_LEVEL)
        self.assertEqual(options.resolve(31), CliqueSelectionMethod.PURE_BACKTRACKING)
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
            result = clique_compatible_groups(
                (region, region),
                common_design_finder=infeasible_finder,
                options=CliqueSearchOptions(method=method),
            )
            self.assertEqual(result.assignment.groups, (0, 1))
            np.testing.assert_allclose(result.designs, [[2.5], [2.5]])
            np.testing.assert_allclose(result.bounds[0], [[2.0], [3.0]])
            self.assertEqual(result.diagnostics.singleton_fallbacks, 2)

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
            self.assertGreater(result.diagnostics.cache_entries, 0)


if __name__ == "__main__":
    unittest.main()
