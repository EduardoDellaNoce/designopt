"""Tests for public product-family compatibility helpers and heuristics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.geometry import Box
from designopt.product_family import (
    AssignmentScheme,
    CliqueSearchOptions,
    CliqueSelectionMethod,
    CommonDesignOptions,
    RandomGroupingOptions,
    assignment_schemes_from_commonality,
    canonicalize_assignment_with_arrays,
    clique_compatible_groups,
    component_cumulative_score,
    component_product_family_constraints,
    group_boxes,
    increase_binary_cardinality,
    random_compatible_groups,
    score_compatible_groups,
    validate_component_commonality,
    vectors_for_assignment_scheme,
)
from designopt.solution_spaces.regions import BoundingBoxRegion


@dataclass(frozen=True)
class ScoredBoxRegion:
    """Box-shaped region exposing the legacy product-family protocol."""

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
            result,
            np.array([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]], dtype=bool),
        )

    def test_assignment_filter_transform_and_block_reordering(self) -> None:
        """Pattern filters, vector transforms, and block reordering give expected values."""

        patterns = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
        schemes = assignment_schemes_from_commonality(patterns)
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
            constraint_function=lambda design: design - 0.75,
        )
        self.assertEqual(constraints.shape, (2, 2))
        self.assertLess(constraints[0, 0], 0.0)
        self.assertGreater(constraints[1, 0], 0.0)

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


if __name__ == "__main__":
    unittest.main()
