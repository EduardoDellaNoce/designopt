"""Tests for commonality enumeration and shared component design.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.product_family import (
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    box_commonality,
    clique_compatible_groups,
    find_common_design,
    group_intervals,
    interval_commonality,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    restricted_assignment_schemes,
    stirling_numbers,
)


@dataclass(frozen=True)
class BoxRegion:
    """Small test region implementing the candidate-region protocol."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]

    def contains(self, designs: NDArray[np.float64]) -> NDArray[np.bool_]:
        return np.all((designs >= self.lower_bounds) & (designs <= self.upper_bounds), axis=1)


@dataclass(frozen=True)
class SampledIntervalRegion:
    """Analytical interval with a wider search envelope and active samples."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]
    feasible_lower: float
    feasible_upper: float
    active_design: NDArray[np.float64]

    def classify(
        self, designs: NDArray[np.float64]
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
        """Return exact continuous interval membership scores."""

        score = np.maximum(self.feasible_lower - designs[:, 0], designs[:, 0] - self.feasible_upper)
        return score <= 0.0, score


def midpoint_optimizer(
    objective: Callable[[NDArray[np.float64]], float],
    initial_design: NDArray[np.float64],
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> OptimizationResult:
    """Return the supplied midpoint while exercising the injected contracts."""

    del lower_bounds, upper_bounds
    if constraint is not None and np.any(constraint(initial_design) > 0.0):
        return OptimizationResult(None, np.inf, "infeasible")
    return OptimizationResult(initial_design.copy(), objective(initial_design), "midpoint")


class ProductFamilyTests(unittest.TestCase):
    """Verify combinatorial counts, ordering, geometry, and sharing."""

    def test_stirling_and_bell_numbers(self) -> None:
        self.assertEqual(stirling_numbers(4), (1, 7, 6, 1))
        self.assertEqual(bell_number(5), 52)
        self.assertEqual(len(all_assignment_schemes(4)), 15)

    def test_assignment_schemes_are_zero_based_rgs(self) -> None:
        schemes = all_assignment_schemes(3)
        self.assertEqual(schemes[0].groups, (0, 0, 0))
        self.assertEqual(schemes[-1].groups, (0, 1, 2))

    def test_binary_vectors_and_patterns(self) -> None:
        self.assertEqual(all_binary_vectors(4, 2).shape, (6, 4))
        self.assertEqual(all_commonality_patterns(3, exclude_singletons=True).shape, (4, 3))

    def test_restricted_assignments(self) -> None:
        allowed = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
        schemes = restricted_assignment_schemes(allowed)
        self.assertEqual(tuple(scheme.groups for scheme in schemes), ((0, 0, 1),))

    def test_interval_commonality_and_grouping(self) -> None:
        intervals = np.array([[0.0, 0.5, 2.0], [1.0, 1.5, 3.0]])
        pattern = np.array([[1, 1, 0], [1, 0, 1]], dtype=bool)
        valid, intersection = interval_commonality(intervals, pattern)
        np.testing.assert_array_equal(valid, [True, False])
        np.testing.assert_allclose(intersection[0], [0.5, 1.0])
        grouping = group_intervals(intervals)
        self.assertEqual(grouping.assignment.number_of_groups, 2)

    def test_box_commonality_uses_every_component_dimension(self) -> None:
        boxes = np.array(
            [
                [[0.0, 0.5], [0.0, 2.0]],
                [[1.0, 1.5], [1.0, 3.0]],
            ]
        )
        result = box_commonality(boxes, ((0, 1),), np.array([[1, 1]], dtype=bool))[0]
        self.assertEqual(result.patterns.shape[0], 0)

    def test_common_design(self) -> None:
        regions = [
            BoxRegion(np.array([0.0]), np.array([1.0])),
            BoxRegion(np.array([0.5]), np.array([1.5])),
        ]
        result = find_common_design(regions)
        self.assertTrue(result.feasible)
        assert result.design is not None
        self.assertTrue(0.5 <= result.design[0] <= 1.0)

    def test_common_design_uses_active_samples_and_can_stop_before_optimization(self) -> None:
        """The pooled minimax sample honors the early-stop option."""

        regions = (
            SampledIntervalRegion(
                np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])
            ),
            SampledIntervalRegion(
                np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))
            ),
        )

        def unexpected_optimizer(*args: object, **kwargs: object) -> OptimizationResult:
            raise AssertionError("score optimization should have been skipped")

        result = find_common_design(
            regions,
            stop_when_existing_feasible=True,
            score_optimizer=unexpected_optimizer,
        )
        self.assertTrue(result.feasible)
        np.testing.assert_allclose(result.design, [0.75])
        self.assertEqual(result.evaluations, 1)

    def test_common_design_binds_optimizer_score_and_constraint_options(self) -> None:
        """Injected callbacks receive keyword options and the best sample start."""

        regions = (
            SampledIntervalRegion(
                np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])
            ),
            SampledIntervalRegion(
                np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))
            ),
        )
        calls: list[int] = []

        def optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial_design: NDArray[np.float64],
            lower_bounds: NDArray[np.float64],
            upper_bounds: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
            *,
            marker: int,
        ) -> OptimizationResult:
            calls.append(marker)
            np.testing.assert_allclose(initial_design, [0.75])
            np.testing.assert_allclose([lower_bounds, upper_bounds], [[0.0], [2.0]])
            assert constraint is not None
            self.assertLessEqual(constraint(initial_design)[0], 0.0)
            return OptimizationResult(initial_design, objective(initial_design), "injected")

        result = find_common_design(
            regions,
            score_optimizer=optimizer,
            score_optimizer_options={"marker": 17},
            constraint_function=lambda design, *, limit: design - limit,
            constraint_options={"limit": 1.0},
            use_variant_score=False,
        )
        self.assertTrue(result.feasible)
        self.assertEqual(calls, [17])

    def test_common_design_can_disable_both_search_stages(self) -> None:
        """Disabling score search retains the best infeasible existing sample."""

        regions = (
            SampledIntervalRegion(
                np.array([0.0]), np.array([3.0]), 0.0, 0.5, np.array([[0.25]])
            ),
            SampledIntervalRegion(
                np.array([0.0]), np.array([3.0]), 2.5, 3.0, np.empty((0, 1))
            ),
        )
        result = find_common_design(regions, check_score_optimization=False)
        self.assertFalse(result.feasible)
        np.testing.assert_allclose(result.design, [0.25])


class ProductFamilyOptimizationTests(unittest.TestCase):
    """Verify exhaustive optimality, injection, pruning, reuse, and fallback."""

    def test_box_exhaustive_selects_global_assignment_optimum(self) -> None:
        boxes = np.array([[[0.0, 0.0]], [[2.0, 2.0]]])

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            return float(np.sum((design - 1.0) ** 2) + assignment.number_of_groups)

        result = optimize_box_product_family_exhaustive(
            cost,
            boxes,
            optimizer=midpoint_optimizer,
        )
        self.assertEqual(result.components[0].best.assignment.groups, (0, 0))
        self.assertEqual(result.components[0].best.optimization.cost, 1.0)
        self.assertEqual(len(result.components[0].candidates), 2)

    def test_component_exhaustive_rejects_infeasible_sharing(self) -> None:
        regions = (
            BoxRegion(np.array([0.0]), np.array([1.0])),
            BoxRegion(np.array([2.0]), np.array([3.0])),
        )

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            del design
            return float(assignment.number_of_groups)

        result = optimize_component_product_family_exhaustive(
            cost,
            regions,
            optimizer=midpoint_optimizer,
        )
        self.assertTrue(np.isinf(result.candidates[0].optimization.cost))
        self.assertEqual(result.best.assignment.groups, (0, 1))
        self.assertEqual(result.best.optimization.cost, 2.0)

    def test_metaheuristic_is_injected_and_reuses_subproblem_cache(self) -> None:
        regions = (
            BoxRegion(np.array([0.0]), np.array([2.0])),
            BoxRegion(np.array([0.0]), np.array([2.0])),
            BoxRegion(np.array([0.0]), np.array([2.0])),
        )
        calls = {"outer": 0, "inner": 0}

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            del design
            return float(assignment.number_of_groups)

        def optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial_design: NDArray[np.float64],
            lower_bounds: NDArray[np.float64],
            upper_bounds: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        ) -> OptimizationResult:
            calls["inner"] += 1
            return midpoint_optimizer(
                objective,
                initial_design,
                lower_bounds,
                upper_bounds,
                constraint,
            )

        def metaheuristic(
            objective: Callable[[NDArray[np.int64]], float],
            lower_bounds: NDArray[np.int64],
            upper_bounds: NDArray[np.int64],
        ) -> AssignmentMetaheuristicResult:
            calls["outer"] += 1
            np.testing.assert_array_equal(lower_bounds, [0, 0])
            np.testing.assert_array_equal(upper_bounds, [1, 2])
            candidate = np.array([0, 0], dtype=np.int64)
            self.assertEqual(objective(candidate), 1.0)
            self.assertEqual(objective(candidate), 1.0)
            return AssignmentMetaheuristicResult(candidate, "injected")

        result = optimize_component_product_family_metaheuristic(
            cost,
            regions,
            metaheuristic=metaheuristic,
            optimizer=optimizer,
        )
        self.assertEqual(result.candidate.assignment.groups, (0, 0, 0))
        self.assertEqual(result.metaheuristic_output, "injected")
        self.assertEqual(calls, {"outer": 1, "inner": 1})
        self.assertGreaterEqual(result.diagnostics.cache_hits, 2)

    def test_failed_pattern_prunes_superset_without_finder_call(self) -> None:
        cache = SearchCache()
        cache.store_common_design((0, 1), CommonDesignResult(False, None, np.inf, 1))
        regions = tuple(
            BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3)
        )
        finder_calls = 0

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            nonlocal finder_calls
            finder_calls += 1
            return CommonDesignResult(
                True,
                np.array([0.5]),
                -1.0,
                1,
                selected[0].lower_bounds,
                selected[0].upper_bounds,
            )

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            del design, assignment
            return 0.0

        result = optimize_component_product_family_exhaustive(
            cost,
            regions,
            optimizer=midpoint_optimizer,
            assignment_schemes=(AssignmentScheme((0, 0, 0)),),
            common_design_finder=finder,
            cache=cache,
        )
        self.assertTrue(np.isinf(result.best.optimization.cost))
        self.assertEqual(finder_calls, 0)
        self.assertEqual(result.diagnostics.failed_superset_prunes, 1)

    def test_clique_search_backtracks_from_infeasible_triple(self) -> None:
        regions = tuple(
            BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3)
        )

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            if len(selected) == 3:
                return CommonDesignResult(False, None, np.inf, 1)
            return CommonDesignResult(
                True,
                np.array([0.5]),
                -1.0,
                1,
                np.array([0.0]),
                np.array([1.0]),
            )

        result = clique_compatible_groups(regions, common_design_finder=finder)
        self.assertEqual(result.assignment.number_of_groups, 2)
        self.assertEqual(result.assignment.groups, (0, 0, 1))
        self.assertGreaterEqual(result.diagnostics.backtracking_steps, 1)
        self.assertEqual(len(result.designs), 2)


if __name__ == "__main__":
    unittest.main()
