"""Test commonality enumeration and shared component design.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice

import numpy as np
from numpy.typing import NDArray

from designopt.sso import AnalyticalRegion, Box, RegionDefinition
from designopt.sso.family import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CommonDesignResult,
    OptimizationResult,
    SearchCache,
    SearchOutcome,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    box_commonality,
    clique_compatible_groups,
    find_common_design,
    genetic_assignment_metaheuristic,
    group_intervals,
    interval_commonality,
    iter_assignment_schemes,
    iter_binary_vectors,
    iter_commonality_patterns,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    restricted_assignment_schemes,
    score_compatible_groups,
    stirling_numbers,
    validate_component_commonality,
)


@dataclass(frozen=True)
class BoxRegion:
    """Small test region implementing the candidate-region required interface."""

    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]

    def contains(self, designs: NDArray[np.float64]) -> NDArray[np.bool_]:
        return np.all((designs >= self.lower_bounds) & (designs <= self.upper_bounds), axis=1)


def interval_score(
    designs: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
) -> NDArray[np.float64]:
    """Return exact continuous interval membership scores."""

    return np.maximum(feasible_lower - designs[:, 0], designs[:, 0] - feasible_upper)


def analytical_interval_region(
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    feasible_lower: float,
    feasible_upper: float,
    definition_samples: NDArray[np.float64],
) -> AnalyticalRegion:
    """Build one analytical interval with optional retained inside evidence."""

    definition = (
        None
        if definition_samples.shape[0] == 0
        else RegionDefinition(
            definition_samples,
            np.ones(definition_samples.shape[0], dtype=bool),
        )
    )
    return AnalyticalRegion(
        Box(lower_bounds, upper_bounds),
        score_function=interval_score,
        score_parameters=(feasible_lower, feasible_upper),
        definition=definition,
    )


def midpoint_optimizer(
    objective: Callable[[NDArray[np.float64]], float],
    initial_design: NDArray[np.float64],
    lower_bounds: NDArray[np.float64],
    upper_bounds: NDArray[np.float64],
    constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> OptimizationResult:
    """Return the supplied midpoint while exercising the caller-supplied input and result rules."""

    del lower_bounds, upper_bounds
    if constraint is not None and np.any(constraint(initial_design) > 0.0):
        return OptimizationResult(None, np.inf, "infeasible")
    return OptimizationResult(initial_design.copy(), objective(initial_design), "midpoint")


class ProductFamilyTests(unittest.TestCase):
    """Verify combinatorial counts, ordering, geometry, and sharing."""

    def test_stirling_and_bell_numbers(self) -> None:
        """Count partitions by group count and by their total.

        A Stirling count gives partitions into a specified number of nonempty, unlabeled groups.
        Four variants give counts (1, 7, 6, 1), whose sum is the Bell count 15.
        The Bell count for five variants is 52.
        """

        self.assertEqual(stirling_numbers(4), (1, 7, 6, 1))
        self.assertEqual(bell_number(5), 52)
        self.assertEqual(len(all_assignment_schemes(4)), 15)

    def test_lazy_enumerators_match_eager_order_and_support_prefixes(self) -> None:
        """Functions that produce results one at a time preserve exact order without precomputing
        total spaces.
        """

        for order in ("by_groups", "rgs"):
            self.assertEqual(
                tuple(iter_assignment_schemes(5, order=order)),
                all_assignment_schemes(5, order=order),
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

        huge = iter_assignment_schemes(30, maximum_schemes=5)
        prefix = tuple(islice(huge, 5))
        self.assertEqual(len(prefix), 5)
        self.assertEqual(prefix[0].groups, (0,) * 30)
        self.assertEqual(prefix[1].groups, (0,) * 29 + (1,))
        self.assertEqual(len({scheme.groups for scheme in prefix}), 5)
        with self.assertRaisesRegex(OverflowError, "limit"):
            next(huge)

    def test_assignment_stream_returns_calculated_three_variant_partitions(self) -> None:
        """Return all five partitions in the requested restricted growth string (RGS) order.

        RGS labels number groups by their first occurrence, which removes duplicate partitions.
        """

        actual = tuple(scheme.groups for scheme in iter_assignment_schemes(3, order="rgs"))

        self.assertEqual(actual, ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)))

    def test_lazy_enumerators_enforce_stream_and_row_budgets(self) -> None:
        """Iterator budgets fail at the boundary without allocating whole matrices."""

        vectors = iter_binary_vectors(8, 2, maximum_vectors=2)
        self.assertEqual(len(tuple(islice(vectors, 2))), 2)
        with self.assertRaisesRegex(OverflowError, "2-vector limit"):
            next(vectors)
        patterns = iter_commonality_patterns(8, maximum_patterns=2)
        self.assertEqual(len(tuple(islice(patterns, 2))), 2)
        with self.assertRaisesRegex(OverflowError, "2-pattern limit"):
            next(patterns)
        with self.assertRaisesRegex(OverflowError, "row allocation"):
            next(iter_binary_vectors(8, 2, maximum_elements=7))
        with self.assertRaisesRegex(OverflowError, "row allocation"):
            next(iter_commonality_patterns(8, maximum_elements=7))

    def test_lazy_prefixes_respect_restricted_singleton_groups(self) -> None:
        """Partially consumed result sequences and restricted covers retain their requested
        membership.
        """

        width = 8
        for order in ("rgs", "by_groups"):
            scheme = next(iter_assignment_schemes(width, order=order, maximum_schemes=1))
            self.assertEqual(scheme.groups, (0,) * width)
        pattern = next(
            iter_commonality_patterns(
                width,
                sort_by_shared_count=True,
                maximum_patterns=1,
            )
        )
        self.assertEqual(pattern.shape, (width,))
        self.assertTrue(np.all(pattern))
        restricted = restricted_assignment_schemes(
            np.eye(width, dtype=np.bool_),
            order="rgs",
            maximum_schemes=1,
        )
        self.assertEqual(restricted[0].groups, tuple(range(width)))

        allocation_width = 12
        wide_scheme = next(
            iter_assignment_schemes(
                allocation_width,
                order="rgs",
                maximum_schemes=1,
            )
        )
        self.assertEqual(wide_scheme.groups, (0,) * allocation_width)
        wide_pattern = next(
            iter_commonality_patterns(
                allocation_width,
                sort_by_shared_count=True,
                maximum_patterns=1,
            )
        )
        self.assertEqual(wide_pattern.shape, (allocation_width,))

    def test_eager_enumeration_limits_reject_over_budget_requests(self) -> None:
        """Public limits on complete enumeration reject excessive result sets."""

        with self.assertRaisesRegex(OverflowError, "limit"):
            all_assignment_schemes(5, maximum_schemes=10)
        with self.assertRaisesRegex(OverflowError, "limit"):
            all_commonality_patterns(5, maximum_patterns=10)
        with self.assertRaisesRegex(OverflowError, "limit"):
            all_binary_vectors(20, 10, maximum_vectors=100)

        self.assertEqual(len(all_assignment_schemes(4, maximum_schemes=15)), 15)
        with self.assertRaisesRegex(OverflowError, "limit"):
            all_assignment_schemes(4, maximum_schemes=14)
        complete = all_commonality_patterns(4, sort_by_shared_count=False)
        with self.assertRaisesRegex(OverflowError, "limit"):
            restricted_assignment_schemes(complete, maximum_schemes=14)

    def test_public_family_workflows_preflight_automatic_enumeration(self) -> None:
        """Box and component exhaustive programming interfaces reject Bell growth before optimizers
        run.
        """

        optimizer_calls = 0

        def optimizer(*args: object, **kwargs: object) -> OptimizationResult:
            nonlocal optimizer_calls
            optimizer_calls += 1
            raise AssertionError("optimizer called before exhaustive preflight")

        boxes = np.stack((np.zeros((1, 4)), np.ones((1, 4))))
        with self.assertRaisesRegex(OverflowError, "limit"):
            optimize_box_product_family_exhaustive(
                lambda design, assignment: float(np.sum(design) + assignment.number_of_groups),
                boxes,
                optimizer=optimizer,
                maximum_schemes=14,
            )
        regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(4))
        with self.assertRaisesRegex(OverflowError, "limit"):
            optimize_component_product_family_exhaustive(
                lambda design, assignment: float(np.sum(design) + assignment.number_of_groups),
                regions,
                optimizer=optimizer,
                maximum_schemes=14,
            )
        self.assertEqual(optimizer_calls, 0)

    def test_box_commonality_honors_the_public_pattern_limit(self) -> None:
        """Implicit box and interval pattern generation shares the public guard."""

        intervals = np.vstack((np.zeros(3), np.ones(3)))
        with self.assertRaisesRegex(OverflowError, "limit"):
            interval_commonality(intervals, maximum_patterns=6)
        with self.assertRaisesRegex(OverflowError, "limit"):
            box_commonality(intervals[:, None, :], maximum_patterns=6)

    def test_component_commonality_limits_precede_search(self) -> None:
        """Exhaustive component subset workflows reject work before search calls."""

        finder_calls = 0

        def finder(*args: object, **kwargs: object) -> CommonDesignResult:
            nonlocal finder_calls
            finder_calls += 1
            raise AssertionError("common-design search called before subset preflight")

        regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(16))
        with self.assertRaisesRegex(OverflowError, "100-item limit"):
            score_compatible_groups(
                regions,
                common_design_finder=finder,
                maximum_patterns=100,
            )
        with self.assertRaisesRegex(OverflowError, "100-item limit"):
            validate_component_commonality(
                regions,
                common_design_finder=finder,
                maximum_patterns=100,
            )
        self.assertEqual(finder_calls, 0)

    def test_binary_vectors_and_patterns(self) -> None:
        """Enumerate two-of-four choices and shared subsets of three variants.

        Choosing two positions from four gives six binary vectors.
        Three variants have three shared pairs and one shared triple after removing singletons.
        """

        self.assertEqual(all_binary_vectors(4, 2).shape, (6, 4))
        self.assertEqual(all_commonality_patterns(3, exclude_singletons=True).shape, (4, 3))
        vectors = all_binary_vectors(4, 2)
        self.assertEqual(
            {tuple(row) for row in vectors},
            {(1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1)},
        )
        patterns = all_commonality_patterns(3, exclude_singletons=True)
        self.assertEqual(
            {tuple(row) for row in patterns}, {(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)}
        )

    def test_interval_commonality_and_grouping(self) -> None:
        """Share the first two intervals and assign the third interval its own group.

        Their common interval is [0.5, 1.0], from the largest lower and smallest upper bounds.
        The third interval [2.0, 3.0] is disjoint, so at least two groups are necessary.
        """

        intervals = np.array([[0.0, 0.5, 2.0], [1.0, 1.5, 3.0]])
        pattern = np.array([[1, 1, 0], [1, 0, 1]], dtype=bool)
        valid, intersection = interval_commonality(intervals, pattern)
        np.testing.assert_array_equal(valid, [True, False])
        np.testing.assert_allclose(intersection[0], [0.5, 1.0])
        grouping = group_intervals(intervals)
        self.assertEqual(grouping.assignment.number_of_groups, 2)
        self.assertEqual(grouping.assignment.groups, (0, 0, 1))
        np.testing.assert_allclose(grouping.bounds, [[0.5, 2.0], [1.0, 3.0]], atol=1e-12)

    def test_box_commonality_uses_every_component_dimension(self) -> None:
        """Reject sharing when one coordinate has disjoint intervals.

        The first coordinate intersects at [0.5, 1.0], but the second has [0, 1] and [2, 3].
        A common multidimensional design must satisfy every coordinate simultaneously.
        """

        boxes = np.array(
            [
                [[0.0, 0.5], [0.0, 2.0]],
                [[1.0, 1.5], [1.0, 3.0]],
            ]
        )
        result = box_commonality(boxes, ((0, 1),), np.array([[1, 1]], dtype=bool))[0]
        self.assertEqual(result.patterns.shape[0], 0)

    def test_common_design(self) -> None:
        """Find a design in the shared interval [0.5, 1.0].

        Both region memberships hold only between the largest lower and smallest upper bounds.
        The search may return any point in that interval.
        """

        regions = [
            BoxRegion(np.array([0.0]), np.array([1.0])),
            BoxRegion(np.array([0.5]), np.array([1.5])),
        ]
        result = find_common_design(regions)
        self.assertTrue(result.feasible)
        assert result.design is not None
        self.assertTrue(0.5 <= result.design[0] <= 1.0)

    def test_common_design_uses_active_samples_and_can_stop_before_optimization(self) -> None:
        """The pooled minimax search stops at the configured termination threshold."""

        regions = (
            analytical_interval_region(
                np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])
            ),
            analytical_interval_region(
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
        """Supplied functions receive keyword options and start from the best sample."""

        regions = (
            analytical_interval_region(
                np.array([0.0]), np.array([2.0]), 0.0, 1.0, np.array([[0.75]])
            ),
            analytical_interval_region(
                np.array([0.0]), np.array([2.0]), 0.5, 1.5, np.empty((0, 1))
            ),
        )
        observed_markers: set[int] = set()

        def optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial_design: NDArray[np.float64],
            lower_bounds: NDArray[np.float64],
            upper_bounds: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
            *,
            marker: int,
        ) -> OptimizationResult:
            observed_markers.add(marker)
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
        self.assertEqual(observed_markers, {17})
        np.testing.assert_allclose(result.design, [0.75], atol=1e-12)

    def test_common_design_retains_existing_samples_when_score_optimization_is_disabled(
        self,
    ) -> None:
        """Disabling score search retains the best infeasible existing sample."""

        regions = (
            analytical_interval_region(
                np.array([0.0]), np.array([3.0]), 0.0, 0.5, np.array([[0.25]])
            ),
            analytical_interval_region(
                np.array([0.0]), np.array([3.0]), 2.5, 3.0, np.empty((0, 1))
            ),
        )
        result = find_common_design(regions, check_score_optimization=False)
        self.assertFalse(result.feasible)
        np.testing.assert_allclose(result.design, [0.25])


class ProductFamilyOptimizationTests(unittest.TestCase):
    """Verify exhaustive optimality, caller-supplied functions, pruning, reuse, and fallback."""

    def test_box_exhaustive_selects_global_assignment_optimum(self) -> None:
        """The shared design at one has zero quadratic cost and pays one group penalty.

        The separate assignment pays two group penalties. The supplied midpoint solver reaches
        the analytic optimum for both bounded subproblems in this fixture.
        """
        boxes = np.array([[[0.0, 0.0]], [[2.0, 2.0]]])

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            return float(np.sum((design - 1.0) ** 2) + assignment.number_of_groups)

        result = optimize_box_product_family_exhaustive(
            cost,
            boxes,
            optimizer=midpoint_optimizer,
        )
        self.assertEqual(result.components[0].best.assignment.groups, (0, 0))
        self.assertAlmostEqual(result.components[0].best.optimization.cost, 1.0, delta=1e-12)
        self.assertEqual(len(result.components[0].candidates), 2)

    def test_component_exhaustive_rejects_infeasible_sharing(self) -> None:
        """Disjoint intervals cannot share a design, so two separate groups cost two.

        An empty common interval certifies that the shared assignment is infeasible.
        """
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
        self.assertAlmostEqual(result.best.optimization.cost, 2.0, delta=1e-12)

    def test_component_exhaustive_accepts_precomputed_bounds_and_initial_designs(self) -> None:
        """Prepared subproblem inputs bypass commonality discovery."""

        regions = (
            BoxRegion(np.array([0.0]), np.array([1.0])),
            BoxRegion(np.array([0.5]), np.array([1.5])),
        )
        schemes = (AssignmentScheme((0, 0)), AssignmentScheme((0, 1)))
        starts = (np.array([0.75]), np.array([0.25, 1.25]))
        result = optimize_component_product_family_exhaustive(
            lambda design, assignment: float(np.sum(design) + 10 * assignment.number_of_groups),
            regions,
            optimizer=midpoint_optimizer,
            assignment_schemes=schemes,
            assignment_bounds=(
                (np.array([0.5]), np.array([1.0])),
                (np.array([0.0, 0.5]), np.array([1.0, 1.5])),
            ),
            initial_designs=starts,
            use_variant_score=False,
        )
        np.testing.assert_allclose(result.candidates[0].optimization.design, starts[0])
        np.testing.assert_allclose(result.candidates[1].optimization.design, starts[1])
        self.assertAlmostEqual(result.candidates[0].optimization.cost, 10.75, delta=1e-12)
        self.assertAlmostEqual(result.candidates[1].optimization.cost, 21.5, delta=1e-12)

    def test_metaheuristic_is_injected_and_reuses_subproblem_cache(self) -> None:
        """Repeated compatible public calls retain the feasible assignment and true cost."""
        regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))
        cache = SearchCache()
        allow_optimization = True

        def cached_optimizer(*args: object, **kwargs: object) -> OptimizationResult:
            """Fail if a repeated public call recomputes cached subproblem work."""
            if not allow_optimization:
                raise AssertionError("cached subproblem was optimized again")
            return midpoint_optimizer(*args, **kwargs)

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            return float(assignment.number_of_groups + np.sum((design - 1.0) ** 2))

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            return CommonDesignResult(True, np.array([1.0]), -1.0, 1)

        def metaheuristic(
            objective: Callable[[NDArray[np.int64]], float],
            lower_bounds: NDArray[np.int64],
            upper_bounds: NDArray[np.int64],
        ) -> AssignmentMetaheuristicResult:
            np.testing.assert_array_equal(lower_bounds, [0, 0])
            np.testing.assert_array_equal(upper_bounds, [1, 2])
            candidate = np.array([0, 0], dtype=np.int64)
            self.assertAlmostEqual(objective(candidate), 1.0)
            return AssignmentMetaheuristicResult(candidate, "injected")

        for _ in range(2):
            result = optimize_component_product_family_metaheuristic(
                cost,
                regions,
                metaheuristic=metaheuristic,
                optimizer=cached_optimizer,
                common_design_finder=finder,
                cache=cache,
            )
            self.assertEqual(result.candidate.assignment.groups, (0, 0, 0))
            self.assertEqual(result.metaheuristic_output, "injected")
            np.testing.assert_allclose(result.candidate.optimization.design, [1.0], atol=1e-12)
            self.assertAlmostEqual(result.candidate.optimization.cost, 1.0)
            for region in regions:
                self.assertTrue(region.contains(result.candidate.optimization.design[None, :])[0])
            allow_optimization = False

    def test_native_assignment_ga_is_default_and_returns_complete_trace(self) -> None:
        """The public nested workflow works without a caller-supplied outer solver."""

        regions = tuple(BoxRegion(np.array([0.0]), np.array([2.0])) for _ in range(3))

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            lower = np.max(np.vstack([region.lower_bounds for region in selected]), axis=0)
            upper = np.min(np.vstack([region.upper_bounds for region in selected]), axis=0)
            return CommonDesignResult(
                True,
                (lower + upper) / 2.0,
                -1.0,
                1,
                lower,
                upper,
            )

        result = optimize_component_product_family_metaheuristic(
            lambda design, assignment: float(
                assignment.number_of_groups + np.sum((design - 1.0) ** 2)
            ),
            regions,
            metaheuristic_options=AssignmentGeneticOptions(
                population_size=6,
                generations=4,
            ),
            optimizer=midpoint_optimizer,
            common_design_finder=finder,
            rng=np.random.default_rng(13),
        )
        self.assertEqual(result.candidate.assignment.groups, (0, 0, 0))
        self.assertAlmostEqual(result.candidate.optimization.cost, 1.0, delta=1e-12)
        self.assertIsInstance(result.metaheuristic_output, AssignmentGeneticOutput)
        output = result.metaheuristic_output
        assert isinstance(output, AssignmentGeneticOutput)
        self.assertEqual(output.generations, 4)
        self.assertGreater(output.evaluations, 0)
        np.testing.assert_allclose(output.best_cost_history, 1.0, atol=1e-12)
        self.assertEqual(output.best_cost_history.shape, (5,))
        self.assertEqual(output.final_population.shape, (6, 2))
        self.assertEqual(output.termination_reason, "maximum-generations")

    def test_native_assignment_ga_handles_fixed_single_variant(self) -> None:
        """The empty reduced assignment is evaluated exactly once."""

        result = genetic_assignment_metaheuristic(
            lambda values: float(values.size + 7),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
        np.testing.assert_array_equal(result.assignment_values, [])
        output = result.output
        assert isinstance(output, AssignmentGeneticOutput)
        self.assertEqual(output.evaluations, 1)
        self.assertEqual(output.generations, 0)
        self.assertEqual(output.termination_reason, "fixed-assignment")
        self.assertAlmostEqual(output.best_cost, 7.0)
        np.testing.assert_allclose(output.best_cost_history, [7.0], atol=1e-12)

    def test_native_assignment_ga_reports_observed_objective_work(self) -> None:
        """The public evaluation count equals work performed by the caller-supplied objective."""
        observed = 0

        def objective(values: NDArray[np.int64]) -> float:
            """Count completed scalar objective requests without replaying genetic draws."""
            nonlocal observed
            observed += 1
            return float(np.sum(values**2))

        result = genetic_assignment_metaheuristic(
            objective,
            np.array([0, 0]),
            np.array([1, 2]),
            options=AssignmentGeneticOptions(population_size=4, generations=3),
            rng=np.random.default_rng(21),
        )
        output = result.output
        assert isinstance(output, AssignmentGeneticOutput)
        self.assertGreater(observed, 0)
        self.assertEqual(output.evaluations, observed)
        self.assertTrue(np.all(np.diff(output.best_cost_history) <= 1e-12))

    def test_metaheuristic_forwards_all_solver_options_and_separate_caches(self) -> None:
        """Outer, commonality, cost, and constraint options remain independent."""

        regions = (
            analytical_interval_region(
                np.array([0.0]), np.array([3.0]), 0.0, 1.0, np.empty((0, 1))
            ),
            analytical_interval_region(
                np.array([0.0]), np.array([3.0]), 0.5, 1.5, np.empty((0, 1))
            ),
            analytical_interval_region(
                np.array([0.0]), np.array([3.0]), 2.0, 3.0, np.empty((0, 1))
            ),
        )
        observed: dict[str, set[int]] = {"outer": set(), "commonality": set(), "cost": set()}

        def outer(
            objective: Callable[[NDArray[np.int64]], float],
            lower: NDArray[np.int64],
            upper: NDArray[np.int64],
            *,
            marker: int,
        ) -> AssignmentMetaheuristicResult:
            observed["outer"].add(marker)
            np.testing.assert_array_equal(lower, [0, 0])
            np.testing.assert_array_equal(upper, [1, 2])
            candidate = np.array([0, 1], dtype=np.int64)
            objective(candidate)
            return AssignmentMetaheuristicResult(candidate, {"marker": marker})

        def commonality_optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial: NDArray[np.float64],
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
            *,
            marker: int,
        ) -> OptimizationResult:
            observed["commonality"].add(marker)
            candidates = np.array([[0.75], [2.5]])
            candidates = candidates[np.all((candidates >= lower) & (candidates <= upper), axis=1)]
            candidate_costs = np.asarray(
                [objective(candidate) for candidate in candidates],
                dtype=np.float64,
            )
            design = candidates[int(np.argmin(candidate_costs))]
            assert constraint is not None
            self.assertTrue(np.all(constraint(design) <= 0.0))
            return OptimizationResult(design, objective(design), initial.copy())

        def cost_optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial: NDArray[np.float64],
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
            *,
            token: int,
        ) -> OptimizationResult:
            del lower, upper
            observed["cost"].add(token)
            assert constraint is not None
            self.assertTrue(np.all(constraint(initial) <= 0.0))
            return OptimizationResult(initial, objective(initial), {"token": token})

        subproblems: dict[tuple[int, ...], OptimizationResult] = {}
        commonality: dict[tuple[int, ...], CommonDesignResult] = {}
        result = optimize_component_product_family_metaheuristic(
            lambda design, assignment: float(10 * assignment.number_of_groups + np.sum(design)),
            regions,
            metaheuristic=outer,
            metaheuristic_options={"marker": 9},
            optimizer=cost_optimizer,
            optimizer_options={"token": 42},
            commonality_optimizer=commonality_optimizer,
            commonality_optimizer_options={"marker": 31},
            constraint_function=lambda design, *, limit: design - limit,
            constraint_options={"limit": 3.0},
            use_variant_score=False,
            subproblem_optimization_cache=subproblems,
            partial_commonality_pattern_cache=commonality,
        )
        self.assertEqual(result.candidate.assignment.groups, (0, 0, 1))
        self.assertEqual(result.metaheuristic_output, {"marker": 9})
        self.assertEqual(observed, {"outer": {9}, "commonality": {31}, "cost": {42}})
        np.testing.assert_allclose(result.candidate.optimization.design, [0.75, 2.5], atol=1e-12)
        self.assertAlmostEqual(result.candidate.optimization.cost, 23.25)
        for index, region in enumerate(regions):
            group = result.candidate.assignment.groups[index]
            point = result.candidate.optimization.design[group : group + 1][None, :]
            self.assertTrue(region.classify(point).is_inside[0])
        self.assertAlmostEqual(subproblems[(0, 0, 1)].cost, 23.25)

    def test_box_optimizer_forwards_optimizer_and_constraint_options(self) -> None:
        """Box exhaustive optimization expands both configured function option mappings."""

        observed_tokens: set[int] = set()

        def optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial: NDArray[np.float64],
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
            *,
            token: int,
        ) -> OptimizationResult:
            del lower, upper
            assert constraint is not None
            violation = float(constraint(initial)[0])
            observed_tokens.add(token)
            self.assertAlmostEqual(violation, -0.5)
            return OptimizationResult(initial, objective(initial), token)

        result = optimize_box_product_family_exhaustive(
            lambda design, assignment: float(design.sum() + assignment.number_of_groups),
            np.array([[[0.0, 0.0]], [[1.0, 1.0]]]),
            optimizer=optimizer,
            optimizer_options={"token": 17},
            constraint_function=lambda design, *, limit: design - limit,
            constraint_options={"limit": 1.0},
        )
        self.assertEqual(observed_tokens, {17})
        best = result.best_by_component[0].optimization
        self.assertEqual(best.output, 17)
        np.testing.assert_allclose(best.design, [0.5], atol=1e-12)
        self.assertAlmostEqual(best.cost, 1.5)

    def test_box_exhaustive_accepts_precomputed_assignment_bounds(self) -> None:
        """Prepared box bounds supply the exhaustive solver's group-specific domains."""

        def optimizer(
            objective: Callable[[NDArray[np.float64]], float],
            initial: NDArray[np.float64],
            lower: NDArray[np.float64],
            upper: NDArray[np.float64],
            constraint: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
            *,
            sentinel: int,
        ) -> OptimizationResult:
            del lower, upper
            violation = np.empty(0, dtype=np.float64) if constraint is None else constraint(initial)
            return OptimizationResult(
                initial, objective(initial), {"sentinel": sentinel, "constraint": violation}
            )

        schemes = (AssignmentScheme((0, 0)), AssignmentScheme((0, 1)))
        result = optimize_box_product_family_exhaustive(
            lambda design, assignment: float(
                np.sum(design) + 10 * assignment.number_of_groups + assignment.groups[1]
            ),
            np.array([[[0.0, 0.0]], [[12.0, 12.0]]]),
            optimizer=optimizer,
            optimizer_options={"sentinel": 7},
            assignment_schemes_by_component=(schemes,),
            assignment_bounds_by_component=(
                (
                    (np.array([0.0]), np.array([2.0])),
                    (np.array([0.0, 10.0]), np.array([2.0, 12.0])),
                ),
            ),
            constraint_function=lambda design, *, offset: design - offset,
            constraint_options={"offset": 5.0},
        )
        candidates = {
            candidate.assignment.groups: candidate.optimization
            for candidate in result.components[0].candidates
        }
        feasible = candidates[(0, 0)]
        np.testing.assert_allclose(feasible.design, [1.0], atol=1e-12)
        self.assertAlmostEqual(feasible.cost, 11.0)
        self.assertEqual(feasible.output["sentinel"], 7)
        residuals = feasible.output["constraint"]
        self.assertTrue(np.all(residuals <= 0.0))
        self.assertAlmostEqual(float(np.min(residuals)), -4.0)
        unavailable = candidates[(0, 1)]
        self.assertIsNone(unavailable.design)
        self.assertTrue(np.isposinf(unavailable.cost))
        self.assertEqual(unavailable.output["sentinel"], 7)
        residuals = unavailable.output["constraint"]
        self.assertAlmostEqual(float(np.min(residuals)), -4.0)
        self.assertAlmostEqual(float(np.max(residuals)), 6.0)

    def test_failed_pattern_invalidates_shared_superset(self) -> None:
        """A certified empty intersection makes each containing group infeasible."""

        cache = SearchCache()
        cache.store_common_design(
            (0, 1),
            CommonDesignResult(
                False,
                None,
                np.inf,
                1,
                outcome=SearchOutcome.CERTIFIED_INFEASIBLE,
                certificate="test-proof",
            ),
        )
        regions = (
            BoxRegion(np.array([0.0]), np.array([1.0])),
            BoxRegion(np.array([2.0]), np.array([3.0])),
            BoxRegion(np.array([0.0]), np.array([3.0])),
        )

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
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
        with self.assertRaisesRegex(ValueError, "feasible"):
            _ = result.best
        self.assertIsNone(result.candidates[0].optimization.design)
        self.assertTrue(np.isposinf(result.candidates[0].optimization.cost))
        self.assertTrue(cache.is_failed_superset((0, 1, 2)))

    def test_search_miss_is_retried_and_can_become_feasible(self) -> None:
        """A bounded miss is neither cached nor promoted to an infeasibility proof."""

        cache = SearchCache()
        regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(2))
        available = False

        def finder(selected: Sequence[BoxRegion]) -> CommonDesignResult:
            if not available:
                return CommonDesignResult(
                    False,
                    None,
                    np.inf,
                    1,
                    outcome=SearchOutcome.SEARCH_MISS,
                    reason="test-budget-exhausted",
                    budget=1,
                )
            return CommonDesignResult(
                True,
                np.array([0.5]),
                -1.0,
                2,
                selected[0].lower_bounds,
                selected[0].upper_bounds,
                budget=2,
            )

        def cost(design: NDArray[np.float64], assignment: AssignmentScheme) -> float:
            del assignment
            return float(np.sum(design**2))

        kwargs = {
            "optimizer": midpoint_optimizer,
            "assignment_schemes": (AssignmentScheme((0, 0)),),
            "common_design_finder": finder,
            "cache": cache,
        }
        first = optimize_component_product_family_exhaustive(cost, regions, **kwargs)
        available = True
        second = optimize_component_product_family_exhaustive(cost, regions, **kwargs)

        with self.assertRaisesRegex(ValueError, "feasible"):
            _ = first.best
        np.testing.assert_allclose(second.best.optimization.design, [0.5], atol=1e-12)
        self.assertAlmostEqual(second.best.optimization.cost, 0.25)
        self.assertFalse(cache.is_failed_superset((0, 1)))

    def test_clique_search_falls_back_after_unresolved_triple_search(self) -> None:
        """Use two groups when the supplied finder misses the overlapping triple.

        All three intervals share [0, 1], so geometry does not prove the triple infeasible.
        The injected finder deliberately returns an unresolved search miss for that triple.
        """

        regions = tuple(BoxRegion(np.array([0.0]), np.array([1.0])) for _ in range(3))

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
        self.assertEqual(len(result.designs), 2)


if __name__ == "__main__":
    unittest.main()
