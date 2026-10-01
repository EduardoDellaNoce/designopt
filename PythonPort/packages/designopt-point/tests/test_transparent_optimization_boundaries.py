"""Behavior regressions for edge cases of point optimization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.point import (
    BacktrackingOptions,
    BayesianOptions,
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    GoldenSectionOptions,
    ModifiedNewtonOptions,
    NonlinearConstraints,
    ObjectiveEvaluator,
    ObjectiveLogger,
    OptimizationProblem,
    OptimizationStatus,
    ParticleSwarmOptions,
    SamplingOptions,
    SlpOptions,
    backtracking_search,
    bayesian_optimization,
    bfgs_hessian_update,
    differential_evolution,
    fletcher_reeves_coefficient,
    golden_section_search,
    modified_newton,
    optimization_genetic_algorithm_wrapper,
    particle_swarm,
    plot_objective_value_progress_2d,
    plot_objective_value_progress_nd,
    sampling_optimization,
    sequential_linear_programming,
    solve,
)


class SamplingAndBayesianBehaviorTests(unittest.TestCase):
    """Cover the sampling and Bayesian optimization contracts."""

    def test_sampling_feasibility_fallback_threshold_and_validation(self) -> None:
        """Sampling prefers feasibility, falls back cleanly, and validates budgets."""

        feasible_problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.0]),
            np.array([0.0]),
            np.array([3.0]),
            constraints=NonlinearConstraints(inequality=lambda points: 1.0 - points[:, [0]]),
        )
        feasible = sampling_optimization(
            feasible_problem,
            options=SamplingOptions(
                points=np.array([[0.0], [1.0], [2.0], [3.0]]),
                objective_threshold=1.1,
                batch_size=2,
            ),
        )
        assert_allclose(feasible.point, np.array([1.0]))
        self.assertEqual(feasible.evaluated_points.shape, (2, 1))
        self.assertEqual(feasible.status, OptimizationStatus.OBJECTIVE_THRESHOLD)

        impossible = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([2.0]),
            np.array([0.0]),
            np.array([2.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: np.ones((points.shape[0], 1))
            ),
        )
        fallback = sampling_optimization(
            impossible,
            options=SamplingOptions(points=np.array([[2.0], [0.0], [1.0]])),
        )
        assert_allclose(fallback.point, np.array([0.0]))
        self.assertEqual(fallback.status, OptimizationStatus.INFEASIBLE)
        for invalid in (
            lambda: SamplingOptions(max_evaluations=0),
            lambda: SamplingOptions(max_evaluations=1.5),
            lambda: SamplingOptions(batch_size=0),
            lambda: SamplingOptions(batch_size=1.5),
        ):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                invalid()

    def test_explicit_sampling_points_are_evaluated_without_projection(self) -> None:
        """Explicit sweep mode evaluates continuous points without projection."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 2.0) ** 2,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
        )
        result = sampling_optimization(
            problem,
            options=SamplingOptions(points=np.array([[2.0], [0.0]]), outside_points="sweep"),
        )
        assert_allclose(result.evaluated_points[:, 0], [2.0, 0.0])
        assert_allclose(result.point, [2.0])
        self.assertEqual(result.objective_value, 0.0)

    def test_bayesian_zero_iterations_callbacks_updates_and_infeasible_fallback(self) -> None:
        """Bayesian callbacks retain phases and constrained fallback semantics."""

        phases: list[str] = []
        updates: list[tuple[float, float, int]] = []

        def sampler(
            _bounds: object,
            count: int,
            _generator: object,
            phase: str,
        ) -> np.ndarray:
            phases.append(phase)
            return np.linspace(-0.5, 0.5, count).reshape(-1, 1)

        def acquisition_optimizer(
            _objective: object,
            start: np.ndarray,
            _bounds: object,
            _constraints: object,
        ) -> np.ndarray:
            return start

        def exploration_update(initial: float, current: float, iteration: int) -> float:
            updates.append((initial, current, iteration))
            return current / 2.0

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.0]),
            np.array([-1.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                combined=lambda points: (
                    np.ones((points.shape[0], 1)),
                    np.zeros((points.shape[0], 1)),
                )
            ),
        )
        result = bayesian_optimization(
            problem,
            options=BayesianOptions(
                max_iterations=2,
                initial_evaluations=2,
                trial_batch_size=2,
                evaluate_from_batch=1,
                allow_repeated_evaluations=True,
                generator=default_rng(12),
            ),
            sampling_function=sampler,
            acquisition_optimizer=acquisition_optimizer,
            exploration_update=exploration_update,
        )
        self.assertTrue({"initial", "trial"}.issubset(phases))
        assert_allclose([record.exploration for record in result.history], [0.2, 0.1], atol=1e-9)
        self.assertEqual(result.status, OptimizationStatus.INFEASIBLE)
        self.assertEqual(result.n_iterations, 2)

        no_iterations = bayesian_optimization(
            OptimizationProblem.from_bounds(
                lambda points: points[:, 0] ** 2,
                np.array([0.0]),
                np.array([-1.0]),
                np.array([1.0]),
            ),
            options=BayesianOptions(
                max_iterations=0,
                initial_evaluations=1,
                trial_batch_size=1,
            ),
        )
        self.assertEqual(no_iterations.history, ())
        self.assertEqual(no_iterations.n_iterations, 0)


class LocalAndPopulationBehaviorTests(unittest.TestCase):
    """Exercise edge policies in local and population solvers."""

    def test_evaluation_empty_batch_derivative_helpers_and_logger_reset(self) -> None:
        """Portable evaluator and helper edge contracts remain explicit and side-effect free."""

        problem = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([0.0, 0.0]),
            -np.ones(2),
            np.ones(2),
        )
        values, records = ObjectiveEvaluator(problem).evaluate(np.empty((0, 2)))
        self.assertEqual(values.shape, (0,))
        self.assertEqual(records, ())
        self.assertAlmostEqual(
            fletcher_reeves_coefficient(np.array([2.0, 0.0]), np.array([1.0, 0.0])),
            4.0,
        )
        self.assertEqual(fletcher_reeves_coefficient(np.ones(2), np.zeros(2)), 0.0)
        original = np.eye(2)
        unchanged, accepted = bfgs_hessian_update(
            original,
            np.array([1.0, 0.0]),
            np.array([-1.0, 0.0]),
        )
        self.assertFalse(accepted)
        assert_allclose(unchanged, original)

        logger = ObjectiveLogger(problem.objective)
        logger(np.array([[0.0, 0.0], [1.0, 1.0]]))
        self.assertEqual(logger.history.samples.shape, (2, 2))
        logger.reset()
        self.assertEqual(logger.history.inputs, ())

    def test_modified_newton_fallback_normalization_bounds_and_shape_validation(self) -> None:
        """Indefinite Hessians fall back safely and normalized steps stay bounded."""

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.75]),
            np.array([0.0]),
            np.array([1.0]),
        )
        fallback = modified_newton(
            problem,
            options=ModifiedNewtonOptions(max_iterations=1, normalize_direction=True),
            hessian_function=lambda _objective, point: -np.eye(point.size),
        )
        self.assertTrue(fallback.history[0].used_gradient_fallback)
        self.assertAlmostEqual(
            np.linalg.norm(fallback.history[0].search_direction),
            1.0,
        )
        self.assertTrue(bool(problem.bounds.contains(fallback.point)[0]))

        stationary = modified_newton(
            OptimizationProblem.from_bounds(
                lambda points: points[:, 0] ** 2,
                np.array([0.0]),
                np.array([-1.0]),
                np.array([1.0]),
            ),
            options=ModifiedNewtonOptions(max_iterations=1, normalize_direction=True),
        )
        self.assertTrue(np.all(np.isfinite(stationary.history[0].search_direction)))
        with self.assertRaisesRegex(ValueError, "hessian_function"):
            modified_newton(
                problem,
                options=ModifiedNewtonOptions(max_iterations=1),
                hessian_function=lambda _objective, _point: np.eye(2),
            )

    def test_line_search_zero_length_non_descent_and_option_validation(self) -> None:
        """Line searches preserve zero steps and reject invalid control domains."""

        def objective(point: np.ndarray) -> float:
            return float((point[0] - 1.0) ** 2)

        zero = golden_section_search(objective, np.array([0.0]), np.array([1.0]), 0.0)
        self.assertEqual(zero.step_size, 0.0)
        self.assertEqual(zero.iterations[0].search_type, "zero_length")
        rejected = backtracking_search(
            objective,
            np.array([0.0]),
            np.array([-1.0]),
            1.0,
            gradient=np.array([-2.0]),
        )
        self.assertEqual(rejected.step_size, 0.0)
        self.assertFalse(rejected.converged)
        for invalid in (
            lambda: GoldenSectionOptions(max_iterations=0),
            lambda: GoldenSectionOptions(tolerance=0.0),
            lambda: BacktrackingOptions(sufficient_decrease_fraction=1.0),
            lambda: BacktrackingOptions(step_contraction_factor=0.0),
        ):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                invalid()

    def test_de_zero_crossover_skips_trial_evaluation_and_reproduces_trace(self) -> None:
        """Zero crossover avoids empty evaluations and explicit generators reproduce runs."""

        calls: list[int] = []

        def objective(points: np.ndarray) -> np.ndarray:
            calls.append(points.shape[0])
            return np.sum(points**2, axis=1)

        problem = OptimizationProblem.from_bounds(
            objective,
            np.array([0.0, 0.0]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
        first = differential_evolution(
            problem,
            options=DifferentialEvolutionOptions(
                max_iterations=1,
                population_size=4,
                crossover_probability=0.0,
                generator=default_rng(31),
            ),
        )
        self.assertTrue(calls)
        self.assertTrue(all(count > 0 for count in calls))
        self.assertEqual(sum(calls), 4)
        self.assertEqual(first.counts.objective, sum(calls))
        second = differential_evolution(
            problem,
            options=DifferentialEvolutionOptions(
                max_iterations=1,
                population_size=4,
                crossover_probability=0.0,
                generator=default_rng(31),
            ),
        )
        assert_allclose(first.final_population, second.final_population)

    def test_particle_swarm_velocity_shapes_are_applied_and_validated(self) -> None:
        """Scalar, vector, and two-row velocity policies remain supported."""

        for value in (
            0.2,
            np.array([0.2, 0.3]),
            np.array([[-0.1, -0.2], [0.3, 0.4]]),
        ):
            options = ParticleSwarmOptions(
                max_iterations=1,
                population_size=4,
                velocity_bounds=value,
                generator=default_rng(41),
            )
            problem = OptimizationProblem.from_bounds(
                lambda points: np.sum(points**2, axis=1),
                np.array([[0.8, 0.7], [0.5, 0.4], [-0.5, -0.4], [-0.8, -0.7]]),
                np.full(2, -2.0),
                np.full(2, 2.0),
            )
            result = particle_swarm(problem, options=options)
            lower = -np.asarray(value) if np.asarray(value).ndim < 2 else np.asarray(value)[0]
            upper = np.asarray(value) if np.asarray(value).ndim < 2 else np.asarray(value)[1]
            for record in result.history:
                self.assertTrue(np.all(record.velocities >= lower - 1e-12))
                self.assertTrue(np.all(record.velocities <= upper + 1e-12))
        with self.assertRaises(ValueError):
            ParticleSwarmOptions(velocity_bounds=np.array([[1.0, 0.0], [0.0, -1.0]]))

    def test_genetic_algorithm_wrapper_integer_keyword_projects_every_population(self) -> None:
        """The wrapper's integer-variable option reaches the native GA problem model."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2,
            np.array([0.2, 0.1]),
            np.array([0.0, -1.0]),
            np.array([4.0, 1.0]),
        )
        result = optimization_genetic_algorithm_wrapper(
            problem,
            integer_variables=np.array([0]),
            find_feasible_initial_point=False,
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=4,
                generator=default_rng(45),
            ),
        )
        self.assertTrue(
            np.all(result.final_population[:, 0] == np.rint(result.final_population[:, 0]))
        )


class WrapperConstraintAndPlotBehaviorTests(unittest.TestCase):
    """Cover portable wrapper, constrained-status, and plotting contracts."""

    def setUp(self) -> None:
        """Close figures created by each plotting test."""

        existing_figures = set(plt.get_fignums())
        self.addCleanup(
            lambda: tuple(plt.close(number) for number in set(plt.get_fignums()) - existing_figures)
        )

    def test_custom_solver_auto_style_and_unconstrained_constraint_guard(self) -> None:
        """Automatic dispatch forwards constraints and never silently drops them."""

        observed: list[object] = []
        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
        )

        def constrained_solver(
            _objective: object,
            _initial: object,
            _lower: object,
            _upper: object,
            constraints: object,
        ) -> object:
            observed.append(constraints)
            return sampling_optimization(
                problem,
                options=SamplingOptions(points=np.array([[0.0], [1.0]])),
            )

        result = solve(problem, constrained_solver, call_style="auto")
        self.assertIsNotNone(observed[0])
        assert_allclose(result.point, np.array([0.0]))
        with self.assertRaisesRegex(ValueError, "cannot discard"):
            solve(problem, constrained_solver, call_style="unconstrained")

    def test_slp_impossible_problem_reports_no_feasible_step(self) -> None:
        """An impossible linearized subproblem reports a stable normalized status."""

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: np.ones((points.shape[0], 1))
            ),
        )
        result = sequential_linear_programming(
            problem,
            options=SlpOptions(
                max_iterations=1,
                max_feasibility_retries=2,
                line_search=False,
            ),
        )
        self.assertEqual(result.status, OptimizationStatus.NO_FEASIBLE_STEP)
        self.assertFalse(result.success)

    def test_objective_progress_builds_pairwise_axes_without_contours(self) -> None:
        """Three-dimensional results create every pair plus objective history."""

        problem = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([0.5, -0.5, 0.25]),
            -np.ones(3),
            np.ones(3),
        )
        result = differential_evolution(
            problem,
            options=DifferentialEvolutionOptions(
                max_iterations=1,
                population_size=4,
                generator=default_rng(51),
            ),
        )
        plotted = plot_objective_value_progress_nd(
            result,
            show_contour=False,
            include_legend=False,
        )
        self.assertEqual(len(plotted.axes), 4)
        for axis in plotted.axes[:-1]:
            self.assertGreaterEqual(len(axis.collections), 2)
        two_dimensional = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([0.5, -0.5]),
            -np.ones(2),
            np.ones(2),
        )
        two_result = differential_evolution(
            two_dimensional,
            options=DifferentialEvolutionOptions(
                max_iterations=1,
                population_size=4,
                generator=default_rng(52),
            ),
        )
        two_plot = plot_objective_value_progress_2d(two_result, show_contour=False)
        self.assertEqual(len(two_plot.axes), 2)


if __name__ == "__main__":
    unittest.main()
