"""Behavioral tests spanning the transparent optimization solver families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.point import (
    ActiveSetOptions,
    BayesianOptions,
    Bounds,
    DifferentialEvolutionOptions,
    GaussianProcess,
    GeneticAlgorithmOptions,
    LinearProgram,
    LocalOptions,
    MmaOptions,
    ModifiedNewtonOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationResult,
    OptimizationStatus,
    ParticleSwarmOptions,
    PenaltyOptions,
    QuadraticProgram,
    SamplingOptions,
    SimplexOptions,
    SlpOptions,
    SqpOptions,
    bayesian_optimization,
    conjugate_gradient,
    differential_evolution,
    genetic_algorithm,
    method_of_moving_asymptotes,
    modified_newton,
    particle_swarm,
    penalty_barrier,
    plot_bayesian,
    plot_gradients,
    plot_line_search,
    plot_population,
    plot_results,
    quasi_newton,
    relative_move_limits,
    sampling_optimization,
    scipy_differential_evolution,
    scipy_minimize,
    sequential_linear_programming,
    sequential_quadratic_programming,
    simplex,
    solve_linear_program,
    solve_quadratic_program,
    steepest_descent,
)
from designopt.point.methods.differential_evolution import DifferentialEvolutionIteration
from designopt.point.methods.genetic_algorithm import GeneticIteration
from designopt.point.methods.particle_swarm import ParticleSwarmIteration
from designopt.point.methods.simplex import SimplexIteration
from designopt.point.results import IterationRecord


def _quadratic_problem(initial: object = np.array([[-1.5, 1.5]])) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl."""

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def _constrained_problem() -> OptimizationProblem:
    """Return a one-dimensional problem with optimum at the active boundary x=1."""

    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=np.array([0.25]),
        lower=np.array([0.0]),
        upper=np.array([3.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 1.0),
        name="active_boundary",
    )


class LocalOptimizationTests(unittest.TestCase):
    """Exercise each transparent local derivative-based optimizer."""

    def test_all_local_methods_improve_and_return_typed_traces(self) -> None:
        """Every local method lowers the same bounded quadratic objective."""

        cases: tuple[tuple[Callable[..., OptimizationResult], object], ...] = (
            (steepest_descent, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
            (conjugate_gradient, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
            (quasi_newton, LocalOptions(max_iterations=8, objective_tolerance=1e-8)),
            (modified_newton, ModifiedNewtonOptions(max_iterations=8, objective_tolerance=1e-8)),
        )
        for optimizer, options in cases:
            with self.subTest(optimizer=optimizer.__name__):
                result = optimizer(_quadratic_problem(), options=options)
                self.assertLess(result.objective_value, result.initial_objective_value)
                self.assertGreater(result.n_iterations, 0)
                self.assertEqual(result.point_history.shape[0], result.n_iterations + 1)
                self.assertTrue(result.problem.bounds.contains(result.point)[0])
                self.assertGreater(result.counts.objective, result.n_iterations)


class PopulationOptimizationTests(unittest.TestCase):
    """Exercise stochastic methods with explicit deterministic generators."""

    def test_genetic_algorithm_regression_keeps_mutable_evaluation_records(self) -> None:
        """Replacing survivors must not attempt assignment into an evaluator tuple."""

        result = genetic_algorithm(
            _quadratic_problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=2,
                population_size=6,
                generator=default_rng(10),
            ),
        )
        self.assertEqual(result.n_iterations, 2)
        self.assertEqual(result.final_population.shape, (6, 2))
        self.assertTrue(np.all(result.problem.bounds.contains(result.final_population)))
        iteration = result.history[0]
        self.assertIsInstance(iteration, GeneticIteration)
        if isinstance(iteration, GeneticIteration):
            self.assertTrue(np.issubdtype(iteration.parent_indices.dtype, np.integer))
            self.assertTrue(np.issubdtype(iteration.population_age.dtype, np.integer))

    def test_population_families_improve_or_retain_initial_best(self) -> None:
        """DE and PSO remain bounded and preserve monotone best-so-far behavior."""

        de_result = differential_evolution(
            _quadratic_problem(),
            options=DifferentialEvolutionOptions(
                max_iterations=4,
                population_size=7,
                generator=default_rng(20),
            ),
        )
        swarm_result = particle_swarm(
            _quadratic_problem(),
            options=ParticleSwarmOptions(
                max_iterations=4,
                population_size=7,
                generator=default_rng(30),
            ),
        )
        for result in (de_result, swarm_result):
            self.assertLessEqual(result.objective_value, result.initial_objective_value)
            self.assertTrue(np.all(result.problem.bounds.contains(result.final_population)))
            self.assertEqual(result.n_iterations, 4)
        de_iteration = de_result.history[0]
        swarm_iteration = swarm_result.history[0]
        self.assertIsInstance(de_iteration, DifferentialEvolutionIteration)
        self.assertIsInstance(swarm_iteration, ParticleSwarmIteration)
        if isinstance(de_iteration, DifferentialEvolutionIteration):
            self.assertTrue(np.issubdtype(de_iteration.donor_indices.dtype, np.integer))
            self.assertEqual(de_iteration.accepted.dtype, np.bool_)
        if isinstance(swarm_iteration, ParticleSwarmIteration):
            self.assertEqual(swarm_iteration.improved.dtype, np.bool_)


class MathematicalProgrammingTests(unittest.TestCase):
    """Verify LP termination and the feasible-start active-set QP."""

    def test_linear_program_honors_constant_bounds_and_inequality(self) -> None:
        """The coefficient API returns the known bounded LP optimum and slacks."""

        program = LinearProgram(
            linear=np.array([-1.0, -2.0]),
            constant=3.0,
            bounds=Bounds(np.zeros(2), np.full(2, 2.0)),
            inequality_matrix=np.array([[1.0, 1.0]]),
            inequality_rhs=np.array([2.0]),
        )
        result = solve_linear_program(program)
        self.assertEqual(result.status, OptimizationStatus.OPTIMAL)
        assert_allclose(result.point, np.array([0.0, 2.0]), atol=1e-9)
        self.assertAlmostEqual(result.objective_value, -1.0)
        self.assertTrue(np.all(result.slack_values >= -1e-9))

    def test_linear_program_reports_infeasible_model(self) -> None:
        """Contradictory linear constraints map to the common infeasible state."""

        program = LinearProgram(
            linear=np.array([1.0]),
            constant=0.0,
            bounds=Bounds(np.array([0.0]), np.array([1.0])),
            inequality_matrix=np.array([[1.0]]),
            inequality_rhs=np.array([-1.0]),
        )
        result = solve_linear_program(program)
        self.assertEqual(result.status, OptimizationStatus.INFEASIBLE)
        self.assertFalse(result.success)

    def test_active_set_quadratic_program_repairs_start_and_finds_optimum(self) -> None:
        """A non-feasible requested start is repaired before active-set iterations."""

        program = QuadraticProgram(
            quadratic=np.array([[1.0]]),
            linear=np.array([-4.0]),
            constant=4.0,
            bounds=Bounds(np.array([-3.0]), np.array([3.0])),
            inequality_matrix=np.array([[1.0]]),
            inequality_rhs=np.array([1.0]),
        )
        result = solve_quadratic_program(
            program,
            initial_design=np.array([2.5]),
            options=ActiveSetOptions(max_iterations=20),
        )
        self.assertEqual(result.status, OptimizationStatus.OPTIMAL)
        assert_allclose(result.point, np.array([1.0]), atol=1e-8)
        self.assertAlmostEqual(result.objective_value, 1.0, places=8)

    def test_dense_simplex_returns_an_optimal_feasible_design(self) -> None:
        """The simplex result satisfies the analytic objective and primal constraints."""

        result = simplex(
            np.array([-1.0, -1.0]),
            0.0,
            np.array([[1.0, 1.0], [1.0, 0.0]]),
            np.array([1.0, 1.0]),
            None,
            None,
            np.zeros(2),
            None,
        )
        self.assertEqual(result.status, OptimizationStatus.OPTIMAL)
        self.assertAlmostEqual(result.objective_value, -1.0, places=8)
        self.assertTrue(np.all(result.point >= -1e-9))
        self.assertLessEqual(float(np.sum(result.point)), 1.0 + 1e-9)
        self.assertTrue(result.history)
        for iteration in result.history:
            self.assertIsInstance(iteration, SimplexIteration)
            self.assertTrue(np.all(np.isfinite(iteration.point)))

    def test_dense_simplex_uses_phase_one_and_removes_dependent_artificials(self) -> None:
        """Dependent equalities retain a feasible real basis after Phase I cleanup."""

        result = simplex(
            np.array([1.0, 0.0]),
            0.0,
            None,
            None,
            np.array([[1.0, 1.0], [2.0, 2.0]]),
            np.array([1.0, 2.0]),
            np.zeros(2),
            np.full(2, 2.0),
            options=SimplexOptions(max_iterations=30),
        )
        self.assertEqual(result.status, OptimizationStatus.OPTIMAL)
        self.assertEqual(result.phase_one_status, OptimizationStatus.OPTIMAL)
        self.assertEqual(result.phase_two_status, OptimizationStatus.OPTIMAL)
        assert_allclose(result.point, np.array([0.0, 1.0]), atol=1e-10)
        self.assertIn(1, [item.phase for item in result.history])

    def test_dense_simplex_reports_infeasible_and_unbounded_models(self) -> None:
        """Phase-I infeasibility and missing leaving rows have distinct states."""

        infeasible = simplex(
            np.array([1.0]),
            0.0,
            None,
            None,
            np.array([[-1.0]]),
            np.array([1.0]),
            np.array([0.0]),
            None,
        )
        unbounded = simplex(
            np.array([-1.0]),
            0.0,
            None,
            None,
            None,
            None,
            np.array([0.0]),
            None,
        )
        self.assertEqual(infeasible.status, OptimizationStatus.INFEASIBLE)
        self.assertFalse(infeasible.success)
        self.assertIsNone(infeasible.phase_two_status)
        self.assertEqual(unbounded.status, OptimizationStatus.UNBOUNDED)
        self.assertEqual(unbounded.n_iterations, 0)
        self.assertTrue(np.isposinf(unbounded.problem.bounds.upper[0]))

    def test_dense_simplex_accepts_degenerate_zero_ratio_pivots(self) -> None:
        """A tied degenerate pivot remains feasible and cannot worsen the objective."""

        result = simplex(
            np.array([-1.0, -1.0]),
            0.0,
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([1.0, 1.0, 1.0]),
            None,
            None,
            np.zeros(2),
            None,
            options=SimplexOptions(max_iterations=10),
        )
        self.assertEqual(result.status, OptimizationStatus.OPTIMAL)
        self.assertTrue(np.all(result.point >= -1e-9))
        self.assertTrue(np.all(result.point <= 1.0 + 1e-9))
        self.assertLessEqual(float(np.sum(result.point)), 1.0 + 1e-9)
        self.assertAlmostEqual(result.objective_value, -1.0, places=9)
        self.assertTrue(np.all(np.diff(result.objective_history) <= 1e-9))

        limited = simplex(
            np.array([-1.0, -1.0]),
            0.0,
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([1.0, 1.0, 1.0]),
            None,
            None,
            np.zeros(2),
            None,
            options=SimplexOptions(max_iterations=1),
        )
        self.assertIn(
            limited.status, (OptimizationStatus.MAX_ITERATIONS, OptimizationStatus.OPTIMAL)
        )
        self.assertLessEqual(limited.n_iterations, 1)


class ConstrainedOptimizationTests(unittest.TestCase):
    """Exercise SLP, SQP, MMA, and the outer penalty/barrier controller."""

    def test_slp_sqp_and_mma_make_feasible_progress(self) -> None:
        """All constrained solvers approach the active-boundary solution."""

        cases = (
            sequential_linear_programming(
                _constrained_problem(),
                options=SlpOptions(max_iterations=12, tolerance=2e-4, move_limit=0.5),
            ),
            sequential_quadratic_programming(
                _constrained_problem(), options=SqpOptions(max_iterations=12, tolerance=2e-4)
            ),
            method_of_moving_asymptotes(
                _constrained_problem(), options=MmaOptions(max_iterations=12, tolerance=2e-4)
            ),
        )
        for result in cases:
            with self.subTest(status=result.status):
                self.assertLessEqual(result.point[0], 1.0 + 2e-3)
                self.assertGreaterEqual(result.point[0], 0.25 - 1e-9)
                self.assertLess(result.objective_value, result.initial_objective_value)
                self.assertEqual(result.final_constraints.feasible(2e-3).tolist(), [True])

    def test_penalty_controller_composes_with_base_optimizer(self) -> None:
        """Penalty/barrier remains solver-agnostic through the base result contract."""

        def base_optimizer(problem: OptimizationProblem) -> OptimizationResult:
            return quasi_newton(
                problem,
                options=LocalOptions(max_iterations=10, objective_tolerance=1e-8),
            )

        result = penalty_barrier(
            _constrained_problem(),
            base_optimizer=base_optimizer,
            options=PenaltyOptions(
                initial_penalty_factor=0.5,
                max_iterations=8,
                tolerance=2e-3,
                update=lambda _initial, current, _iteration: current / 2.0,
            ),
        )
        self.assertLessEqual(result.point[0], 1.0 + 2e-2)
        self.assertTrue(result.final_constraints.feasible(2e-2)[0])
        self.assertGreater(result.n_iterations, 0)

    def test_penalty_barrier_defaults_base_optimizer_to_differential_evolution(self) -> None:
        """Omitting base_optimizer selects differential evolution."""

        result = penalty_barrier(
            _constrained_problem(),
            options=PenaltyOptions(
                initial_penalty_factor=0.5,
                max_iterations=3,
                tolerance=2e-1,
                update=lambda _initial, current, _iteration: current / 2.0,
            ),
        )
        self.assertTrue(np.isfinite(result.objective_value))
        self.assertGreater(result.n_iterations, 0)

    def test_slp_move_limit_function_overrides_built_in_selection(self) -> None:
        """An injected move-limit callback is used instead of the relative/absolute built-ins."""

        calls: list[float] = []

        def custom_move_limit(
            point: object,
            move_limit: object,
            lower: object,
            upper: object,
        ) -> Bounds:
            calls.append(float(move_limit))
            return relative_move_limits(point, move_limit, lower, upper)

        result = sequential_linear_programming(
            _constrained_problem(),
            options=SlpOptions(max_iterations=12, tolerance=2e-4, move_limit=0.5),
            move_limit_function=custom_move_limit,
        )
        self.assertTrue(calls)
        self.assertLessEqual(result.point[0], 1.0 + 2e-3)


class SamplingBayesianAndAdapterTests(unittest.TestCase):
    """Cover sampling, Bayesian optimization, and normalized SciPy adapters."""

    def test_sampling_threshold_stops_on_feasible_point(self) -> None:
        """Batched sampling only applies the threshold to feasible samples."""

        points = np.array([[1.5], [0.75], [0.25], [1.0]])
        problem = _constrained_problem()
        result = sampling_optimization(
            problem,
            options=SamplingOptions(
                points=points,
                max_evaluations=4,
                batch_size=2,
                objective_threshold=2.0,
            ),
        )
        self.assertEqual(result.status, OptimizationStatus.OBJECTIVE_THRESHOLD)
        self.assertLessEqual(result.point[0], 1.0)
        self.assertEqual(result.evaluated_points.shape[0], 2)

    def test_bayesian_optimizer_expands_training_data_and_returns_surrogate(self) -> None:
        """Bayesian iterations record acquisition trials and refit the final GP."""

        problem = OptimizationProblem.from_bounds(
            objective=lambda points: (points[:, 0] - 0.2) ** 2,
            initial_design=np.array([[-0.8]]),
            lower=np.array([-1.0]),
            upper=np.array([1.0]),
        )
        result = bayesian_optimization(
            problem,
            options=BayesianOptions(
                max_iterations=2,
                initial_evaluations=3,
                trial_batch_size=5,
                evaluate_from_batch=1,
                generator=default_rng(50),
            ),
        )
        self.assertEqual(result.evaluated_points.shape[0], 5)
        self.assertEqual(result.n_iterations, 2)
        self.assertEqual(result.surrogate.predict(np.array([[0.0]])).mean.shape, (1,))

    def test_bayesian_optimizer_can_fit_surrogate_hyperparameters(self) -> None:
        """Bayesian options drive likelihood fitting for every objective-model refit."""

        problem = OptimizationProblem.from_bounds(
            objective=lambda points: np.sin(3.0 * points[:, 0]) + points[:, 0] ** 2,
            initial_design=np.array([[-0.8]]),
            lower=np.array([-1.0]),
            upper=np.array([1.0]),
        )
        result = bayesian_optimization(
            problem,
            options=BayesianOptions(
                max_iterations=1,
                initial_evaluations=5,
                trial_batch_size=4,
                generator=default_rng(55),
                kernel_length_scale=50.0,
                noise=0.5,
                fit_hyperparameters=True,
                length_scale_bounds=(0.05, 100.0),
                noise_bounds=(1e-10, 1.0),
            ),
        )
        fixed = GaussianProcess(
            result.evaluated_points,
            result.evaluated_objectives,
            length_scale=50.0,
            noise=0.5,
        )
        self.assertGreaterEqual(
            result.surrogate.log_marginal_likelihood(),
            fixed.log_marginal_likelihood() - 1e-8,
        )


class EarlyStopTests(unittest.TestCase):
    """Verify the uniform retained-iteration callback contract across solver families."""

    def test_iterative_solver_families_retain_the_callback_iteration(self) -> None:
        """Local, population, constrained, sampling, and Bayesian stops share one state."""

        observed: list[IterationRecord] = []

        def stop_after_first(iteration: IterationRecord) -> bool:
            observed.append(iteration)
            return True

        local = steepest_descent(
            _quadratic_problem(),
            options=LocalOptions(max_iterations=5, stop_callback=stop_after_first),
        )
        population = genetic_algorithm(
            _quadratic_problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=5,
                population_size=6,
                generator=default_rng(91),
                stop_callback=stop_after_first,
            ),
        )
        constrained = sequential_linear_programming(
            _constrained_problem(),
            options=SlpOptions(max_iterations=5, stop_callback=stop_after_first),
        )
        sampling = sampling_optimization(
            _quadratic_problem(),
            options=SamplingOptions(
                points=np.array([[-1.0, 1.0], [0.0, 0.0]]),
                batch_size=1,
                max_evaluations=2,
                stop_callback=stop_after_first,
            ),
        )
        bayesian_problem = OptimizationProblem.from_bounds(
            objective=lambda points: (points[:, 0] - 0.2) ** 2,
            initial_design=np.array([[0.8]]),
            lower=np.array([-1.0]),
            upper=np.array([1.0]),
        )
        bayesian = bayesian_optimization(
            bayesian_problem,
            options=BayesianOptions(
                max_iterations=5,
                initial_evaluations=2,
                trial_batch_size=3,
                generator=default_rng(92),
                stop_callback=stop_after_first,
            ),
        )
        results = (local, population, constrained, sampling, bayesian)
        self.assertEqual(len(observed), len(results))
        for result, callback_record in zip(results, observed, strict=True):
            self.assertEqual(result.status, OptimizationStatus.STOPPED)
            self.assertFalse(result.success)
            self.assertEqual(result.n_iterations, 1)
            self.assertIs(result.history[-1], callback_record)
            assert_allclose(result.point, callback_record.point)

    def test_scipy_adapters_share_the_base_result_contract(self) -> None:
        """Local and global SciPy wrappers expose common histories and counts."""

        local = scipy_minimize(_quadratic_problem(), options={"maxiter": 30})
        global_result = scipy_differential_evolution(
            _quadratic_problem(),
            seed=60,
            options={"maxiter": 2, "popsize": 4, "polish": False},
        )
        self.assertLess(local.objective_value, local.initial_objective_value)
        self.assertTrue(local.success)
        self.assertTrue(np.isfinite(global_result.objective_value))
        self.assertGreater(global_result.counts.objective, 0)


class PlottingTests(unittest.TestCase):
    """Ensure generic and specialized plots consume the shared result models."""

    def test_generic_and_specialized_plots_return_figure_axes(self) -> None:
        """Local, population, and Bayesian results drive their visualizations."""

        existing_figures = set(plt.get_fignums())
        self.addCleanup(
            lambda: tuple(plt.close(number) for number in set(plt.get_fignums()) - existing_figures)
        )
        local = steepest_descent(_quadratic_problem(), options=LocalOptions(max_iterations=2))
        population = genetic_algorithm(
            _quadratic_problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=6,
                generator=default_rng(70),
            ),
        )
        one_dimensional = OptimizationProblem.from_bounds(
            objective=lambda points: (points[:, 0] - 0.2) ** 2,
            initial_design=np.array([[0.8]]),
            lower=np.array([-1.0]),
            upper=np.array([1.0]),
        )
        bayesian = bayesian_optimization(
            one_dimensional,
            options=BayesianOptions(
                max_iterations=1,
                initial_evaluations=2,
                trial_batch_size=3,
                generator=default_rng(80),
            ),
        )
        plots = (
            plot_results(local),
            plot_gradients(local),
            plot_line_search(local),
            plot_population(population),
            plot_bayesian(bayesian),
        )
        for plot in plots:
            self.assertIsNotNone(plot.figure)
            self.assertGreater(len(plot.axes), 0)

    def test_generic_plot_consumes_every_major_native_result_family(self) -> None:
        """The base plot contract accepts native specialized result subclasses unchanged."""

        existing_figures = set(plt.get_fignums())
        self.addCleanup(
            lambda: tuple(plt.close(number) for number in set(plt.get_fignums()) - existing_figures)
        )
        local = steepest_descent(_quadratic_problem(), options=LocalOptions(max_iterations=1))
        population = genetic_algorithm(
            _quadratic_problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=6,
                generator=default_rng(101),
            ),
        )
        constrained = sequential_linear_programming(
            _constrained_problem(), options=SlpOptions(max_iterations=1)
        )
        sampled = sampling_optimization(
            _quadratic_problem(),
            options=SamplingOptions(
                points=np.array([[-1.0, 1.0], [0.25, -0.5]]),
                max_evaluations=2,
            ),
        )
        one_dimensional = OptimizationProblem.from_bounds(
            objective=lambda points: (points[:, 0] - 0.2) ** 2,
            initial_design=np.array([[0.8]]),
            lower=np.array([-1.0]),
            upper=np.array([1.0]),
        )
        bayesian = bayesian_optimization(
            one_dimensional,
            options=BayesianOptions(
                max_iterations=1,
                initial_evaluations=2,
                trial_batch_size=3,
                generator=default_rng(102),
            ),
        )
        linear = solve_linear_program(
            LinearProgram(
                linear=np.array([-1.0]),
                constant=0.0,
                bounds=Bounds(np.array([0.0]), np.array([1.0])),
            )
        )
        quadratic = solve_quadratic_program(
            QuadraticProgram(
                quadratic=np.array([[1.0]]),
                linear=np.array([-1.0]),
                constant=0.0,
                bounds=Bounds(np.array([0.0]), np.array([1.0])),
            ),
            initial_design=np.array([0.0]),
        )
        results = (local, population, constrained, sampled, bayesian, linear, quadratic)
        for result in results:
            with self.subTest(result_type=type(result).__name__):
                plot = plot_results(result, show_contour=False)
                self.assertEqual(len(plot.axes), 2)


if __name__ == "__main__":
    unittest.main()
