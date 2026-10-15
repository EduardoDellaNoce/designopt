"""Check Python solver families and their shared result consumers.

Analytic bounded problems provide known local and constrained optima.
Population checks require bounded designs and a best objective that cannot worsen.
Linear and quadratic programs exercise feasibility, degeneracy, and unbounded outcomes.
Callbacks and plots must use the same recorded result evidence across solver families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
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
    """Check bounded minima and recorded steps from local derivative-based solvers."""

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
                assert_allclose(result.point, [0.25, -0.5], atol=2e-4)
                self.assertLess(result.objective_value, 1e-7)


class PopulationOptimizationTests(unittest.TestCase):
    """Check bounded designs and monotone best values with explicit random generators."""

    def test_genetic_survivor_updates_keep_bounded_populations_and_paired_objectives(self) -> None:
        """Two generations exercise survivor replacement and preserve consistent population history.

        Returned populations stay within bounds and retain the quadratic objective for each design.
        """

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
        assert_allclose(
            result.final_population_objectives,
            np.sum((result.final_population - [0.25, -0.5]) ** 2, axis=1),
            atol=1e-10,
        )
        for record in result.history:
            assert_allclose(
                record.population_objectives,
                np.sum((record.population - [0.25, -0.5]) ** 2, axis=1),
                atol=1e-10,
            )
        self.assertTrue(np.all(np.diff(result.objective_history) <= 1e-10))
        self.assertAlmostEqual(
            result.objective_value, float(np.sum((result.point - [0.25, -0.5]) ** 2)), places=10
        )

    def test_population_history_retains_bounded_designs_and_paired_objectives(self) -> None:
        """Keep population history with the quadratic objective attached to each design.

        The sum of squared distances to the target supplies an independent analytic reference.
        """

        results = (
            differential_evolution(
                _quadratic_problem(),
                options=DifferentialEvolutionOptions(
                    max_iterations=2, population_size=5, generator=default_rng(20)
                ),
            ),
            particle_swarm(
                _quadratic_problem(),
                options=ParticleSwarmOptions(
                    max_iterations=2, population_size=5, generator=default_rng(30)
                ),
            ),
        )
        for result in results:
            self.assertTrue(result.history)
            for record in result.history:
                self.assertTrue(np.all(result.problem.bounds.contains(record.population)))
                assert_allclose(
                    record.population_objectives,
                    np.sum((record.population - [0.25, -0.5]) ** 2, axis=1),
                    rtol=1e-10,
                    atol=1e-10,
                )
            assert_allclose(result.history[-1].population, result.final_population, atol=1e-10)

    def test_population_families_improve_or_retain_initial_best(self) -> None:
        """differential evolution (DE) and particle swarm optimization (PSO) remain bounded and
        preserve monotone best-so-far behavior.
        """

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
            self.assertTrue(np.all(np.diff(result.objective_history) <= 1e-10))
            assert_allclose(
                result.final_population_objectives,
                np.sum((result.final_population - [0.25, -0.5]) ** 2, axis=1),
                atol=1e-10,
            )
            self.assertAlmostEqual(
                result.objective_value,
                float(np.sum((result.point - [0.25, -0.5]) ** 2)),
                places=10,
            )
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
    """Check linear program termination and feasible-start active-set quadratic solutions."""

    def test_linear_program_honors_constant_bounds_and_inequality(self) -> None:
        """Check bounded linear programming (LP) results.

        The coefficient interface returns the known optimum and slacks.
        """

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

    def test_quadratic_program_start_repaired_onto_a_bound_corner_reaches_the_optimum(
        self,
    ) -> None:
        """The repaired start lands on the bound corner (1.11, 0.65) within solver roundoff.

        The constraint is active at the optimum. Its Karush-Kuhn-Tucker system
        2*Q*x + c + lambda*a = 0, a.x = 0.2 gives x = (-0.12632167, 0.18206011),
        lambda = 1.02196 > 0, and objective -0.30678673.
        """

        program = QuadraticProgram(
            quadratic=np.array([[2.93, 1.19], [1.19, 3.33]]),
            linear=np.array([1.38, -1.29]),
            constant=0.0,
            bounds=Bounds(np.array([-2.65, -1.0]), np.array([1.11, 0.65])),
            inequality_matrix=np.array([[-1.05, 0.37]]),
            inequality_rhs=np.array([0.2]),
        )
        result = solve_quadratic_program(program, initial_design=np.array([-2.45, 0.37]))
        self.assertEqual(result.status, OptimizationStatus.OPTIMAL)
        self.assertTrue(program.bounds.contains(result.initial_point).all())
        assert_allclose(result.point, [-0.12632167, 0.18206011], atol=1e-7)
        self.assertAlmostEqual(result.objective_value, -0.30678673, places=7)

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
            options=SimplexOptions(max_iterations=10),
        )
        self.assertEqual(infeasible.status, OptimizationStatus.INFEASIBLE)
        self.assertFalse(infeasible.success)
        self.assertIsNone(infeasible.phase_two_status)
        self.assertEqual(unbounded.status, OptimizationStatus.UNBOUNDED)
        self.assertFalse(unbounded.success)
        self.assertGreaterEqual(unbounded.n_iterations, 0)
        self.assertLessEqual(unbounded.n_iterations, 10)
        self.assertTrue(np.all(np.isfinite(unbounded.point)))
        self.assertTrue(unbounded.problem.bounds.contains(unbounded.point)[0])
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
    """Check Python constrained solvers and their penalty or barrier inner problems."""

    def test_slp_linear_step_on_a_variable_bound_keeps_converging(self) -> None:
        """The optimum is the projection of (1, 2) onto x + y = 1: point (0, 1), objective 2.

        The second linear subproblem returns a step that HiGHS places on a variable
        bound within roundoff.
        """

        problem = OptimizationProblem(
            lambda x: (x[:, 0] - 1.0) ** 2 + (x[:, 1] - 2.0) ** 2,
            [[0.0, 0.0]],
            Bounds([-3.0, -3.0], [3.0, 3.0]),
            NonlinearConstraints(inequality=lambda x: (x[:, 0] + x[:, 1] - 1.0).reshape(-1, 1)),
        )
        result = sequential_linear_programming(problem, options=SlpOptions(max_iterations=5))
        self.assertEqual(result.status, OptimizationStatus.CONVERGED)
        assert_allclose(result.point, [0.0, 1.0], atol=1e-9)
        self.assertAlmostEqual(result.objective_value, 2.0, places=9)
        self.assertEqual(result.final_constraints.feasible(1e-9).tolist(), [True])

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
                assert_allclose(result.point, [1.0], atol=2e-3)
                assert_allclose(result.objective_value, 1.0, atol=5e-3)

    def test_penalty_controller_composes_with_base_optimizer(self) -> None:
        """Penalty/barrier works with different solvers that follow the common result rules."""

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
        assert_allclose(result.point, [1.0], atol=2e-2)
        assert_allclose(result.objective_value, 1.0, atol=4e-2)
        self.assertAlmostEqual(result.objective_value, (result.point[0] - 2.0) ** 2, places=10)
        self.assertLess(result.objective_value, result.initial_objective_value)
        self.assertLess(
            result.final_constraints.violation()[0], result.history[0].constraints.violation()[0]
        )

    def test_penalty_barrier_default_optimizer_makes_constrained_progress(self) -> None:
        """Omitting the inner optimizer still improves toward the constrained optimum."""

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
        self.assertLess(result.objective_value, result.initial_objective_value)
        assert_allclose(result.point, [1.0], atol=0.2)
        self.assertTrue(result.final_constraints.feasible(0.2)[0])
        self.assertTrue(result.problem.bounds.contains(result.point)[0])
        self.assertAlmostEqual(result.objective_value, (result.point[0] - 2.0) ** 2, places=10)
        self.assertLessEqual(result.n_iterations, 3)
        self.assertIn(
            result.status,
            (
                OptimizationStatus.MAX_ITERATIONS,
                OptimizationStatus.CONVERGED,
                OptimizationStatus.NO_FEASIBLE_STEP,
            ),
        )
        self.assertEqual(
            result.success,
            result.status is OptimizationStatus.CONVERGED
            and bool(result.final_constraints.feasible(result.problem.constraints.tolerance)[0]),
        )
        if result.status is OptimizationStatus.MAX_ITERATIONS:
            self.assertEqual(result.n_iterations, 3)

    def test_slp_move_limit_function_overrides_built_in_selection(self) -> None:
        """An explicit move-limit callback controls the step interval."""

        def custom_move_limit(
            point: object,
            move_limit: object,
            lower: object,
            upper: object,
        ) -> Bounds:
            """Restrict this single step to a small interval distinct from the default."""
            return Bounds([0.25], [0.30])

        result = sequential_linear_programming(
            _constrained_problem(),
            options=SlpOptions(max_iterations=1, tolerance=2e-4, move_limit=0.5),
            move_limit_function=custom_move_limit,
        )
        assert_allclose(result.point, [0.30], atol=1e-9)
        self.assertTrue(result.final_constraints.feasible()[0])


class SamplingBayesianAndAdapterTests(unittest.TestCase):
    """Check sampling, Bayesian model updates, and common results from SciPy adapters."""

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
        """Record Bayesian acquisition trials and refit the final Gaussian process (GP)."""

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
        assert_allclose(
            result.evaluated_objectives,
            (result.evaluated_points[:, 0] - 0.2) ** 2,
            atol=1e-12,
        )
        assert_allclose(result.surrogate.training_points, result.evaluated_points, atol=1e-12)
        assert_allclose(result.surrogate.training_values, result.evaluated_objectives, atol=1e-12)
        assert_allclose(
            result.surrogate.predict(result.evaluated_points).mean,
            result.evaluated_objectives,
            atol=2e-5,
        )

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
        self.assertGreater(
            result.surrogate.log_marginal_likelihood(),
            fixed.log_marginal_likelihood() + 1e-3,
        )
        self.assertTrue(0.05 <= result.surrogate.length_scale <= 100.0)
        self.assertTrue(1e-10 <= result.surrogate.noise <= 1.0)


class EarlyStopTests(unittest.TestCase):
    """Check callback-requested termination and retention of the triggering iteration."""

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
            retained = result.history[-1]
            self.assertEqual(retained.iteration, callback_record.iteration)
            self.assertAlmostEqual(retained.objective_value, callback_record.objective_value)
            assert_allclose(retained.point, callback_record.point, atol=1e-12)
            self.assertEqual(retained.evaluation is None, callback_record.evaluation is None)
            assert_allclose(result.point, callback_record.point)
            self.assertAlmostEqual(result.objective_value, callback_record.objective_value)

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
        assert_allclose(local.point, [0.25, -0.5], atol=1e-5)
        self.assertLess(local.objective_value, 1e-9)
        self.assertTrue(global_result.problem.bounds.contains(global_result.point)[0])
        self.assertAlmostEqual(
            global_result.objective_value,
            float(np.sum((global_result.point - [0.25, -0.5]) ** 2)),
            places=10,
        )


class PlottingTests(unittest.TestCase):
    """Check generic and method-specific plots against recorded result values."""

    def assert_line_data(self, plot: object, x: object, y: object) -> None:
        """Require a plotted series without depending on artist or panel placement."""
        expected_x = np.asarray(x, dtype=float)
        expected_y = np.asarray(y, dtype=float)
        self.assertTrue(
            any(
                np.shape(line.get_xdata()) == expected_x.shape
                and np.shape(line.get_ydata()) == expected_y.shape
                and np.allclose(line.get_xdata(), expected_x, rtol=1e-8, atol=1e-10)
                and np.allclose(line.get_ydata(), expected_y, rtol=1e-8, atol=1e-10, equal_nan=True)
                for axis in plot.axes
                for line in axis.get_lines()
            ),
            "Required numerical series is absent from the plot.",
        )

    def assert_scatter_data(self, plot: object, expected: object) -> None:
        """Require the coordinate multiset independently of artist grouping and row order."""
        expected = np.asarray(expected, dtype=float)
        offsets = [
            np.asarray(collection.get_offsets(), dtype=float)
            for axis in plot.axes
            for collection in axis.collections
            if isinstance(collection, PathCollection)
        ]
        self.assertTrue(offsets, "Required evaluated coordinates are absent from the plot.")
        remaining = np.concatenate(offsets)
        for point in expected:
            matches = np.flatnonzero(
                np.all(np.isclose(remaining, point, rtol=1e-8, atol=1e-10), axis=1)
            )
            self.assertTrue(matches.size, "A required sample occurrence is absent from the plot.")
            remaining = np.delete(remaining, matches[0], axis=0)

    def assert_result_histories(self, plot: object, result: OptimizationResult) -> None:
        """Require objective and every design-coordinate history in a generic plot."""
        iterations = [0, *(record.iteration for record in result.history)]
        self.assert_line_data(plot, iterations, result.objective_history)
        for coordinate in result.point_history.T:
            self.assert_line_data(plot, iterations, coordinate)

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
        self.assert_result_histories(plot_results(local), local)
        gradient_plot = plot_gradients(local)
        self.assert_line_data(
            gradient_plot,
            [record.iteration for record in local.history],
            [np.linalg.norm(record.gradient) for record in local.history],
        )
        self.assert_line_data(
            gradient_plot,
            [record.iteration for record in local.history],
            [record.step_size for record in local.history],
        )
        search = local.history[-1].line_search
        self.assertIsNotNone(search)
        self.assert_line_data(
            plot_line_search(local),
            [record.step_size for record in search.iterations],
            [
                np.nan if record.objective is None else record.objective
                for record in search.iterations
            ],
        )
        population_plot = plot_population(population)
        self.assert_scatter_data(
            population_plot,
            np.vstack((population.initial_population[:, :2], population.final_population[:, :2])),
        )
        self.assert_line_data(
            population_plot,
            np.arange(population.objective_history.size),
            population.objective_history,
        )
        bayesian_plot = plot_bayesian(bayesian)
        self.assert_scatter_data(
            bayesian_plot,
            np.column_stack((bayesian.evaluated_points[:, 0], bayesian.evaluated_objectives)),
        )
        posterior_lines = [line for axis in bayesian_plot.axes for line in axis.get_lines()]
        self.assertTrue(posterior_lines)
        self.assertTrue(
            any(
                np.asarray(line.get_xdata()).size > 1
                and np.isclose(np.min(line.get_xdata()), -1.0)
                and np.isclose(np.max(line.get_xdata()), 1.0)
                and np.allclose(
                    line.get_ydata(),
                    bayesian.surrogate.predict(np.asarray(line.get_xdata()).reshape(-1, 1)).mean,
                    rtol=1e-8,
                    atol=1e-10,
                )
                for line in posterior_lines
            )
        )

    def test_generic_plot_consumes_every_major_native_result_family(self) -> None:
        """The base plot interface accepts Python specialized result subclasses unchanged."""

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
                self.assert_result_histories(plot, result)


if __name__ == "__main__":
    unittest.main()
