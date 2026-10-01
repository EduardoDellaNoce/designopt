"""Regression tests for high-level optimization behavior and option contracts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.point import (
    ActiveSetOptions,
    BayesianOptions,
    ConstraintLogger,
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    LinearConstraints,
    LocalOptions,
    MmaOptions,
    NonlinearConstraints,
    ObjectiveEvaluator,
    ObjectiveLogger,
    OptimizationProblem,
    ParetoSearchOptions,
    ParticleSwarmOptions,
    PatternSearchOptions,
    PlotOptions,
    SamplingOptions,
    SequentialOptimizationResult,
    SlpOptions,
    SqpOptions,
    convergence_criterion_max_population_variance,
    convergence_criterion_optimum_candidate_variance,
    differential_evolution,
    evaluate_optimization_constraint,
    genetic_algorithm,
    mma_subproblem,
    nondominated_mask,
    nonlinear_constraint_violation,
    optimization_constrained_local_wrapper,
    optimization_genetic_algorithm_wrapper,
    optimization_linear_programming,
    optimization_pareto_search_wrapper,
    optimization_pattern_search_local_wrapper,
    optimization_pattern_search_wrapper,
    optimization_quadratic_programming,
    optimize_performance_score,
    optimize_quantities_of_interest,
    pareto_search,
    pattern_search,
    penalty_factor_update,
    plot_constraint_optimization_progress,
    plot_create_gif_video_slider,
    plot_objective_value_progress_2d,
    plot_objective_value_progress_nd,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_point_multiobjective_optimization_results,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_population_progress,
    sampling_optimization,
    sequential_linear_programming,
    solve,
    steepest_descent,
)


class OptionValidationTests(unittest.TestCase):
    """Ensure every previously unchecked option family fails at construction."""

    def test_iteration_and_tolerance_controls_are_strictly_validated(self) -> None:
        """Invalid types and domains are rejected before an algorithm starts."""

        invalid = (
            lambda: LocalOptions(max_iterations=1.5),
            lambda: ActiveSetOptions(max_iterations=-1),
            lambda: SlpOptions(max_feasibility_retries=0),
            lambda: SqpOptions(tolerance=np.inf),
            lambda: MmaOptions(move_limit_fraction=1.0),
            lambda: BayesianOptions(length_scale_bounds=(0.1, np.inf)),
            lambda: ParticleSwarmOptions(velocity_bounds=np.array([[1.0], [-1.0]])),
        )
        for constructor in invalid:
            with self.subTest(constructor=constructor), self.assertRaises((TypeError, ValueError)):
                constructor()


class ProblemAndDispatchTests(unittest.TestCase):
    """Verify linear constraints, integer metadata, and normalized dispatch."""

    def test_linear_constraints_are_combined_with_nonlinear_constraints(self) -> None:
        """The common evaluator sees both coefficient and callback residuals."""

        linear = LinearConstraints(
            dimension=2,
            inequality_matrix=np.array([[1.0, 1.0]]),
            inequality_rhs=np.array([1.0]),
        )
        nonlinear = NonlinearConstraints(equality=lambda points: points[:, [0]] - points[:, [1]])
        problem = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([0.25, 0.25]),
            np.zeros(2),
            np.ones(2),
            constraints=nonlinear,
            linear_constraints=linear,
        )
        _, records = ObjectiveEvaluator(problem).evaluate(np.array([[0.75, 0.25]]))
        assert records[0].constraints is not None
        assert_allclose(records[0].constraints.inequality, np.array([[0.0]]))
        assert_allclose(records[0].constraints.equality, np.array([[0.5]]))

    def test_population_solver_projects_declared_integer_variables(self) -> None:
        """Initial, random, crossover, and mutation candidates stay integral."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2,
            np.array([0.2, 0.1]),
            np.array([0.0, -1.0]),
            np.array([4.0, 1.0]),
            integer_variables=np.array([0]),
        )
        result = genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(
                max_iterations=2,
                population_size=6,
                generator=default_rng(14),
            ),
        )
        self.assertTrue(
            np.all(result.final_population[:, 0] == np.rint(result.final_population[:, 0]))
        )

    def test_dispatch_rejects_integer_local_solvers_and_runs_sampling(self) -> None:
        """Unsupported mixed-integer flows fail clearly while supported ones run."""

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([1.2]),
            np.array([0.0]),
            np.array([3.0]),
            integer_variables=np.array([0]),
        )
        with self.assertRaisesRegex(ValueError, "integer_variables"):
            solve(problem, "quasi-newton")
        result = solve(
            problem,
            "sampling",
            options=SamplingOptions(points=np.array([[0.2], [1.8]])),
        )
        assert_allclose(result.point, np.array([0.0]))

    def test_population_sampler_and_convergence_callbacks_receive_payloads(self) -> None:
        """DE exposes deterministic sampling and convergence extension points."""

        observed: list[object] = []

        def sampler(
            problem: OptimizationProblem,
            size: int,
            _generator: object,
            payload: object,
        ) -> np.ndarray:
            observed.append(payload)
            values = np.linspace(problem.bounds.lower[0], problem.bounds.upper[0], size)
            return values.reshape(-1, 1)

        def convergence(
            _values: np.ndarray,
            _tolerance: float,
            iteration: int,
            payload: object,
        ) -> bool:
            observed.extend((iteration, payload))
            return True

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.5]),
            np.array([-1.0]),
            np.array([1.0]),
        )
        result = differential_evolution(
            problem,
            options=DifferentialEvolutionOptions(
                max_iterations=3,
                population_size=4,
                generator=default_rng(7),
            ),
            sampling_function=sampler,
            sampling_options={"phase": "initial"},
            convergence_function=convergence,
            convergence_options={"limit": 1},
        )
        self.assertEqual(result.n_iterations, 1)
        self.assertEqual(observed, [{"phase": "initial"}, 1, {"limit": 1}])


class LoggingAndWorkflowTests(unittest.TestCase):
    """Exercise the idiomatic logger and mapped-design compatibility workflows."""

    def test_instance_loggers_preserve_exact_calls_and_flattened_history(self) -> None:
        """Independent logger instances keep separate call histories."""

        objective = ObjectiveLogger(lambda points: np.sum(points**2, axis=1))
        objective(np.array([[1.0, 2.0], [3.0, 4.0]]))
        objective(np.array([[5.0, 6.0]]))
        self.assertEqual(len(objective.history.inputs), 2)
        self.assertEqual(objective.history.samples.shape, (3, 2))
        assert_allclose(objective.history.objectives.reshape(-1), np.array([5.0, 25.0, 61.0]))

        constraints = ConstraintLogger(
            NonlinearConstraints(combined=lambda points: (points[:, [0]] - 1.0, points[:, [1]]))
        )
        constraints(np.array([[0.0, 0.5]]))
        assert_allclose(constraints.history.inequality, np.array([[-1.0]]))
        assert_allclose(constraints.history.equality, np.array([[0.5]]))

    def test_nonlinear_violation_adds_linear_inequality_and_weighted_squared_equality_terms(self) -> None:
        """Positive inequalities are linear and equalities are weighted quadratic."""

        constraints = NonlinearConstraints(
            combined=lambda points: (points[:, [0]] - 1.0, points[:, [1]] - 2.0)
        )
        values = nonlinear_constraint_violation(
            np.array([[3.0, 5.0], [0.0, 2.0]]),
            constraints,
            equality_penalty_factor=10.0,
        )
        assert_allclose(values, np.array([92.0, 0.0]))

    def test_quantities_of_interest_restores_fixed_variables_and_caches_mapping(self) -> None:
        """Objective and constraints share one exact bottom-up response call."""

        class Mapping:
            def __init__(self) -> None:
                self.calls = 0

            def response(
                self, samples: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
                self.calls += 1
                return samples[:, [1]], np.empty((samples.shape[0], 0)), {"call": self.calls}

        mapping = Mapping()
        result = optimize_quantities_of_interest(
            mapping,
            np.array([5.0, 0.0]),
            np.array([5.0, -2.0]),
            np.array([5.0, 2.0]),
            lambda performance, _physical: (performance[:, 0] - 1.0) ** 2,
            fixed_variables=np.array([True, False]),
            solver="sampling",
            options=SamplingOptions(points=np.array([[-1.0], [1.0]])),
        )
        assert_allclose(result.design, np.array([5.0, 1.0]))
        self.assertEqual(mapping.calls, 1)
        self.assertEqual(len(result.evaluations), 1)

    def test_performance_score_uses_physical_deficits_as_constraints(self) -> None:
        """The score workflow returns the best physically feasible sampled design."""

        class Evaluator:
            def evaluate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
                performance = (samples[:, [0]] - 0.5) ** 2 - 0.1
                physical = samples[:, [0]] - 0.75
                return performance, physical, None

        result = optimize_performance_score(
            Evaluator(),
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.0], [0.5], [1.0]])),
        )
        assert_allclose(result.design, np.array([0.5]))


class PatternAndParetoSearchTests(unittest.TestCase):
    """Cover the native pattern search and Pareto search."""

    def test_pattern_search_converges_and_retains_complete_poll_traces(self) -> None:
        """Mesh contraction reaches a bounded scalar optimum with inspectable polls."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.3) ** 2,
            np.array([0.9]),
            np.array([0.0]),
            np.array([1.0]),
        )
        result = pattern_search(
            problem,
            options=PatternSearchOptions(
                max_iterations=50,
                initial_mesh_size=0.25,
                mesh_tolerance=1e-5,
                complete_poll=True,
            ),
        )
        self.assertTrue(result.success)
        self.assertLess(abs(result.point[0] - 0.3), 2e-3)
        self.assertGreater(result.n_iterations, 0)
        self.assertEqual(
            result.history[0].poll_points.shape[0],
            result.history[0].poll_objectives.size,
        )

    def test_pattern_search_uses_feasibility_first_ordering(self) -> None:
        """An infeasible objective minimizer yields to a feasible bounded point."""

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, [0]]),
        )
        result = solve(
            problem,
            "pattern-search",
            options=PatternSearchOptions(
                max_iterations=40,
                initial_mesh_size=0.25,
                mesh_tolerance=1e-5,
            ),
        )
        self.assertGreaterEqual(result.point[0], 0.5 - 1e-6)
        self.assertTrue(result.final_constraints.feasible()[0])

    def test_pareto_search_returns_a_dedicated_nondominated_archive(self) -> None:
        """The bounded population route retains both extremes of a convex front."""

        problem = OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
            np.array([[0.0], [1.0]]),
            np.array([0.0]),
            np.array([1.0]),
        )
        result = pareto_search(
            problem,
            options=ParetoSearchOptions(
                max_iterations=4,
                population_size=12,
                generator=default_rng(44),
            ),
        )
        self.assertTrue(result.success)
        self.assertEqual(result.pareto_designs.shape[1], 1)
        self.assertEqual(result.pareto_objectives.shape[1], 2)
        self.assertTrue(np.all(nondominated_mask(result.pareto_objectives)))
        self.assertTrue(np.any(np.isclose(result.pareto_designs[:, 0], 0.0)))
        self.assertTrue(np.any(np.isclose(result.pareto_designs[:, 0], 1.0)))
        dispatched = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(
                max_iterations=1,
                population_size=6,
                generator=default_rng(45),
            ),
        )
        self.assertEqual(dispatched.pareto_objectives.shape[1], 2)


class VisualizationAndWrapperSurfaceTests(unittest.TestCase):
    """Exercise all ten public visualization functions and wrapper aliases."""

    def setUp(self) -> None:
        """Close every figure created by a visualization regression test."""

        existing_figures = set(plt.get_fignums())
        self.addCleanup(
            lambda: tuple(plt.close(number) for number in set(plt.get_fignums()) - existing_figures)
        )

    def test_scalar_contour_progress_gradient_and_line_search_surfaces(self) -> None:
        """Scalar result aliases accept typed results and expose Matplotlib objects."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.25) ** 2 + (points[:, 1] + 0.1) ** 2,
            np.array([0.8, 0.8]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
        result = steepest_descent(problem, options=LocalOptions(max_iterations=2))
        plots = (
            plot_point_optimization_results(result),
            plot_point_optimization_contour_2d(problem.objective, problem.bounds),
            plot_objective_value_progress_2d(result),
            plot_objective_value_progress_nd(result),
            plot_point_gradient_progress(result),
            plot_point_line_search_progress(result),
        )
        for plot in plots:
            self.assertGreater(len(plot.axes), 0)

    def test_constrained_population_and_multiobjective_surfaces(self) -> None:
        """Constraint, population, and Pareto views consume their typed histories."""

        constrained_problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.8) ** 2,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.75),
        )
        constrained = sequential_linear_programming(
            constrained_problem,
            options=SlpOptions(max_iterations=2, line_search=False),
        )
        constraint_plot = plot_constraint_optimization_progress(constrained)
        self.assertEqual(len(constraint_plot.axes), 2)

        population_problem = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([0.5, 0.5]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
        population = genetic_algorithm(
            population_problem,
            options=GeneticAlgorithmOptions(
                max_iterations=2,
                population_size=6,
                generator=default_rng(61),
            ),
        )
        static = plot_population_progress(population)
        self.assertEqual(len(static.axes), 2)
        animation = plot_population_progress(population, animate=True)
        animation.set_frame(0)
        animation.figure.canvas.draw()

        pareto_problem = OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
            np.array([[0.0], [1.0]]),
            np.array([0.0]),
            np.array([1.0]),
        )
        pareto = pareto_search(
            pareto_problem,
            options=ParetoSearchOptions(
                max_iterations=1,
                population_size=6,
                generator=default_rng(62),
            ),
        )
        multiobjective = plot_point_multiobjective_optimization_results(pareto)
        self.assertEqual(len(multiobjective.axes), 2)

    def test_animation_controller_scrubs_and_exports_individual_frames(self) -> None:
        """The common animation helper synchronizes frames and writes PNG snapshots."""

        figure, axis = plt.subplots()
        (line,) = axis.plot([], [])

        def update(frame: int) -> tuple[object, ...]:
            line.set_data(np.arange(frame + 1), np.arange(frame + 1))
            return (line,)

        with TemporaryDirectory() as folder:
            controller = plot_create_gif_video_slider(
                figure,
                3,
                update,
                interactive_slider=True,
                save_individual_frames=folder,
            )
            controller.set_frame(2)
            self.assertEqual(controller.current_frame, 2)
            self.assertEqual(len(list(Path(folder).glob("frame_*.png"))), 3)
            controller.figure.canvas.draw()

    def test_public_wrapper_aliases_are_callable_end_to_end(self) -> None:
        """Wrapper names are exported functions, not only dispatch strings."""

        scalar = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.2) ** 2,
            np.array([0.8]),
            np.array([0.0]),
            np.array([1.0]),
        )
        local = optimization_constrained_local_wrapper(scalar, options={"maxiter": 5})
        genetic = optimization_genetic_algorithm_wrapper(
            scalar,
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=4,
                generator=default_rng(70),
            ),
        )
        pattern = optimization_pattern_search_wrapper(
            scalar, options=PatternSearchOptions(max_iterations=1)
        )
        multi = OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
            np.array([[0.0], [1.0]]),
            np.array([0.0]),
            np.array([1.0]),
        )
        pareto = optimization_pareto_search_wrapper(
            multi,
            options=ParetoSearchOptions(
                max_iterations=1,
                population_size=4,
                generator=default_rng(71),
            ),
        )
        self.assertTrue(np.isfinite(local.objective_value))
        self.assertTrue(np.isfinite(genetic.objective_value))
        self.assertTrue(np.isfinite(pattern.objective_value))
        self.assertEqual(pareto.pareto_objectives.shape[1], 2)


class CompletionRegressionTests(unittest.TestCase):
    """Cover restored public workflows and option routes."""

    def test_sampling_injection_receives_remaining_count_and_vectorizes_default_batch(
        self,
    ) -> None:
        """Custom sampling options are forwarded and unthresholded work uses one call."""

        observed: list[object] = []

        def objective(points: np.ndarray) -> np.ndarray:
            observed.append(("objective", points.shape[0]))
            return points[:, 0] ** 2

        def sampler(
            _problem: OptimizationProblem,
            count: int,
            _generator: object,
            options: object,
        ) -> np.ndarray:
            observed.append((count, options))
            return np.array([[-1.0], [0.0], [1.0]])

        problem = OptimizationProblem.from_bounds(
            objective,
            np.array([0.5]),
            np.array([-2.0]),
            np.array([2.0]),
        )
        result = sampling_optimization(
            problem,
            options=SamplingOptions(
                max_evaluations=4,
                sampling_function=sampler,
                sampling_options={"offset": 2},
            ),
        )
        self.assertEqual(observed, [(3, {"offset": 2}), ("objective", 4)])
        self.assertEqual(result.n_iterations, 1)
        assert_allclose(result.point, np.array([0.0]))

    def test_custom_solver_supports_function_call_style_and_option_forwarding(self) -> None:
        """Native dispatch can adapt typed problems to constrained function signatures."""

        observed: list[object] = []

        def custom_solver(
            objective: object,
            initial: np.ndarray,
            lower: np.ndarray,
            upper: np.ndarray,
            constraints: object,
            marker: str,
            *,
            options: object,
        ) -> object:
            observed.extend((objective, initial.copy(), lower.copy(), upper.copy(), constraints))
            observed.extend((marker, options))
            return sampling_optimization(
                problem,
                options=SamplingOptions(points=np.array([[0.0], [1.0]])),
            )

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
        )
        result = solve(
            problem,
            custom_solver,
            call_style="constrained",
            solver_arguments=("payload",),
            options={"limit": 3},
        )
        self.assertEqual(observed[-2:], ["payload", {"limit": 3}])
        assert_allclose(result.point, np.array([0.0]))

    def test_wrappers_restore_feasible_start_logging_and_two_phase_result(self) -> None:
        """SLSQP receives a feasible start and the combined workflow retains both phases."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.25) ** 2,
            np.array([0.9]),
            np.array([0.0]),
            np.array([1.0]),
        )
        local = optimization_constrained_local_wrapper(
            problem,
            log_evaluations=True,
            inequality_matrix=np.array([[1.0]]),
            inequality_rhs=np.array([0.8]),
            options={"maxiter": 50},
        )
        self.assertIsNotNone(local.objective_log)
        self.assertLessEqual(local.point[0], 0.8 + 1e-6)

        constrained = OptimizationProblem.from_bounds(
            problem.objective,
            np.array([0.9]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
        )
        combined = optimization_pattern_search_local_wrapper(
            constrained,
            pattern_search_options=PatternSearchOptions(max_iterations=4),
            local_solver_options={"maxiter": 50},
            log_evaluations=True,
        )
        self.assertIsInstance(combined, SequentialOptimizationResult)
        self.assertIsNotNone(combined.objective_log)
        self.assertTrue(np.isfinite(combined.search_result.objective_value))
        self.assertTrue(np.isfinite(combined.refinement_result.objective_value))
        self.assertAlmostEqual(combined.objective_value, 0.0, places=6)

    def test_pattern_search_wrapper_accepts_linear_constraint_kwargs(self) -> None:
        """The pattern-search wrapper accepts the constraint keywords of its sibling wrappers."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.9) ** 2,
            np.array([0.1]),
            np.array([0.0]),
            np.array([1.0]),
        )
        constrained = optimization_pattern_search_wrapper(
            problem,
            options=PatternSearchOptions(max_iterations=40, initial_mesh_size=0.25),
            inequality_matrix=np.array([[1.0]]),
            inequality_rhs=np.array([0.5]),
        )
        self.assertLessEqual(constrained.point[0], 0.5 + 1e-6)

    def test_performance_score_forwards_score_options_to_deficit_to_label_score(self) -> None:
        """A custom score_bad callback replaces the default aggregation."""

        class Evaluator:
            def evaluate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
                performance = (samples[:, [0]] - 0.5) ** 2 - 0.1
                physical = samples[:, [0]] - 0.75
                return performance, physical, None

        calls: list[np.ndarray] = []

        def score_bad(violated: np.ndarray, _weights: np.ndarray) -> np.ndarray:
            calls.append(violated.copy())
            return np.sum(violated, axis=1) * 100.0

        result = optimize_performance_score(
            Evaluator(),
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            score_bad=score_bad,
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.0], [0.5], [1.0]])),
        )
        assert_allclose(result.design, np.array([0.5]))
        self.assertTrue(calls)

    def test_public_constraint_convergence_penalty_and_mma_helpers(self) -> None:
        """Previously absorbed helper APIs keep their behavioral contracts."""

        inequality, equality, single = evaluate_optimization_constraint(
            lambda points, offset: points[:, [0]] - offset,
            np.array([[0.0], [2.0]]),
            1.0,
        )
        assert_allclose(inequality, np.array([[-1.0], [1.0]]))
        self.assertEqual(equality.shape, (2, 0))
        self.assertTrue(single)
        self.assertEqual(penalty_factor_update(10.0, 5.0, 4), 2.5)
        state = (
            np.array([0.0]),
            np.array([1.0]),
            1.0,
            1.0 + 1e-7,
            np.array([[0.0], [1.0]]),
            np.array([[0.1], [0.9]]),
            np.array([1.0, 1.0 + 1e-7]),
            np.array([1.2, 1.3]),
        )
        self.assertTrue(convergence_criterion_max_population_variance(*state))
        self.assertTrue(convergence_criterion_optimum_candidate_variance(*state))

        subproblem = mma_subproblem(
            np.array([0.5]),
            np.array([[1.0]]),
            np.array([[1.0]]),
            np.array([0.0]),
            np.array([-2.0]),
            np.array([2.0]),
            np.array([-1.0]),
            np.array([1.0]),
            optimization_options={"maxiter": 50, "ftol": 1e-12},
        )
        self.assertAlmostEqual(subproblem.point[0], 0.0, places=5)

    def test_callback_lp_qp_facades_and_history_controls(self) -> None:
        """Function-based LP/QP routes recover coefficients and expose tableau policies."""

        linear = optimization_linear_programming(
            lambda points: points[:, 0],
            np.array([0.0]),
            np.array([0.0]),
            np.array([2.0]),
            lambda points: 1.0 - points[:, [0]],
        )
        self.assertAlmostEqual(linear.point[0], 1.0, places=7)
        quadratic = optimization_quadratic_programming(
            lambda points: (points[:, 0] - 1.5) ** 2,
            np.array([0.0]),
            np.array([-2.0]),
            np.array([2.0]),
            options=ActiveSetOptions(save_tableau=False),
        )
        self.assertAlmostEqual(quadratic.point[0], 1.5, places=7)
        self.assertGreater(quadratic.n_iterations, 0)
        self.assertEqual(quadratic.history, ())

    def test_high_level_plot_options_style_save_and_close_locally(self) -> None:
        """Reusable plot options route styling and automatic figure export."""

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.array([1.0]),
            np.array([-2.0]),
            np.array([2.0]),
        )
        result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
        with TemporaryDirectory() as folder:
            plotted = plot_objective_value_progress_nd(
                result,
                plot_options=PlotOptions(
                    save_path=folder,
                    close_after_saving=True,
                    line_options={"color": "tab:red", "linewidth": 3.0},
                    axes_options={"title": "Progress"},
                    show_grid="minor",
                ),
            )
            self.assertTrue(Path(folder, "objective_progress.png").is_file())
            self.assertEqual(plotted.axes[0].lines[0].get_color(), "tab:red")
            self.assertFalse(plt.fignum_exists(plotted.figure.number))


if __name__ == "__main__":
    unittest.main()
