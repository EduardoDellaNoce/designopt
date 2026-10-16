"""Check high-level point workflows, workflow options, and result visualization.

Controlled problems test constraint composition, integer projection, and mapped design
reconstruction.
Python pattern and Pareto searches retain their observed decisions and feasible results.
Caller-supplied callbacks expose option forwarding. Plot checks use recorded values and public
Matplotlib
data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.contour import QuadContourSet
from numpy.random import default_rng
from numpy.testing import assert_allclose
from PIL import Image
from point_plot_assertions import assert_xy_data, contour_vertices

from designopt.point import (
    ActiveSetOptions,
    BayesianOptions,
    ConstraintLogger,
    DifferentialEvolutionOptions,
    FeasibleStartOptions,
    GeneticAlgorithmOptions,
    LinearConstraints,
    LocalOptions,
    MmaOptions,
    MultiobjectiveOptimizationResult,
    NonlinearConstraints,
    ObjectiveEvaluator,
    ObjectiveLogger,
    OptimizationProblem,
    OptimizationResult,
    ParetoSearchOptions,
    ParticleSwarmOptions,
    PatternSearchOptions,
    PlotOptions,
    PopulationState,
    ProgressStyleOptions,
    SamplingOptions,
    SequentialOptimizationResult,
    SlpOptions,
    SqpOptions,
    best_objective_change,
    differential_evolution,
    evaluate_optimization_constraint,
    genetic_algorithm,
    mma_subproblem,
    nondominated_mask,
    nonlinear_constraint_violation,
    optimization_linear_programming,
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
    population_objective_range,
    sampling_optimization,
    sequential_linear_programming,
    solve,
    steepest_descent,
)
from designopt.point.workflow_logging import ObjectiveLog


class OptionValidationTests(unittest.TestCase):
    """Check invalid iteration and tolerance controls before solver execution."""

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
    """Check constraint composition, integer designs, and solver selection."""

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

        observed = []

        def objective(points: np.ndarray) -> np.ndarray:
            """Retain every evaluated candidate before computing its analytic loss."""
            observed.append(points.copy())
            return (points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2

        problem = OptimizationProblem.from_bounds(
            objective,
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
        assert_allclose(
            result.final_population[:, 0],
            np.rint(result.final_population[:, 0]),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertTrue(observed)
        populations = [*observed, result.initial_population, result.final_population]
        for record in result.history:
            populations.extend((record.population, record.offspring, record.mutated))
        for population in populations:
            assert_allclose(population[:, 0], np.rint(population[:, 0]), rtol=0.0, atol=1e-12)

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
        """differential evolution (DE) exposes fixed sampling and convergence extension
        points.
        """

        sample_payloads = []
        convergence_payloads = []

        def sampler(
            problem: OptimizationProblem,
            size: int,
            _generator: object,
            payload: object,
        ) -> np.ndarray:
            sample_payloads.append(payload)
            values = np.linspace(problem.bounds.lower[0], problem.bounds.upper[0], size)
            return values.reshape(-1, 1)

        def convergence(state: PopulationState, *, limit: int) -> bool:
            convergence_payloads.append((state.iteration, limit))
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
        self.assertTrue(sample_payloads)
        self.assertTrue(all(payload == {"phase": "initial"} for payload in sample_payloads))
        self.assertTrue(convergence_payloads)
        self.assertTrue(
            all(iteration == 1 and limit == 1 for iteration, limit in convergence_payloads)
        )
        assert_allclose(np.sort(result.initial_population[:, 0]), [-1.0, 0.0, 0.5, 1.0], atol=1e-12)

    def test_custom_convergence_criterion_reads_population_state_and_stops_the_run(
        self,
    ) -> None:
        """A criterion receives read-only generation state and its true result stops the run."""

        states: list[PopulationState] = []

        def stop_at_second_generation(state: PopulationState) -> bool:
            states.append(state)
            return state.iteration == 2

        problem = OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2,
            np.empty((0, 1)),
            np.array([-1.0]),
            np.array([1.0]),
        )
        result = differential_evolution(
            problem,
            options=DifferentialEvolutionOptions(
                max_iterations=10, population_size=4, generator=default_rng(11)
            ),
            convergence_function=stop_at_second_generation,
        )
        self.assertEqual(result.n_iterations, 2)
        self.assertTrue(result.success)
        self.assertEqual([state.iteration for state in states], [1, 2])
        first, second = states
        assert_allclose(second.population, result.final_population, atol=1e-12)
        assert_allclose(
            second.objective_value_population, result.final_population_objectives, atol=1e-12
        )
        assert_allclose(second.population_previous, first.population, atol=1e-12)
        assert_allclose(
            second.objective_value_population_previous,
            first.objective_value_population,
            atol=1e-12,
        )
        assert_allclose(second.optimum_candidate, result.point, atol=1e-12)
        self.assertAlmostEqual(second.optimum_objective_value, result.objective_value, delta=1e-12)
        assert_allclose(second.optimum_candidate_previous, first.optimum_candidate, atol=1e-12)
        self.assertAlmostEqual(
            second.optimum_objective_value_previous, first.optimum_objective_value, delta=1e-12
        )
        # The best scalar is the minimum of the current population scalars.
        self.assertAlmostEqual(
            second.optimum_objective_value,
            float(np.min(second.objective_value_population)),
            delta=1e-12,
        )
        self.assertFalse(second.population.flags.writeable)


class LoggingAndWorkflowTests(unittest.TestCase):
    """Check logger independence and full-design reconstruction in mapped workflows."""

    def test_instance_loggers_preserve_exact_calls_and_flattened_history(self) -> None:
        """Independent logger instances retain separate call histories."""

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

    def test_nonlinear_violation_combines_positive_inequalities_and_equality_residuals(
        self,
    ) -> None:
        """Positive inequality residuals contribute linear violations. Equality residuals contribute
        weighted squares.
        """

        constraints = NonlinearConstraints(
            combined=lambda points: (points[:, [0]] - 1.0, points[:, [1]] - 2.0)
        )
        values = nonlinear_constraint_violation(
            np.array([[3.0, 5.0], [0.0, 2.0]]),
            constraints,
            equality_penalty_factor=10.0,
        )
        assert_allclose(values, np.array([92.0, 0.0]))

    def test_quantities_of_interest_restores_fixed_variables_in_batch_mapping(self) -> None:
        """Reduced sample rows reconstruct fixed coordinates before model evaluation."""

        class Mapping:
            def __init__(self) -> None:
                self.samples = []

            def response(
                self, samples: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
                self.samples.append(samples.copy())
                return samples[:, [1]], np.empty((samples.shape[0], 0)), None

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
        assert_allclose(np.vstack(mapping.samples), [[5.0, -1.0], [5.0, 1.0]], atol=1e-12)
        self.assertEqual(result.number_of_evaluations, 2)

    def test_performance_score_uses_physical_deficits_as_constraints(self) -> None:
        """The score workflow returns the best physically feasible sampled design."""

        class Evaluator:
            def evaluate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
                performance = -samples[:, [0]] - 1.0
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
        self.assertAlmostEqual(result.objective, -1.5)
        self.assertTrue(result.optimization.success)
        assert_allclose(
            result.optimization.evaluated_constraints.inequality[:, 0],
            [-0.75, -0.25, 0.25],
            atol=1e-12,
        )
        np.testing.assert_array_equal(
            result.optimization.evaluated_constraints.feasible(), [True, True, False]
        )


class PatternAndParetoSearchTests(unittest.TestCase):
    """Check Python pattern search and nondominated archive behavior."""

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
        for record in result.history:
            self.assertGreater(len(record.poll_points), 0)
            self.assertEqual(len(record.poll_points), len(record.poll_objectives))
            assert_allclose(
                record.poll_objectives, (record.poll_points[:, 0] - 0.3) ** 2, atol=1e-12
            )
            self.assertTrue(np.all(problem.bounds.contains(record.poll_points)))

    def test_pattern_search_uses_feasibility_first_ordering(self) -> None:
        """An infeasible objective minimizer yields to a feasible bounded point.

        Feasible candidates outrank infeasible candidates before objective values are compared.
        """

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


class VisualizationAndWorkflowSurfaceTests(unittest.TestCase):
    """Check plot functions and solver workflow options through observed results."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        existing_figures = set(plt.get_fignums())
        self.addCleanup(
            lambda: tuple(plt.close(number) for number in set(plt.get_fignums()) - existing_figures)
        )

    def test_scalar_contour_progress_gradient_and_line_search_surfaces(self) -> None:
        """Scalar plotters retain trajectory, objective, contour and trial associations."""
        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.25) ** 2 + (points[:, 1] + 0.1) ** 2,
            [0.8, 0.8],
            [-1.0, -1.0],
            [1.0, 1.0],
        )
        result = steepest_descent(problem, options=LocalOptions(max_iterations=2))
        styles = ProgressStyleOptions(
            path={"gid": "trajectory"},
            objective_line={"gid": "objective"},
            line_search_curve={"gid": "trial-curve"},
        )
        dashboard = plot_point_optimization_results(
            result, show_surface=False, style_options=styles
        )
        assert_xy_data(dashboard.axes, "trajectory", result.point_history)
        contour = plot_point_optimization_contour_2d(
            problem.objective,
            problem.bounds,
            contour_levels=(0.25,),
            grid_relative_step_size=0.02,
            show_colorbar=False,
        )
        vertices = contour_vertices(contour.axes)
        self.assertTrue(
            all(
                artist.colorbar is None
                for axis in contour.axes
                for artist in axis.collections
                if isinstance(artist, QuadContourSet)
            )
        )
        # For grid spacing 0.04, linear contour interpolation has quadratic error no greater than
        # 0.0008.
        assert_allclose(
            (vertices[:, 0] - 0.25) ** 2 + (vertices[:, 1] + 0.1) ** 2, 0.25, atol=1e-3, rtol=0.0
        )
        for plotter in (plot_objective_value_progress_2d, plot_objective_value_progress_nd):
            plotted = plotter(result, show_contour=False, style_options=styles)
            assert_xy_data(plotted.axes, "trajectory", result.point_history)
            assert_xy_data(
                plotted.axes,
                "objective",
                np.column_stack(
                    (
                        [0, *(record.iteration for record in result.history)],
                        result.objective_history,
                    )
                ),
            )
        gradient = plot_point_gradient_progress(result, show_contour=False, style_options=styles)
        assert_xy_data(gradient.axes, "trajectory", result.point_history)
        line_search = plot_point_line_search_progress(result, style_options=styles)
        curves = [
            line
            for axis in line_search.axes
            for line in axis.lines
            if line.get_gid() == "trial-curve"
        ]
        self.assertTrue(curves)
        record = result.history[-1]
        for curve in curves:
            alpha = np.asarray(curve.get_xdata())
            self.assertGreater(alpha.size, 0)
            points = record.starting_point + alpha[:, None] * record.search_direction
            assert_allclose(
                curve.get_ydata(),
                (points[:, 0] - 0.25) ** 2 + (points[:, 1] + 0.1) ** 2,
                atol=1e-10,
                rtol=1e-9,
            )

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
        objectives = constrained.objective_history[1:]
        self.assertTrue(
            any(
                np.asarray(line.get_ydata()).shape == objectives.shape
                and np.allclose(line.get_ydata(), objectives, atol=1e-12)
                for axis in constraint_plot.axes
                for line in axis.lines
            )
        )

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
        styles = ProgressStyleOptions(
            current_population={"gid": "current"}, next_population={"gid": "next"}
        )
        static = plot_population_progress(population, show_contour=False, style_options=styles)
        assert_xy_data(static.axes, "current", population.history[-2].population)
        assert_xy_data(static.axes, "next", population.final_population)
        animation = plot_population_progress(
            population, animate=True, show_contour=False, style_options=styles
        )
        animation.set_frame(0)
        assert_xy_data(animation.figure.axes, "current", population.initial_population)
        assert_xy_data(animation.figure.axes, "next", population.history[0].population)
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
        multiobjective = plot_point_multiobjective_optimization_results(
            pareto,
            style_options=ProgressStyleOptions(
                objective_line={"gid": "front"}, optimum_candidate={"gid": "designs"}
            ),
        )
        order = np.argsort(pareto.pareto_objectives[:, 0])
        assert_xy_data(multiobjective.axes, "front", pareto.pareto_objectives[order])
        assert_xy_data(
            multiobjective.axes,
            "designs",
            np.column_stack((pareto.pareto_designs[:, 0], pareto.pareto_objectives[:, 0])),
        )

    def test_animation_controller_scrubs_and_exports_individual_frames(self) -> None:
        """The common animation helper synchronizes frames and writes Portable Network Graphics
        (PNG)
        snapshots.
        """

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
            assert_allclose(line.get_xdata(), [0.0, 1.0, 2.0], atol=1e-12)
            assert_allclose(line.get_ydata(), [0.0, 1.0, 2.0], atol=1e-12)
            controller.set_frame(0)
            assert_allclose(line.get_xdata(), [0.0], atol=1e-12)
            assert_allclose(line.get_ydata(), [0.0], atol=1e-12)
            paths = sorted(Path(folder).glob("frame_*.png"))
            self.assertEqual(len(paths), 3)
            pixels = []
            for path in paths:
                with Image.open(path) as image:
                    image.load()
                    self.assertGreater(image.width, 1)
                    self.assertGreater(image.height, 1)
                    pixels.append(np.array(image))
            self.assertFalse(np.array_equal(pixels[0], pixels[-1]))
            controller.figure.canvas.draw()

    def test_workflow_options_reach_each_named_solver(self) -> None:
        """Feasible-start and best-feasible options run the requested methods to the minimum."""

        scalar = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.2) ** 2,
            np.array([0.8]),
            np.array([0.0]),
            np.array([1.0]),
        )
        local = solve(
            scalar,
            "scipy-minimize",
            options={"maxiter": 50},
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )
        genetic = solve(
            replace(scalar, initial_design=np.array([[0.8], [0.2], [0.4], [0.6]])),
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(
                max_iterations=0,
                population_size=4,
                generator=default_rng(70),
            ),
            feasible_start=FeasibleStartOptions(),
        )
        pattern = solve(
            scalar,
            "pattern-search",
            options=PatternSearchOptions(max_iterations=50, mesh_tolerance=1e-5),
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )
        multi = OptimizationProblem.from_bounds(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2)),
            np.array([[0.0], [1.0]]),
            np.array([0.0]),
            np.array([1.0]),
        )
        pareto = solve(
            multi,
            "pareto-search",
            options=ParetoSearchOptions(
                max_iterations=1,
                population_size=4,
                generator=default_rng(71),
            ),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(pareto, MultiobjectiveOptimizationResult)
        for result in (local, genetic, pattern):
            assert isinstance(result, OptimizationResult)
            assert_allclose(result.point, [0.2], atol=2e-3, rtol=0.0)
            self.assertLess(result.objective_value, 4e-6)
        self.assertGreater(len(pareto.pareto_designs), 0)
        self.assertTrue(np.any(np.isclose(pareto.pareto_designs[:, 0], 0.0)))
        self.assertTrue(np.any(np.isclose(pareto.pareto_designs[:, 0], 1.0)))
        for first in pareto.pareto_objectives:
            self.assertFalse(
                any(
                    np.all(second <= first) and np.any(second < first)
                    for second in pareto.pareto_objectives
                )
            )


class CompletionRegressionTests(unittest.TestCase):
    """Check callback forwarding, feasible starts, and public workflow completion."""

    def test_sampling_injection_receives_remaining_count_and_vectorizes_default_batch(
        self,
    ) -> None:
        """Custom sampling options are forwarded and unthresholded work uses one call."""

        objective_batches = []
        sampling_requests = []

        def objective(points: np.ndarray) -> np.ndarray:
            objective_batches.append(points.copy())
            return points[:, 0] ** 2

        def sampler(
            _problem: OptimizationProblem,
            count: int,
            _generator: object,
            options: object,
        ) -> np.ndarray:
            sampling_requests.append((count, options))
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
        self.assertTrue(sampling_requests)
        self.assertTrue(
            all(count == 3 and payload == {"offset": 2} for count, payload in sampling_requests)
        )
        self.assertEqual([len(batch) for batch in objective_batches], [4])
        assert_allclose(
            np.sort(np.vstack(objective_batches)[:, 0]), [-1.0, 0.0, 0.5, 1.0], atol=1e-12
        )
        assert_allclose(result.evaluated_objectives, result.evaluated_points[:, 0] ** 2, atol=1e-12)
        self.assertEqual(result.n_iterations, 1)
        assert_allclose(result.point, np.array([0.0]))

    def test_custom_solver_supports_function_call_style_and_option_forwarding(self) -> None:
        """Dispatch converts problem records into the selected constrained solver parameter list."""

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
            observed.extend((marker, options))
            assert_allclose(initial, [[0.5]], atol=1e-12)
            assert_allclose(lower, [0.0], atol=1e-12)
            assert_allclose(upper, [1.0], atol=1e-12)
            assert_allclose(objective(np.array([[0.0], [1.0]])), [1.0, 0.0], atol=1e-12)
            assert_allclose(
                constraints.evaluate(np.array([[0.0], [1.0]])).inequality,
                [[-0.8], [0.2]],
                atol=1e-12,
            )
            forwarded = OptimizationProblem.from_bounds(
                objective, initial, lower, upper, constraints=constraints
            )
            return sampling_optimization(
                forwarded,
                options=SamplingOptions(points=np.array([[0.0], [1.0]])),
            )

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 1.0) ** 2,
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
        self.assertAlmostEqual(result.objective_value, 1.0)
        self.assertTrue(result.success)
        assert_allclose(result.evaluated_constraints.inequality, [[-0.8], [0.2]], atol=1e-12)

    def test_feasible_start_logging_and_refinement_retain_each_phase(self) -> None:
        """Sequential least squares programming (SLSQP) receives a feasible start, and the
        refinement workflow retains both phases.
        """

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.25) ** 2,
            np.array([0.9]),
            np.array([0.0]),
            np.array([1.0]),
            linear_constraints=LinearConstraints(1, [[1.0]], [0.8]),
        )
        local = solve(
            problem,
            "scipy-minimize",
            options={"maxiter": 50},
            log_evaluations=True,
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )
        assert isinstance(local, OptimizationResult)
        assert isinstance(local.objective_log, ObjectiveLog)
        self.assertIsNotNone(local.feasibility_result)
        self.assertLessEqual(local.point[0], 0.8 + 1e-6)
        self.assertLessEqual(local.initial_point[0], 0.8 + 1e-6)
        self.assertTrue(local.problem.bounds.contains(local.initial_point)[0])
        self.assertGreater(len(local.objective_log.samples), 0)

        constrained = OptimizationProblem.from_bounds(
            problem.objective,
            np.array([0.9]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.8),
        )
        combined = solve(
            constrained,
            "pattern-search",
            options=PatternSearchOptions(max_iterations=4),
            refinement="scipy-minimize",
            refinement_options={"maxiter": 50},
            log_evaluations=True,
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )
        assert isinstance(combined, SequentialOptimizationResult)
        self.assertIsNotNone(combined.objective_log)
        self.assertTrue(np.isfinite(combined.search_result.objective_value))
        self.assertTrue(np.isfinite(combined.refinement_result.objective_value))
        self.assertAlmostEqual(combined.objective_value, 0.0, places=6)
        assert_allclose(
            combined.refinement_result.initial_point, combined.search_result.point, atol=1e-6
        )
        self.assertLessEqual(
            combined.refinement_result.objective_value,
            combined.search_result.objective_value + 1e-6,
        )

    def test_pattern_search_workflow_stops_at_the_linear_constraint(self) -> None:
        """The minimum of (x - 0.9)**2 subject to x <= 0.5 is x = 0.5 with objective 0.16."""

        problem = OptimizationProblem.from_bounds(
            lambda points: (points[:, 0] - 0.9) ** 2,
            np.array([0.1]),
            np.array([0.0]),
            np.array([1.0]),
            linear_constraints=LinearConstraints(1, [[1.0]], [0.5]),
        )
        constrained = solve(
            problem,
            "pattern-search",
            options=PatternSearchOptions(max_iterations=40, initial_mesh_size=0.25),
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )
        assert isinstance(constrained, OptimizationResult)
        self.assertLessEqual(constrained.point[0], 0.5 + 1e-6)
        self.assertAlmostEqual(constrained.point[0], 0.5, delta=2e-3)
        self.assertAlmostEqual(constrained.objective_value, 0.16, delta=2e-3)

    def test_performance_score_forwards_score_options_to_deficit_to_label_score(self) -> None:
        """A custom score_bad callback replaces the default aggregation."""

        class Evaluator:
            def evaluate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
                performance = (samples[:, [0]] - 0.5) ** 2 + 0.1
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
        self.assertAlmostEqual(result.objective, 10.0)

    def test_constraint_callback_normalizes_residual_channels(self) -> None:
        """A single callback keeps residual rows and represents the absent equality output group."""

        inequality, equality, single = evaluate_optimization_constraint(
            lambda points, offset: points[:, [0]] - offset,
            np.array([[0.0], [2.0]]),
            1.0,
        )
        assert_allclose(inequality, np.array([[-1.0], [1.0]]))
        self.assertEqual(equality.shape, (2, 0))
        self.assertTrue(single)

    def test_penalty_factor_update_has_the_analytic_value(self) -> None:
        """Controlled penalty coefficients produce the documented update."""

        self.assertAlmostEqual(penalty_factor_update(10.0, 5.0, 4), 2.5, delta=1e-12)

    def test_population_convergence_distinguishes_stable_and_varying_objectives(self) -> None:
        """Population and optimum convergence predicates reject a materially varying state."""

        state = PopulationState(
            iteration=2,
            optimum_candidate=np.array([0.0]),
            optimum_candidate_previous=np.array([1.0]),
            optimum_objective_value=1.0,
            optimum_objective_value_previous=1.0 + 1e-7,
            population=np.array([[0.0], [1.0]]),
            population_previous=np.array([[0.1], [0.9]]),
            objective_value_population=np.array([1.0, 1.0 + 1e-7]),
            objective_value_population_previous=np.array([1.2, 1.3]),
        )
        self.assertTrue(population_objective_range(state))
        self.assertTrue(best_objective_change(state))
        varying = replace(
            state,
            optimum_objective_value_previous=2.0,
            objective_value_population=np.array([1.0, 2.0]),
        )
        self.assertFalse(population_objective_range(varying))
        self.assertFalse(best_objective_change(varying))

    def test_mma_subproblem_reaches_the_analytic_constrained_minimum(self) -> None:
        """A reciprocal inequality moves the separable subproblem minimizer to its boundary."""

        subproblem = mma_subproblem(
            np.array([0.9]),
            np.array([[1.0], [0.0]]),
            np.array([[1.0], [1.0]]),
            np.array([0.0, -0.4]),
            np.array([-2.0]),
            np.array([2.0]),
            np.array([-1.0]),
            np.array([1.0]),
            options=MmaOptions(tolerance=1e-12),
        )
        # f(x) = 1/(2-x) + 1/(x+2) increases for x > 0; 1/(x+2) - 0.4 <= 0 requires x >= 0.5.
        # The minimizer is x = 0.5 with f = 1/1.5 + 1/2.5 = 16/15; SLSQP meets it to 1e-9.
        self.assertTrue(subproblem.success)
        self.assertAlmostEqual(subproblem.point[0], 0.5, delta=1e-9)
        self.assertAlmostEqual(subproblem.objective_value, 16.0 / 15.0, delta=1e-9)

    def test_callback_lp_qp_facades_and_history_controls(self) -> None:
        """Callback-based linear and quadratic programs recover coefficients and apply requested
        history retention.
        """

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
