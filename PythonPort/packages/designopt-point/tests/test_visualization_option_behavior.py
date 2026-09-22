"""Behavioral and option tests for optimization visualization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.point.plotting import (
    AnimationController,
    AnimationOptions,
    ProgressStyleOptions,
    SliderOptions,
    plot_constraint_optimization_progress,
    plot_create_gif_video_slider,
    plot_line_search,
    plot_objective_value_progress_nd,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
    plot_population_progress,
)
from designopt.point.problem import (
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import (
    ConstrainedIteration,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    LineSearchIteration,
    LineSearchResult,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)


def _quadratic_problem(dimension: int, *, constrained: bool = False) -> OptimizationProblem:
    """Create a deterministic bounded quadratic problem."""

    constraints = None
    if constrained:
        constraints = NonlinearConstraints(
            inequality=lambda points: points[:, [0]] + points[:, [1]] - 0.75,
            equality=lambda points: points[:, [0]] - points[:, [1]],
        )
    return OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.8),
        -np.ones(dimension),
        np.ones(dimension),
        constraints=constraints,
    )


def _gradient_result(
    dimension: int = 2, *, unavailable_objective: bool = False
) -> GradientOptimizationResult:
    """Create a two-step gradient result with a retained line search."""

    problem = _quadratic_problem(dimension)
    initial = np.full(dimension, 0.8)
    first = np.full(dimension, 0.5)
    second = np.full(dimension, 0.2)
    line_iterations = (
        LineSearchIteration(
            iteration=1,
            search_type="Bracketing",
            step_size=0.0,
            point=initial,
            objective=float(np.sum(initial**2)),
            working_interval=(0.0, 1.0),
        ),
        LineSearchIteration(
            iteration=2,
            search_type="Sectioning",
            step_size=0.5,
            point=first,
            objective=None if unavailable_objective else float(np.sum(first**2)),
            working_interval=(0.0, 1.0),
        ),
    )
    line_search = LineSearchResult(step_size=0.5, iterations=line_iterations, converged=True)
    history = (
        GradientIteration(
            iteration=1,
            starting_point=initial,
            point=first,
            objective_value=float(np.sum(first**2)),
            gradient=2.0 * initial,
            search_direction=2.0 * (first - initial),
            step_size=0.5,
            line_search=line_search,
        ),
        GradientIteration(
            iteration=2,
            starting_point=first,
            point=second,
            objective_value=float(np.sum(second**2)),
            gradient=2.0 * first,
            search_direction=2.0 * (second - first),
            step_size=0.5,
            line_search=line_search,
        ),
    )
    return GradientOptimizationResult(
        problem=problem,
        point=second,
        objective_value=float(np.sum(second**2)),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=2,
        counts=EvaluationCounts(objective=5, gradient=2),
        initial_point=initial,
        initial_objective_value=float(np.sum(initial**2)),
        history=history,
    )


def _population_result(dimension: int = 3) -> PopulationOptimizationResult:
    """Create a deterministic two-generation population result."""

    problem = _quadratic_problem(dimension)
    initial = np.vstack(
        (np.linspace(0.2, 0.8, dimension), np.zeros(dimension), np.linspace(-0.6, -0.2, dimension))
    )
    first = 0.5 * initial
    second = 0.25 * initial
    first_objective = np.sum(first**2, axis=1)
    second_objective = np.sum(second**2, axis=1)
    history = (
        PopulationIteration(
            iteration=1,
            point=first[1],
            objective_value=0.0,
            population=first,
            population_objectives=first_objective,
        ),
        PopulationIteration(
            iteration=2,
            point=second[1],
            objective_value=0.0,
            population=second,
            population_objectives=second_objective,
        ),
    )
    return PopulationOptimizationResult(
        problem=problem,
        point=second[1],
        objective_value=0.0,
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=2,
        counts=EvaluationCounts(objective=9),
        initial_point=initial[0],
        initial_objective_value=float(np.sum(initial[0] ** 2)),
        history=history,
        initial_population=initial,
        initial_population_objectives=np.sum(initial**2, axis=1),
        final_population=second,
        final_population_objectives=second_objective,
    )


def _constrained_result() -> GradientOptimizationResult:
    """Create a constrained two-dimensional path."""

    problem = _quadratic_problem(2, constrained=True)
    initial = np.array([0.8, 0.8])
    first = np.array([0.5, 0.4])
    second = np.array([0.2, 0.2])
    values = (
        ConstraintValues(np.array([[0.15]]), np.array([[0.1]])),
        ConstraintValues(np.array([[-0.35]]), np.array([[0.0]])),
    )
    history = tuple(
        ConstrainedIteration(
            iteration=index,
            point=point,
            objective_value=float(np.sum(point**2)),
            constraints=constraint,
        )
        for index, (point, constraint) in enumerate(
            zip((first, second), values, strict=True), start=1
        )
    )
    return GradientOptimizationResult(
        problem=problem,
        point=second,
        objective_value=float(np.sum(second**2)),
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="fixture",
        n_iterations=2,
        counts=EvaluationCounts(objective=3, constraints=3),
        initial_point=initial,
        initial_objective_value=float(np.sum(initial**2)),
        history=history,
    )


class VisualizationOptionBehaviorTests(unittest.TestCase):
    """Exercise every behavioral visualization option family."""

    def setUp(self) -> None:
        """Close figures created by each test."""

        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this test."""

        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_common_animator_controls_frames_slider_geometry_and_exports(self) -> None:
        """Selected frames export and the slider initializes at the final frame."""

        figure = Figure()
        axis = figure.subplots()
        (line,) = axis.plot([], [])

        def update(frame: int) -> tuple[Artist, ...]:
            line.set_data(np.arange(frame + 1), np.arange(frame + 1) ** 2)
            return (line,)

        with TemporaryDirectory() as folder:
            controller = plot_create_gif_video_slider(
                figure,
                3,
                update,
                animation_options=AnimationOptions(
                    slider=SliderOptions(left=0.2, bottom=0.02, width=0.6, height=0.05),
                    individual_frames_path=folder,
                    selected_frames=(0, 2),
                    frame_filename="iteration_{frame:02d}.png",
                    frame_save_options={"facecolor": "white"},
                    dpi=72,
                ),
                figure_size_inches=(6.0, 4.0),
            )
            self.assertEqual(controller.current_frame, 2)
            self.assertEqual(controller.export_frames, (0, 2))
            assert controller.slider is not None
            np.testing.assert_allclose(
                controller.slider.ax.get_position().bounds, [0.2, 0.02, 0.6, 0.05]
            )
            self.assertEqual(controller.slider.val, 2)
            self.assertEqual(
                sorted(path.name for path in Path(folder).glob("*.png")),
                ["iteration_00.png", "iteration_02.png"],
            )
            np.testing.assert_allclose(figure.get_size_inches(), [6.0, 4.0])
            self.assertIn("<script", controller.animation.to_jshtml())

    def test_population_progress_uses_all_ordered_pairs_and_style_overrides(self) -> None:
        """Three variables produce six current/next-population projections."""

        result = _population_result()
        names = ("length", "width", "height")
        plotted = plot_population_progress(
            result,
            show_contour=False,
            include_legend=False,
            variable_names=names,
            style_options=ProgressStyleOptions(
                current_population={"marker": "o", "color": "magenta", "gid": "current"},
                next_population={"marker": "x", "color": "cyan", "gid": "next"},
            ),
        )
        self.assertNotIsInstance(plotted, AnimationController)
        assert not isinstance(plotted, AnimationController)
        for first, first_name in enumerate(names):
            for second, second_name in enumerate(names):
                if first == second:
                    continue
                axis = next(
                    axis
                    for axis in plotted.axes
                    if (axis.get_xlabel(), axis.get_ylabel()) == (first_name, second_name)
                )
                for identifier, expected in (
                    ("current", result.history[-2].population),
                    ("next", result.history[-1].population),
                ):
                    artist = next(item for item in axis.collections if item.get_gid() == identifier)
                    np.testing.assert_allclose(
                        artist.get_offsets(), expected[:, [first, second]], atol=1e-12
                    )
        np.testing.assert_allclose(plotted.axes[0].get_xlim(), [-1.0, 1.0])
        np.testing.assert_allclose(plotted.axes[0].get_ylim(), [-1.0, 1.0])

    def test_result_dashboard_controls_surface_constraints_layout_and_renderer(self) -> None:
        """Independent surface/constraint gates and stairs rendering remain available."""

        result = _gradient_result()
        called = 0

        def constraints(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal called
            called += 1
            return points[:, [0]] - 0.25, points[:, [1]] + 0.25

        constrained = plot_point_optimization_results(
            result,
            show_contour=False,
            show_surface=False,
            show_constraints=True,
            constraints=constraints,
            contour_resolution=8,
            line_type="stairs",
            subplot_structure="vertical",
        )
        self.assertGreater(called, 0)
        self.assertTrue(
            any(line.get_drawstyle() == "steps-post" for line in constrained.axes[0].lines)
        )
        self.assertTrue(constrained.axes[-1].collections)

        surface = plot_point_optimization_results(
            result,
            show_contour=False,
            show_surface=True,
            show_surface_scatter=True,
            show_constraints=False,
            contour_resolution=8,
        )
        surface_axes = [axis for axis in surface.axes if isinstance(axis, Axes3D)]
        self.assertTrue(surface_axes)
        self.assertTrue(all(axis.collections for axis in surface_axes))

    def test_objective_progress_exposes_axis_arrow_renderer_and_animation_policies(self) -> None:
        """Pairwise progress accepts native behavior and algorithm style controls."""

        result = _population_result()
        plotted = plot_objective_value_progress_nd(
            result,
            show_contour=False,
            include_legend=False,
            arrow_scale=0.05,
            line_type="stairs",
            style_options=ProgressStyleOptions(
                path={"color": "magenta"},
                direction_arrow={"color": "cyan"},
            ),
        )
        self.assertNotIsInstance(plotted, AnimationController)
        assert not isinstance(plotted, AnimationController)
        self.assertTrue(
            any(line.get_color() == "magenta" for axis in plotted.axes for line in axis.lines)
        )
        self.assertTrue(
            any(line.get_drawstyle() == "steps-post" for line in plotted.axes[-1].lines)
        )

        animated = plot_objective_value_progress_nd(
            result,
            show_contour=False,
            include_arrow=False,
            include_legend=False,
            animate=True,
            animation_options=AnimationOptions(
                slider=SliderOptions(initial_frame="first"), selected_frames=(0, 2)
            ),
        )
        self.assertIsInstance(animated, AnimationController)
        assert isinstance(animated, AnimationController)
        self.assertEqual(animated.current_frame, 0)
        animated.set_frame(2)
        self.assertEqual(animated.current_frame, 2)
        animated.figure.canvas.draw()

    def test_gradient_progress_supports_spatial_vectors_and_slider_updates(self) -> None:
        """Three-dimensional arrows and path lines retain their third coordinate."""

        result = _gradient_result(3)
        animated = plot_point_gradient_progress(
            result,
            arrow_scale=0.1,
            show_contour=False,
            animate=True,
            animation_options=AnimationOptions(slider=SliderOptions(initial_frame="first")),
        )
        self.assertIsInstance(animated, AnimationController)
        assert isinstance(animated, AnimationController)
        spatial_axes = [axis for axis in animated.figure.axes if isinstance(axis, Axes3D)]
        self.assertTrue(spatial_axes)
        animated.set_frame(1)
        self.assertEqual(animated.current_frame, 1)
        self.assertTrue(
            any(len(line.get_data_3d()[2]) == 2 for axis in spatial_axes for line in axis.lines)
        )
        animated.figure.canvas.draw()

    def test_constraint_progress_plots_boundaries_path_and_animation_state(self) -> None:
        """Constraint boundaries and method titles update with the selected frame."""

        result = _constrained_result()
        static = plot_constraint_optimization_progress(
            result,
            optimization_method="Contract method",
            contour_resolution=8,
            show_contour=False,
        )
        self.assertNotIsInstance(static, AnimationController)
        assert not isinstance(static, AnimationController)
        self.assertTrue(any(axis.collections for axis in static.axes))

        animated = plot_constraint_optimization_progress(
            result,
            optimization_method="Contract method",
            contour_resolution=8,
            show_contour=False,
            animate=True,
            animation_options=AnimationOptions(slider=SliderOptions(initial_frame="first")),
        )
        self.assertIsInstance(animated, AnimationController)
        assert isinstance(animated, AnimationController)
        animated.set_frame(2)
        self.assertEqual(animated.current_frame, 2)
        self.assertIn("<script", animated.animation.to_jshtml())

    def test_line_search_converts_unavailable_objectives_and_exposes_trace_options(self) -> None:
        """Unavailable objective samples become NaN instead of object-typed plot data."""

        result = _gradient_result(unavailable_objective=True)
        basic = plot_line_search(result, 0)
        plotted_values = [
            np.asarray(line.get_ydata(), dtype=np.float64) for line in basic.axes[0].lines
        ]
        self.assertTrue(any(np.isnan(values).any() for values in plotted_values))

        plotted = plot_point_line_search_progress(
            result,
            0,
            plot_objective_value_along_line=True,
            objective_value_along_line_discretization=8,
            pause_between_frames=False,
            style_options=ProgressStyleOptions(
                line_search_curve={"color": "magenta"},
                accepted_point={"marker": "s"},
            ),
        )
        self.assertNotIsInstance(plotted, AnimationController)
        assert not isinstance(plotted, AnimationController)
        self.assertTrue(any(line.get_color() == "magenta" for line in plotted.axes[0].lines))

    def test_contour_reuses_axes_and_controls_colorbar_aspect_and_limits(self) -> None:
        """Contour display policies work on a caller-owned figure."""

        problem = _quadratic_problem(2)
        figure = Figure()
        axis = figure.subplots()
        plotted = plot_point_optimization_contour_2d(
            problem.objective,
            problem.bounds,
            figure=figure,
            grid_relative_step_size=0.25,
            contour_levels=4,
            show_colorbar=False,
            equal_aspect=False,
            show_grid=False,
        )
        self.assertIs(plotted.axes[0], axis)
        self.assertTrue(all(item is axis for item in figure.axes))
        np.testing.assert_allclose(axis.get_xlim(), [-1.0, 1.0])
        self.assertFalse(any(line.get_visible() for line in axis.get_xgridlines()))

    def test_typed_option_validation_rejects_invalid_policies(self) -> None:
        """Slider, frame, renderer, and line-discretization policies fail clearly."""

        with self.assertRaisesRegex(ValueError, "fit"):
            SliderOptions(left=0.8, width=0.4)
        with self.assertRaisesRegex(ValueError, "replacement"):
            AnimationOptions(frame_filename="frame.png")
        with self.assertRaisesRegex(ValueError, "line_type"):
            plot_point_optimization_results(
                _gradient_result(),
                show_contour=False,
                show_surface=False,
                line_type="invalid",  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, ">= 2"):
            plot_point_line_search_progress(
                _gradient_result(), objective_value_along_line_discretization=1
            )


if __name__ == "__main__":
    unittest.main()
