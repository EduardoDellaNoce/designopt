"""Check optimization plot options and rendered data against controlled histories.

Literal gradient, population, and constrained records provide known coordinates and vectors.
Contour geometry uses analytic residual levels. Spatial vectors use public axes projections.
Animation checks select frames and export images. Styles remain local to each figure.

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
from matplotlib.artist import Artist
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.testing import assert_allclose
from point_plot_assertions import assert_projected_vector, assert_xy_data, contour_vertices

from designopt.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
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
from designopt.point.plotting.base import _plot_contour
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
    """Create a repeatable bounded quadratic problem."""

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
    """Create a repeatable two-generation population result."""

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
    """Check plot configuration through rendered data and exported images."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close figures created by this test. Preserve figures present at setup."""

        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_contour_helper_retains_identifier_geometry_and_style(self) -> None:
        """Tagged and untagged contours retain analytic level geometry and styling."""

        coordinates = np.linspace(-1.0, 1.0, 5)
        x_grid, y_grid = np.meshgrid(coordinates, coordinates)
        for identifier in ("linear-boundary", None):
            with self.subTest(identifier=identifier):
                _, axis = plt.subplots()
                contour = _plot_contour(
                    axis,
                    x_grid,
                    y_grid,
                    x_grid + y_grid - 0.5,
                    levels=[0.0],
                    colors="purple",
                    linewidths=1.75,
                    gid=identifier,
                )
                self.assertEqual(contour.get_gid(), identifier)
                vertices = contour_vertices((axis,), identifier)
                assert_allclose(np.sum(vertices, axis=1), 0.5, atol=1e-12)
                assert_allclose(contour.get_edgecolors(), [to_rgba("purple")], atol=1e-12)
                assert_allclose(contour.get_linewidths(), [1.75], atol=1e-12)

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
            self.assertAlmostEqual(controller.slider.val, 2.0, delta=1e-12)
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
                    assert_xy_data((axis,), identifier, expected[:, [first, second]])
        np.testing.assert_allclose(plotted.axes[0].get_xlim(), [-1.0, 1.0])
        np.testing.assert_allclose(plotted.axes[0].get_ylim(), [-1.0, 1.0])

    def test_result_dashboard_controls_surface_constraints_layout_and_renderer(self) -> None:
        """Independent surface/constraint switches and stairs rendering remain available."""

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
            style_options=ProgressStyleOptions(
                inequality_constraint={"gid": "inequality", "colors": "purple", "linewidths": 1.75},
                equality_constraint={"gid": "equality", "colors": "orange", "linewidths": 2.5},
            ),
        )
        self.assertGreater(called, 0)
        self.assertTrue(
            any(line.get_drawstyle() == "steps-post" for line in constrained.axes[0].lines)
        )
        assert_allclose(contour_vertices(constrained.axes, "inequality")[:, 0], 0.25, atol=1e-12)
        assert_allclose(contour_vertices(constrained.axes, "equality")[:, 1], -0.25, atol=1e-12)
        for identifier, color, width in (
            ("inequality", "purple", 1.75),
            ("equality", "orange", 2.5),
        ):
            contours = [
                artist
                for axis in constrained.axes
                for artist in axis.collections
                if isinstance(artist, QuadContourSet) and artist.get_gid() == identifier
            ]
            self.assertTrue(contours)
            for contour in contours:
                assert_allclose(contour.get_edgecolors(), [to_rgba(color)], atol=1e-12)
                assert_allclose(contour.get_linewidths(), [width], atol=1e-12)
        self.assertFalse(any(isinstance(axis, Axes3D) for axis in constrained.axes))
        positions = [axis.get_subplotspec() for axis in constrained.axes]
        self.assertTrue(
            all(
                position.colspan.start == 0 and position.colspan.stop == 1 for position in positions
            )
        )
        self.assertEqual(len({position.rowspan.start for position in positions}), len(positions))

        surface_samples: list[np.ndarray] = []

        def surface_objective(points: np.ndarray) -> np.ndarray:
            """Retain supplied surface nodes and return their analytic heights."""
            surface_samples.append(points.copy())
            return np.sum(points**2, axis=1)

        surface_result = replace(
            result, problem=replace(result.problem, objective=surface_objective)
        )
        surface = plot_point_optimization_results(
            surface_result,
            show_contour=False,
            show_surface=True,
            show_surface_scatter=True,
            show_constraints=False,
            contour_resolution=8,
            style_options=ProgressStyleOptions(
                surface={"gid": "surface"}, surface_scatter={"gid": "history"}
            ),
        )
        surface_axes = [axis for axis in surface.axes if isinstance(axis, Axes3D)]
        self.assertTrue(surface_axes)
        surface.figure.canvas.draw()
        for axis in surface_axes:
            meshes = [artist for artist in axis.collections if artist.get_gid() == "surface"]
            self.assertTrue(meshes)
            self.assertTrue(
                all(isinstance(mesh, PolyCollection) and mesh.get_paths() for mesh in meshes)
            )
            nodes = np.vstack(surface_samples)
            mesh_projection = np.column_stack(
                proj3d.proj_transform(
                    nodes[:, 0], nodes[:, 1], np.sum(nodes**2, axis=1), axis.get_proj()
                )[:2]
            )
            rendered_vertices = np.vstack(
                [path.vertices for mesh in meshes for path in mesh.get_paths()]
            )
            self.assertTrue(np.all(np.isfinite(rendered_vertices)))
            for expected in mesh_projection:
                self.assertTrue(
                    np.any(np.all(np.isclose(rendered_vertices, expected, atol=1e-10), axis=1))
                )
            projected = np.column_stack(
                proj3d.proj_transform(
                    result.point_history[:, 0],
                    result.point_history[:, 1],
                    result.objective_history,
                    axis.get_proj(),
                )[:2]
            )
            # Public offsets for a three-dimensional scatter are projected display coordinates.
            # Depth sorting can change their order.
            assert_xy_data([axis], "history", projected)

    def test_objective_progress_accepts_11_variables(self) -> None:
        plotted = plot_objective_value_progress_nd(_gradient_result(11), contour_resolution=5)
        assert not isinstance(plotted, AnimationController)
        self.assertIsInstance(plotted.figure, Figure)
        plt.close(plotted.figure)

    def test_objective_progress_exposes_axis_arrow_renderer_and_animation_policies(self) -> None:
        """Pairwise progress accepts Python behavior and algorithm style controls."""

        result = _gradient_result()
        plotted = plot_objective_value_progress_nd(
            result,
            show_contour=False,
            include_legend=False,
            arrow_scale=0.05,
            line_type="stairs",
            style_options=ProgressStyleOptions(
                path={"color": "magenta", "gid": "trajectory"},
                direction_arrow={"color": "cyan", "gid": "step"},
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

        assert_xy_data(plotted.axes, "trajectory", [[0.8, 0.8], [0.5, 0.5], [0.2, 0.2]])
        arrows = [
            patch for axis in plotted.axes for patch in axis.patches if patch.get_gid() == "step"
        ]
        self.assertTrue(arrows)
        for arrow in arrows:
            self.assertTrue(arrow.get_visible())
            assert_allclose(arrow.get_facecolor(), to_rgba("cyan"), atol=1e-12)
        larger = plot_objective_value_progress_nd(
            result,
            show_contour=False,
            include_legend=False,
            arrow_scale=0.1,
            style_options=ProgressStyleOptions(direction_arrow={"gid": "step"}),
        )
        larger_arrows = [
            patch for axis in larger.axes for patch in axis.patches if patch.get_gid() == "step"
        ]
        self.assertTrue(larger_arrows)
        normal = np.array([1.0, -1.0]) / np.sqrt(2.0)
        small_width = np.ptp(arrows[0].get_path().vertices @ normal)
        large_width = np.ptp(larger_arrows[0].get_path().vertices @ normal)
        self.assertGreater(small_width, 0.0)
        self.assertAlmostEqual(large_width / small_width, 2.0, delta=1e-9)

        animated = plot_objective_value_progress_nd(
            result,
            show_contour=False,
            include_arrow=False,
            include_legend=False,
            animate=True,
            style_options=ProgressStyleOptions(
                path={"gid": "trajectory"}, direction_arrow={"gid": "step"}
            ),
            animation_options=AnimationOptions(
                slider=SliderOptions(initial_frame=0), selected_frames=(0, 2)
            ),
        )
        self.assertIsInstance(animated, AnimationController)
        assert isinstance(animated, AnimationController)
        self.assertEqual(animated.current_frame, 0)
        assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8]])
        self.assertFalse(
            any(
                patch.get_gid() == "step" for axis in animated.figure.axes for patch in axis.patches
            )
        )
        animated.set_frame(2)
        assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8], [0.5, 0.5], [0.2, 0.2]])
        self.assertFalse(
            any(
                patch.get_gid() == "step" for axis in animated.figure.axes for patch in axis.patches
            )
        )
        self.assertEqual(animated.current_frame, 2)
        animated.figure.canvas.draw()

    def test_gradient_progress_supports_spatial_vectors_and_slider_updates(self) -> None:
        """Three-dimensional arrows and path lines retain their third coordinate."""

        template = _gradient_result(3)
        initial = np.array([0.8, 0.6, -0.4])
        first = np.array([0.5, 0.1, -0.2])
        second = np.array([0.2, -0.1, 0.3])
        history = (
            replace(
                template.history[0],
                starting_point=initial,
                point=first,
                objective_value=0.30,
                gradient=2.0 * initial,
                search_direction=2.0 * (first - initial),
            ),
            replace(
                template.history[1],
                starting_point=first,
                point=second,
                objective_value=0.14,
                gradient=2.0 * first,
                search_direction=2.0 * (second - first),
            ),
        )
        result = replace(
            template,
            problem=replace(template.problem, initial_design=initial),
            initial_point=initial,
            initial_objective_value=1.16,
            point=second,
            objective_value=0.14,
            history=history,
        )
        animated = plot_point_gradient_progress(
            result,
            arrow_scale=0.1,
            show_contour=False,
            animate=True,
            style_options=ProgressStyleOptions(
                path={"gid": "trajectory"},
                gradient_arrow={"gid": "gradient"},
                search_direction_arrow={"gid": "search"},
            ),
            animation_options=AnimationOptions(slider=SliderOptions(initial_frame=0)),
        )
        self.assertIsInstance(animated, AnimationController)
        assert isinstance(animated, AnimationController)
        spatial_axes = [axis for axis in animated.figure.axes if isinstance(axis, Axes3D)]
        self.assertTrue(spatial_axes)
        animated.set_frame(1)
        self.assertEqual(animated.current_frame, 1)
        expected = np.array([[0.8, 0.6, -0.4], [0.5, 0.1, -0.2], [0.2, -0.1, 0.3]])
        paths = [
            np.column_stack(line.get_data_3d())
            for axis in spatial_axes
            for line in axis.lines
            if line.get_gid() == "trajectory"
        ]
        self.assertTrue(
            any(
                points.shape == expected.shape and np.allclose(points, expected, atol=1e-12)
                for points in paths
            )
        )
        animated.figure.canvas.draw()
        vector_axes = [
            axis
            for axis in spatial_axes
            if any(artist.get_gid() == "gradient" for artist in axis.collections)
        ]
        self.assertTrue(vector_axes)
        for axis in vector_axes:
            assert_projected_vector(axis, "gradient", [0.5, 0.1, -0.2], [0.1, 0.02, -0.04])
            assert_projected_vector(axis, "search", [0.5, 0.1, -0.2], [-0.06, -0.04, 0.1])

    def test_constraint_progress_plots_boundaries_path_and_animation_state(self) -> None:
        """Constraint boundaries and method titles update with the selected frame."""

        result = _constrained_result()
        styles = ProgressStyleOptions(
            path={"gid": "trajectory"},
            objective_line={"gid": "objective"},
            violation_history={"gid": "violation"},
            inequality_constraint={"gid": "inequality", "colors": "purple", "linewidths": 1.75},
            equality_constraint={"gid": "equality", "colors": "orange", "linewidths": 2.5},
        )
        static = plot_constraint_optimization_progress(
            result,
            optimization_method="Contract method",
            contour_resolution=8,
            show_contour=False,
            style_options=styles,
        )
        self.assertNotIsInstance(static, AnimationController)
        assert not isinstance(static, AnimationController)
        assert_xy_data(static.axes, "trajectory", [[0.8, 0.8], [0.5, 0.4], [0.2, 0.2]])
        assert_xy_data(static.axes, "objective", [[0.0, 1.28], [1.0, 0.41], [2.0, 0.08]])
        assert_xy_data(static.axes, "violation", [[1.0, 0.25], [2.0, 0.0]])
        inequality_vertices = contour_vertices(static.axes, "inequality")
        equality_vertices = contour_vertices(static.axes, "equality")
        assert_allclose(np.sum(inequality_vertices, axis=1), 0.75, atol=1e-12)
        assert_allclose(equality_vertices[:, 0] - equality_vertices[:, 1], 0.0, atol=1e-12)
        for identifier, color, width in (
            ("inequality", "purple", 1.75),
            ("equality", "orange", 2.5),
        ):
            contours = [
                artist
                for axis in static.axes
                for artist in axis.collections
                if isinstance(artist, QuadContourSet) and artist.get_gid() == identifier
            ]
            self.assertTrue(contours)
            for contour in contours:
                assert_allclose(contour.get_edgecolors(), [to_rgba(color)], atol=1e-12)
                assert_allclose(contour.get_linewidths(), [width], atol=1e-12)

        animated = plot_constraint_optimization_progress(
            result,
            optimization_method="Contract method",
            contour_resolution=8,
            show_contour=False,
            animate=True,
            style_options=styles,
            animation_options=AnimationOptions(slider=SliderOptions(initial_frame=0)),
        )
        self.assertIsInstance(animated, AnimationController)
        assert isinstance(animated, AnimationController)
        assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8]])
        animated.set_frame(2)
        assert_xy_data(animated.figure.axes, "trajectory", [[0.8, 0.8], [0.5, 0.4], [0.2, 0.2]])
        assert_xy_data(animated.figure.axes, "violation", [[1.0, 0.25], [2.0, 0.0]])
        self.assertEqual(animated.current_frame, 2)
        self.assertIn("<script", animated.animation.to_jshtml())

    def test_line_search_converts_unavailable_objectives_and_exposes_trace_options(self) -> None:
        """Unavailable objective samples become NaN instead of object-typed plot data.

        Numeric ``NaN`` preserves the missing-value signal in Matplotlib input arrays.
        """

        result = _gradient_result(unavailable_objective=True)
        basic = plot_line_search(result, 0)
        self.assertTrue(
            any(
                np.allclose(line.get_xdata(), [0.0, 0.5], atol=1e-12)
                and np.allclose(line.get_ydata(), [1.28, np.nan], atol=1e-12, equal_nan=True)
                for line in basic.axes[0].lines
                if len(line.get_xdata()) == 2
            )
        )

        plotted = plot_point_line_search_progress(
            result,
            0,
            plot_objective_value_along_line=True,
            objective_value_along_line_discretization=8,
            pause_between_frames=False,
            style_options=ProgressStyleOptions(
                line_search_curve={"color": "magenta", "gid": "curve"},
                accepted_point={"marker": "s"},
            ),
        )
        self.assertNotIsInstance(plotted, AnimationController)
        assert not isinstance(plotted, AnimationController)
        curves = [line for line in plotted.axes[0].lines if line.get_gid() == "curve"]
        self.assertTrue(curves)
        alpha = np.linspace(0.0, 0.5, 8)
        assert_xy_data(
            plotted.axes, "curve", np.column_stack((alpha, 2.0 * (0.8 - 0.6 * alpha) ** 2))
        )
        self.assertTrue(all(line.get_color() == "magenta" for line in curves))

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
        """Slider, frame, drawing routine, and line-discretization policies fail clearly."""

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

    def test_each_option_value_has_one_spelling(self) -> None:
        """Former duplicate spellings fail: use "line", "grid", True or False, and -1."""

        with self.assertRaisesRegex(ValueError, "line_type"):
            plot_point_optimization_results(
                _gradient_result(),
                show_contour=False,
                show_surface=False,
                line_type="plot",  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "subplot_structure"):
            plot_point_optimization_results(
                _gradient_result(),
                show_contour=False,
                show_surface=False,
                subplot_structure="separate",  # type: ignore[arg-type]
            )
        for spelling in ("on", "off"):
            with self.subTest(show_grid=spelling), self.assertRaisesRegex(ValueError, "show_grid"):
                PlotOptions(show_grid=spelling)
        for spelling in ("first", "last"):
            with (
                self.subTest(initial_frame=spelling),
                self.assertRaisesRegex(TypeError, "initial_frame"),
            ):
                SliderOptions(initial_frame=spelling)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
