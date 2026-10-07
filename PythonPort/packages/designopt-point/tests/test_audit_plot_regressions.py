"""Check plotted data, callback domains, and figure creation and cleanup.

Literal traces control the values available to each animation frame.
Restricted callbacks detect invalid grid or derivative samples.
Failure cases verify that a drawing operation closes its new figures while preserving existing
figures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from point_plot_assertions import assert_xy_data

from designopt.core.arrays import FloatArray
from designopt.point.plotting import (
    AnimationController,
    AnimationOptions,
    ProgressStyleOptions,
    plot_constraint_optimization_progress,
    plot_create_gif_video_slider,
    plot_objective_value_progress_2d,
    plot_point_optimization_contour_2d,
    plot_results,
)
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.results import (
    ConstrainedIteration,
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
)


@pytest.fixture
def owned_figures() -> Iterator[None]:
    """Close only figures allocated by this test, retaining caller-owned figures.

    This pytest fixture supplies test setup and cleanup.
    Its cleanup closes new figures even when a test fails, while preserving figures that existed
    before it. This cleanup after a test is fixture teardown.
    """
    before = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def _result(problem: OptimizationProblem) -> OptimizationResult:
    """Build a short recorded trajectory without invoking the model."""
    start = problem.initial_design[0]
    end = start.copy()
    end[-1] = 0.5
    return OptimizationResult(
        problem=problem,
        point=end,
        objective_value=0.5,
        status=OptimizationStatus.CONVERGED,
        success=True,
        message="done",
        n_iterations=2,
        counts=EvaluationCounts(),
        initial_point=start,
        initial_objective_value=2.0,
        history=(
            IterationRecord(iteration=1, point=end, objective_value=1.0),
            IterationRecord(iteration=2, point=end, objective_value=0.5),
        ),
    )


@pytest.mark.usefixtures("owned_figures")
def test_animation_drawing_and_saving_preserve_selected_frame(tmp_path: Path) -> None:
    """Draw and Graphics Interchange Format (GIF) export keep the public controller, slider and
    artist in sync.
    """
    figure, axis = plt.subplots()
    line = axis.plot([], [])[0]
    axis.set_xlim(0.0, 2.0)
    axis.set_ylim(0.0, 2.0)

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the requested frame as an observable coordinate."""
        line.set_data([frame], [frame])
        return (line,)

    controller = plot_create_gif_video_slider(
        figure, 3, update, animation_options=AnimationOptions(frames_per_second=2.0)
    )
    figure.canvas.draw()
    assert controller.current_frame == 2
    np.testing.assert_allclose(line.get_xdata(), [2.0], atol=1e-12)
    controller.set_frame(0)
    controller.save(tmp_path / "frames.gif")
    assert controller.current_frame == 0
    assert controller.slider is not None
    assert controller.slider.val == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(line.get_xdata(), [0.0], atol=1e-12)


@pytest.mark.usefixtures("owned_figures")
def test_stem_history_hides_future_segments() -> None:
    """Every rendered stem reveals only data available at the selected frame."""
    result = _result(
        OptimizationProblem(
            lambda x: np.sum(x * x, axis=1), [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])
        )
    )
    controller = plot_objective_value_progress_2d(
        result, show_contour=False, line_type="stem", animate=True
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(0)
    histories = [
        artist
        for axis in controller.figure.axes
        for artist in axis.collections
        if isinstance(artist, LineCollection)
    ]
    assert histories
    for collection in histories:
        for segment in collection.get_segments():
            assert np.all(segment[:, 0] <= 0.0)


@pytest.mark.usefixtures("owned_figures")
def test_reusing_contour_figure_keeps_the_data_axes() -> None:
    """The default colorbar cannot be mistaken for the plotting axes."""

    def objective(points: FloatArray) -> FloatArray:
        """Return a scalar quadratic for each contour point."""
        return np.sum(points * points, axis=1)

    first = plot_point_optimization_contour_2d(objective, Bounds([0.0, 0.0], [1.0, 1.0]))
    second = plot_point_optimization_contour_2d(
        objective, Bounds([0.0, 0.0], [1.0, 1.0]), figure=first.figure
    )
    assert second.axes[0] is first.axes[0]


@pytest.mark.usefixtures("owned_figures")
def test_default_dashboard_respects_fixed_design_coordinates() -> None:
    """Both contour sampling and derivative arrows stay inside the model domain."""

    def objective(points: FloatArray) -> FloatArray:
        """Reject perturbations of the fixed coordinate."""
        np.testing.assert_allclose(points[:, 0], 0.0, rtol=0.0, atol=1e-12)
        assert np.all((points[:, 1] >= 0.0) & (points[:, 1] <= 1.0))
        return points[:, 1] ** 2

    plotted = plot_results(
        _result(OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [0.0, 1.0])))
    )
    assert isinstance(plotted.figure, Figure)


@pytest.mark.usefixtures("owned_figures")
def test_disabled_constraint_backgrounds_do_not_evaluate_the_objective() -> None:
    """Recorded constraint progress and contour styles work without model work."""

    def objective(points: FloatArray) -> FloatArray:
        """Fail if plotting unexpectedly requests objective evaluations."""
        raise AssertionError("unexpected objective evaluation")

    problem = OptimizationProblem(
        objective,
        [[0.0, 0.0]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.5),
    )
    base = _result(problem)
    from dataclasses import replace

    result = replace(
        base,
        history=(
            ConstrainedIteration(
                iteration=1,
                point=base.point,
                objective_value=0.5,
                constraints=ConstraintValues(np.array([[-0.5]]), np.empty((1, 0))),
            ),
        ),
    )
    plotted = plot_constraint_optimization_progress(
        result,
        show_contour=False,
        show_constraint_boundaries=False,
        style_options=ProgressStyleOptions(inequality_constraint={"colors": "purple"}),
    )
    assert isinstance(plotted.figure, Figure)


@pytest.mark.usefixtures("owned_figures")
def test_selected_pairs_and_panel_budget_bound_objective_work() -> None:
    """A selected contour incurs only its requested grid of model evaluations."""
    from designopt.point.plotting import plot_objective_value_progress_nd

    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count evaluated rows rather than implementation callback sequence."""
        nonlocal rows
        rows += points.shape[0]
        return np.sum(points**2, axis=1)

    result = _result(
        OptimizationProblem(objective, [[0.0, 0.0, 0.0]], Bounds([0.0] * 3, [1.0] * 3))
    )
    plot_objective_value_progress_nd(
        result, selected_pairs=((0, 2), (1, 2)), panel_budget=2, contour_resolution=4
    )
    assert rows == 16


@pytest.mark.usefixtures("owned_figures")
def test_failed_plot_keeps_caller_figure_and_releases_its_own() -> None:
    """A model error during contour construction cannot leak pyplot figures."""
    existing = plt.figure()
    previous = set(plt.get_fignums())

    def objective(points: FloatArray) -> FloatArray:
        """Raise a controlled model failure after the plot allocates its figure."""
        raise ValueError("controlled_model_failure")

    with pytest.raises(ValueError, match="controlled_model_failure"):
        plot_results(
            _result(OptimizationProblem(objective, [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])))
        )
    assert plt.fignum_exists(existing.number)
    assert set(plt.get_fignums()) == previous


@pytest.mark.usefixtures("owned_figures")
def test_animated_line_search_reveals_populated_markers() -> None:
    """Selected category points are visible when their frame is displayed."""
    from designopt.point.methods.steepest_descent import steepest_descent
    from designopt.point.options import LocalOptions
    from designopt.point.plotting import plot_point_line_search_progress

    problem = OptimizationProblem(
        lambda points: np.sum((points - 0.5) ** 2, axis=1),
        [[0.0, 0.0]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
    )
    result = steepest_descent(problem, options=LocalOptions(max_iterations=1))
    controller = plot_point_line_search_progress(
        result,
        animate=True,
        pause_between_frames=False,
        plot_objective_value_along_line=False,
        style_options=ProgressStyleOptions(accepted_point={"gid": "accepted-trial"}),
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(controller.frame_count - 1)
    populated = [
        artist
        for axis in controller.figure.axes
        for artist in axis.collections
        if len(artist.get_offsets())
    ]
    assert populated
    assert all(artist.get_visible() for artist in populated)
    trace = result.history[-1].line_search.iterations
    accepted = trace[-1]
    assert_xy_data(
        controller.figure.axes, "accepted-trial", [[accepted.step_size, accepted.objective]]
    )


@pytest.mark.usefixtures("owned_figures")
def test_population_observed_limits_enclose_shifted_samples() -> None:
    """Observed-range population plots keep their nonzero samples on screen."""
    from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
    from designopt.point.plotting import plot_population_progress

    initial = np.array([[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0]])
    problem = OptimizationProblem(
        lambda points: np.sum(points**2, axis=1), initial, Bounds([10.0, 10.0], [20.0, 20.0])
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            max_iterations=1, population_size=4, generator=np.random.default_rng(3)
        ),
    )
    plotted = plot_population_progress(
        result,
        show_contour=False,
        use_design_space_as_axis_limits=False,
        style_options=ProgressStyleOptions(
            current_population={"gid": "current"}, next_population={"gid": "next"}
        ),
    )
    assert_xy_data(plotted.axes, "current", result.initial_population)
    assert_xy_data(plotted.axes, "next", result.final_population)
    for axis in plotted.axes:
        for collection in axis.collections:
            offsets = collection.get_offsets()
            assert np.all(
                (offsets[:, 0] >= axis.get_xlim()[0]) & (offsets[:, 0] <= axis.get_xlim()[1])
            )
            assert np.all(
                (offsets[:, 1] >= axis.get_ylim()[0]) & (offsets[:, 1] <= axis.get_ylim()[1])
            )
