"""Check plotted origins, merits, and iteration coordinates from histories that omit intermediate
iterations.

Literal records retain distinct iteration numbers and actual starting points.
Curve evaluation must use the saved objective and constraint-penalty settings at the recorded
origin.
Unbounded coordinates use finite display spans. Population transitions use explicit starting
populations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterator
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.quiver import Quiver
from point_plot_assertions import assert_xy_data

from designopt.point.plotting import (
    AnimationController,
    PlotResult,
    ProgressStyleOptions,
    plot_constraint_optimization_progress,
    plot_objective_value_progress_2d,
    plot_point_gradient_progress,
    plot_point_line_search_progress,
    plot_point_optimization_results,
    plot_population_progress,
    plot_results,
)
from designopt.point.problem import ConstraintValues, NonlinearConstraints, OptimizationProblem
from designopt.point.results import (
    ConstrainedIteration,
    EvaluationCounts,
    GradientIteration,
    LineSearchIteration,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)


@pytest.fixture(autouse=True)
def owned_figures() -> Iterator[None]:
    """Release only figures created by the current test.

    This pytest fixture supplies test setup and cleanup.
    Its cleanup closes new figures even when a test fails, while preserving figures that existed
    before it. This cleanup after a test is fixture teardown.
    """
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _sparse_result() -> OptimizationResult:
    """Build literal quarter-sphere steps with three retained iteration identifiers."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), [2.0, 1.0], [-3.0, -3.0], [3.0, 3.0]
    )
    final_search = LineSearchResult(
        step_size=0.25,
        converged=True,
        iterations=(
            LineSearchIteration(
                iteration=1,
                search_type="Backtracking",
                step_size=0.25,
                point=np.array([0.375, 0.1875]),
                objective=0.17578125,
                working_interval=(0.0, 0.25),
            ),
        ),
    )
    records = tuple(
        GradientIteration(
            iteration=iteration,
            starting_point=np.array(start),
            point=np.array(end),
            objective_value=value,
            gradient=np.array(start) * 2.0,
            search_direction=-np.array(start),
            step_size=0.25,
            line_search=final_search if iteration == 6 else None,
        )
        for iteration, start, end, value in (
            (1, [2.0, 1.0], [1.5, 0.75], 2.8125),
            (3, [1.0, 0.5], [0.75, 0.375], 0.703125),
            (6, [0.5, 0.25], [0.375, 0.1875], 0.17578125),
        )
    )
    return OptimizationResult(
        problem=problem,
        point=records[-1].point,
        objective_value=0.17578125,
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="Recorded controlled transitions",
        n_iterations=6,
        counts=EvaluationCounts(),
        initial_point=np.array([2.0, 1.0]),
        initial_objective_value=5.0,
        history=records,
    )


@pytest.mark.parametrize("plotter", [plot_results, plot_point_optimization_results])
def test_sparse_dashboard_uses_recorded_iteration_coordinates(plotter: object) -> None:
    """History panels use retained iteration coordinates [0,1,3,6]."""
    plotted = plotter(_sparse_result())
    np.testing.assert_allclose(plotted.axes[0].lines[0].get_xdata(), [0, 1, 3, 6], atol=1e-12)


def test_gradient_arrows_start_at_actual_sparse_step_origin() -> None:
    """The sixth step starts at [.5,.25], independently of retained step three."""
    plotted = plot_point_gradient_progress(_sparse_result(), show_contour=False)
    arrows = [artist for artist in plotted.axes[0].collections if isinstance(artist, Quiver)]
    assert arrows
    for arrow in arrows:
        np.testing.assert_allclose(arrow.get_offsets(), [[0.5, 0.25]], atol=1e-12)


def test_line_curve_uses_saved_merit_at_actual_sparse_origin() -> None:
    """Alpha zero evaluates the recorded start under the retained objective and constraint-penalty
    settings.

    Step size zero must evaluate the retained merit callback at the actual starting point.
    """
    result = replace(
        _sparse_result(), merit_function=lambda points: 3.0 * np.sum(points**2, axis=1)
    )
    plotted = plot_point_line_search_progress(
        result, style_options=ProgressStyleOptions(line_search_curve={"gid": "controlled-merit"})
    )
    curve = next(line for line in plotted.axes[0].lines if line.get_gid() == "controlled-merit")
    assert curve.get_xdata()[0] == pytest.approx(0.0, abs=1e-12)
    assert curve.get_ydata()[0] == pytest.approx(0.9375, abs=1e-12)


def test_unbounded_progress_arrows_have_finite_vertices() -> None:
    """Static and animated arrows use finite display spans."""
    result = _sparse_result()
    unbounded = OptimizationProblem.from_bounds(
        result.problem.objective, [2.0, 1.0], [-np.inf, -np.inf], [np.inf, np.inf]
    )
    result = replace(result, problem=unbounded)
    for animate in (False, True):
        plotted = plot_objective_value_progress_2d(
            result,
            show_contour=False,
            animate=animate,
            style_options=ProgressStyleOptions(direction_arrow={"gid": "finite-step"}),
        )
        if isinstance(plotted, AnimationController):
            plotted.set_frame(3)
        plotted.figure.canvas.draw()
        arrows = [
            patch
            for axis in plotted.figure.axes
            for patch in axis.patches
            if patch.get_gid() == "finite-step"
        ]
        assert arrows
        assert any(patch.get_visible() for patch in arrows)
        for patch in arrows:
            assert np.all(np.isfinite(patch.get_path().vertices))


def test_sparse_population_uses_explicit_pre_step_population() -> None:
    """Current-population markers show the actual generation-five coordinates.

    History storage can omit the preceding generation, so the record carries its own starting
    population.
    """
    base = _sparse_result()
    record = PopulationIteration(
        iteration=6,
        point=np.array([0.0, 0.0]),
        objective_value=0.0,
        starting_population=np.array([[1.0, 2.0], [3.0, 4.0]]),
        population=np.array([[0.0, 0.0], [1.0, 1.0]]),
        population_objectives=np.array([0.0, 2.0]),
    )
    result = PopulationOptimizationResult(
        **{name: getattr(base, name) for name in base.__dataclass_fields__ if name != "history"},
        history=(record,),
        initial_population=np.array([[2.0, 1.0], [1.0, 2.0]]),
        initial_population_objectives=np.array([5.0, 5.0]),
        final_population=record.population,
        final_population_objectives=record.population_objectives,
    )
    plotted = plot_population_progress(
        result,
        stage="none",
        show_contour=False,
        style_options=ProgressStyleOptions(current_population={"gid": "controlled-start"}),
    )
    assert_xy_data((plotted.axes[0],), "controlled-start", [[2.0, 1.0], [4.0, 3.0]])
    empty = replace(result, history=(), n_iterations=0)
    initial = plot_population_progress(
        empty,
        show_contour=False,
        animate=True,
        style_options=ProgressStyleOptions(
            current_population={"gid": "controlled-initial"},
            final_population={"gid": "controlled-final"},
        ),
    )
    assert isinstance(initial, PlotResult)
    assert_xy_data((initial.axes[0],), "controlled-initial", [[2.0, 1.0], [1.0, 2.0]])
    assert_xy_data((initial.axes[0],), "controlled-final", [[0.0, 0.0], [1.0, 1.0]])


@pytest.mark.parametrize("dimension", [1, 2])
def test_population_fallback_styles_identify_both_populations_and_history(dimension: int) -> None:
    """Caller styles identify displayed population multisets, including repeated coordinates.

    One-variable plots separate initial and final populations onto rows zero and one.
    Higher-dimensional plots project the first two coordinates.
    The no-record progress fallback keeps styles attached to these distinct channels.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.zeros(dimension),
        -np.ones(dimension),
        np.ones(dimension),
    )
    initial = np.array([[0.5, 0.25], [0.5, 0.25], [-0.5, -0.25]])[:, :dimension]
    final = np.array([[0.0, 0.0], [0.0, 0.0], [0.25, 0.5]])[:, :dimension]
    result = PopulationOptimizationResult(
        problem=problem,
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="Controlled population display",
        counts=EvaluationCounts(),
        initial_point=initial[0],
        initial_objective_value=0.25 if dimension == 1 else 0.3125,
        point=final[0],
        objective_value=0.0,
        history=(),
        n_iterations=0,
        initial_population=initial,
        initial_population_objectives=[0.25, 0.25, 0.25]
        if dimension == 1
        else [0.3125, 0.3125, 0.3125],
        final_population=final,
        final_population_objectives=[0.0, 0.0, 0.0625] if dimension == 1 else [0.0, 0.0, 0.3125],
    )
    plotted = plot_population_progress(
        result,
        show_contour=False,
        style_options=ProgressStyleOptions(
            current_population={"gid": "initial-members", "label": "seed members"},
            final_population={"gid": "final-members", "label": "selected members"},
            objective_line={"gid": "best-values"},
        ),
    )
    assert isinstance(plotted, PlotResult)
    expected_initial = (
        [[0.5, 0.0], [0.5, 0.0], [-0.5, 0.0]]
        if dimension == 1
        else [[0.5, 0.25], [0.5, 0.25], [-0.5, -0.25]]
    )
    expected_final = (
        [[0.0, 1.0], [0.0, 1.0], [0.25, 1.0]]
        if dimension == 1
        else [[0.0, 0.0], [0.0, 0.0], [0.25, 0.5]]
    )
    assert_xy_data((plotted.axes[0],), "initial-members", expected_initial)
    assert_xy_data((plotted.axes[0],), "final-members", expected_final)
    assert {"seed members", "selected members"}.issubset(
        plotted.axes[0].get_legend_handles_labels()[1]
    )
    assert_xy_data((plotted.axes[1],), "best-values", [[0.0, 0.25 if dimension == 1 else 0.3125]])


def _line_trace_result(
    search: LineSearchResult, point: list[float], value: float
) -> OptimizationResult:
    """Attach a controlled line trace to one recorded descent transition.

    The scalar objective is x² + y². The search starts at [1, 0] along [-1, 0].
    Literal trace coordinates describe the displayed evidence without running a solver.
    """
    base = _sparse_result()
    record = GradientIteration(
        iteration=6,
        starting_point=np.array([1.0, 0.0]),
        point=np.array(point),
        objective_value=value,
        gradient=np.array([2.0, 0.0]),
        search_direction=np.array([-1.0, 0.0]),
        step_size=search.step_size,
        line_search=search,
    )
    return replace(base, point=record.point, objective_value=value, history=(record,))


@pytest.mark.parametrize("search_type", ["backtracking", "Armijo"])
@pytest.mark.parametrize("animate", [False, True])
def test_line_trials_keep_backtracking_and_sectioning_geometry(
    search_type: str, animate: bool
) -> None:
    """The saved search phase selects distinct styles without changing trial coordinates.

    Backtracking tests sufficient decrease. Sectioning refines a bounded interval.
    Their plotted categories must remain distinct even when both retain scalar trials.
    """
    search = LineSearchResult(
        step_size=0.125,
        converged=True,
        iterations=(
            LineSearchIteration(
                iteration=0,
                search_type="bracketing",
                step_size=0.0,
                point=np.array([1.0, 0.0]),
                objective=1.0,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=1,
                search_type=search_type,
                step_size=0.5,
                point=np.array([0.5, 0.0]),
                objective=0.25,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=2,
                search_type="sectioning",
                step_size=0.25,
                point=np.array([0.75, 0.0]),
                objective=0.5625,
                working_interval=(0.0, 0.5),
            ),
        ),
    )
    plotted = plot_point_line_search_progress(
        _line_trace_result(search, [0.875, 0.0], 0.765625),
        plot_objective_value_along_line=False,
        animate=animate,
        style_options=ProgressStyleOptions(
            bracketing_point={"gid": "bracket"},
            backtracking_point={"gid": "backtrack"},
            sectioning_point={"gid": "section"},
            accepted_point={"gid": "returned"},
        ),
    )
    if animate:
        assert isinstance(plotted, AnimationController)
        plotted.set_frame(2)
    assert_xy_data(plotted.figure.axes, "bracket", [[0.0, 1.0]])
    assert_xy_data(plotted.figure.axes, "backtrack", [[0.5, 0.25]])
    assert_xy_data(plotted.figure.axes, "section", [[0.25, 0.5625]])
    assert_xy_data(plotted.figure.axes, "returned", [[0.125, 0.765625]])


@pytest.mark.parametrize("animate", [False, True])
def test_failed_line_search_keeps_zero_return_and_rejected_trial(animate: bool) -> None:
    """A failed search returns no motion while its rejected trial remains visible.

    The returned multiplier remains zero when the search criterion is not satisfied.
    The trial merit 0.75 exceeds the Armijo bound 1 - 0.3*0.5*2 = 0.7.
    Plotting must keep that selected endpoint separate from the recorded nonzero trial.
    """
    search = LineSearchResult(
        step_size=0.0,
        converged=False,
        iterations=(
            LineSearchIteration(
                iteration=0,
                search_type="backtracking",
                step_size=0.0,
                point=np.array([1.0, 0.0]),
                objective=1.0,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=1,
                search_type="backtracking",
                step_size=0.5,
                point=np.array([0.5, 0.0]),
                objective=0.75,
                working_interval=(0.0, 1.0),
            ),
        ),
    )
    result = _line_trace_result(search, [1.0, 0.0], 1.0)
    result = replace(
        result,
        problem=replace(
            result.problem,
            objective=lambda points: (
                points[:, 0] ** 2
                + 8.0 * points[:, 0] ** 2 * (1.0 - points[:, 0]) ** 2
                + points[:, 1] ** 2
            ),
        ),
    )
    plotted = plot_point_line_search_progress(
        result,
        plot_objective_value_along_line=False,
        animate=animate,
        style_options=ProgressStyleOptions(
            backtracking_point={"gid": "rejected"},
            accepted_point={"gid": "fallback"},
        ),
    )
    if animate:
        assert isinstance(plotted, AnimationController)
        plotted.set_frame(1)
    assert_xy_data(plotted.figure.axes, "fallback", [[0.0, 1.0]])
    assert_xy_data(plotted.figure.axes, "rejected", [[0.5, 0.75]])


@pytest.mark.parametrize("animate", [False, True])
def test_failed_search_keeps_a_tiny_rejected_trial_separate_from_zero(animate: bool) -> None:
    """A tiny rejected multiplier remains a trial rather than replacing zero fallback evidence.

    The supplied trace has distinct initial and rejected scalar values.
    Numerical closeness of multipliers cannot turn a failed trial into the selected no-motion point.
    Plotting consumes these saved values without rerunning the search.
    """
    search = LineSearchResult(
        step_size=0.0,
        converged=False,
        iterations=(
            LineSearchIteration(
                iteration=0,
                search_type="backtracking-initial",
                step_size=0.0,
                point=np.array([1.0, 0.0]),
                objective=1.0,
                working_interval=(0.0, 1.0),
            ),
            LineSearchIteration(
                iteration=1,
                search_type="backtracking",
                step_size=1e-15,
                point=np.array([0.999999999999999, 0.0]),
                objective=2.0,
                working_interval=(0.0, 1.0),
            ),
        ),
    )
    result = replace(
        _line_trace_result(search, [1.0, 0.0], 1.0),
        merit_function=lambda points: np.where(points[:, 0] < 1.0, 2.0, 1.0),
    )
    plotted = plot_point_line_search_progress(
        result,
        plot_objective_value_along_line=False,
        animate=animate,
        style_options=ProgressStyleOptions(
            backtracking_point={"gid": "tiny-rejected"},
            accepted_point={"gid": "initial-fallback"},
        ),
    )
    if animate:
        assert isinstance(plotted, AnimationController)
        plotted.set_frame(1)
    assert_xy_data(plotted.figure.axes, "initial-fallback", [[0.0, 1.0]])
    trial_data = [
        np.asarray(artist.get_offsets())
        for axis in plotted.figure.axes
        for artist in axis.collections
        if artist.get_gid() == "tiny-rejected"
    ]
    assert trial_data
    # Relative tolerance preserves the supplied tiny multiplier without treating zero as equal.
    np.testing.assert_allclose(np.vstack(trial_data), [[1e-15, 2.0]], rtol=1e-9, atol=0.0)


def test_sparse_objective_animation_reveals_recorded_iteration_prefixes() -> None:
    """Animation frame positions reveal stored iteration coordinates, including retention gaps.

    Frames select retained records. Their iteration identifiers still describe completed work.
    """
    plotted = plot_objective_value_progress_2d(
        _sparse_result(),
        show_contour=False,
        animate=True,
        style_options=ProgressStyleOptions(objective_line={"gid": "objective"}),
    )
    assert isinstance(plotted, AnimationController)
    plotted.set_frame(2)
    assert_xy_data(plotted.figure.axes, "objective", [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125]])
    plotted.set_frame(3)
    assert_xy_data(
        plotted.figure.axes,
        "objective",
        [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125], [6.0, 0.17578125]],
    )


def test_sparse_constraint_animation_aligns_mixed_record_channels() -> None:
    """Constraint evidence appears only after its matching sparse record is reached.

    A history can contain records without constraint evidence.
    Frame position controls visibility; stored iteration identifiers preserve channel chronology.
    """
    base = _sparse_result()
    history = (
        ConstrainedIteration(
            iteration=1,
            point=np.array([1.5, 0.75]),
            objective_value=2.8125,
            constraints=ConstraintValues(np.array([[1.0]]), np.empty((1, 0))),
        ),
        base.history[1],
        ConstrainedIteration(
            iteration=6,
            point=np.array([0.375, 0.1875]),
            objective_value=0.17578125,
            constraints=ConstraintValues(np.array([[-0.125]]), np.empty((1, 0))),
        ),
    )
    result = replace(
        base,
        history=history,
        problem=replace(
            base.problem,
            constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.5),
        ),
    )
    plotted = plot_constraint_optimization_progress(
        result,
        show_contour=False,
        contour_resolution=8,
        animate=True,
        style_options=ProgressStyleOptions(
            objective_line={"gid": "objective"},
            violation_history={"gid": "violation"},
        ),
    )
    assert isinstance(plotted, AnimationController)
    plotted.set_frame(2)
    assert_xy_data(plotted.figure.axes, "objective", [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125]])
    assert_xy_data(plotted.figure.axes, "violation", [[1.0, 1.0]])
    plotted.set_frame(3)
    assert_xy_data(
        plotted.figure.axes,
        "objective",
        [[0.0, 5.0], [1.0, 2.8125], [3.0, 0.703125], [6.0, 0.17578125]],
    )
    assert_xy_data(plotted.figure.axes, "violation", [[1.0, 1.0], [6.0, 0.0]])
