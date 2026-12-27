# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the landscape controls of the point plots: cap, batches, prepared grids, and masking.
A landscape is the plotted scalar on a grid of two design coordinates.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import NoReturn

import numpy as np
import pytest
from matplotlib.contour import QuadContourSet
from point_plot_fixtures import constrained_trace_result, gradient_trace_result

from designoptpy.core.arrays import FloatArray
from designoptpy.point.plotting import (
    LandscapeGrid,
    PlotResult,
    objective_landscape,
    plot_constraint_optimization_progress,
    plot_objective_value_progress_nd,
    plot_point_gradient_progress,
    plot_point_optimization_contour_2d,
    plot_point_optimization_results,
)
from designoptpy.point.problem import Bounds, NonlinearConstraints
from designoptpy.point.results import OptimizationResult


def _with_objective(
    result: OptimizationResult, objective: Callable[[FloatArray], FloatArray]
) -> OptimizationResult:
    """Return a copy of the result whose problem calls another objective."""
    return replace(result, problem=replace(result.problem, objective=objective))


def test_landscape_cap_rejects_the_grid_before_any_objective_call() -> None:
    """A landscape above the cap raises before the first objective or constraint call."""

    calls: list[int] = []

    def counting(points: FloatArray) -> FloatArray:
        """Count one objective call and return the sum of squares of each row."""
        calls.append(points.shape[0])
        return np.sum(points**2, axis=1)

    def counting_constraint(points: FloatArray) -> FloatArray:
        """Count one constraint call and return the residual ``x0 + x1 - 0.75`` per row."""
        calls.append(points.shape[0])
        return points[:, [0]] + points[:, [1]] - 0.75

    # 11**2 = 121 grid points exceed the cap of 100.
    with pytest.raises(ValueError, match="needs 121 grid points"):
        plot_point_optimization_results(
            _with_objective(gradient_trace_result(2), counting),
            contour_resolution=11,
            max_landscape_evaluations=100,
        )
    # Three pairs of 6**2 points give 108 grid points.
    with pytest.raises(ValueError, match=r"needs 108 grid points.*show fewer pairs"):
        plot_objective_value_progress_nd(
            _with_objective(gradient_trace_result(3), counting),
            contour_resolution=6,
            max_landscape_evaluations=100,
        )
    constrained = constrained_trace_result()
    counted_problem = replace(
        constrained.problem,
        objective=counting,
        constraints=NonlinearConstraints(inequality=counting_constraint),
    )
    # 3**2 = 9 points exceed the cap of 0. The first record is iteration 1, so the
    # view would otherwise evaluate the constraints at the start design.
    with pytest.raises(ValueError, match="needs 9 grid points"):
        plot_constraint_optimization_progress(
            replace(constrained, problem=counted_problem),
            contour_resolution=3,
            max_landscape_evaluations=0,
        )
    assert calls == []


def test_landscape_batches_split_rows_without_changing_values() -> None:
    """Batched landscape rows reach the objective in consecutive blocks with unchanged values."""

    calls: list[int] = []

    def counting(points: FloatArray) -> FloatArray:
        """Record the row count of one call and return ``x0 + 10 * x1`` per row."""
        calls.append(points.shape[0])
        return points[:, 0] + 10.0 * points[:, 1]

    result = _with_objective(gradient_trace_result(2), counting)
    batched = objective_landscape(result, resolution=5, batch_size=7)
    # A 5-by-5 grid has 25 rows; blocks of at most 7 give [7, 7, 7, 4]. The Rust
    # reference vector G131-landscape-budget.json holds the same cases.
    assert calls == [7, 7, 7, 4]
    whole = objective_landscape(result, resolution=5)
    assert calls[4:] == [25]
    assert batched.values is not None and whole.values is not None
    np.testing.assert_array_equal(batched.values, whole.values)
    # The value depends on both coordinates, so a lost or reordered row changes it.
    np.testing.assert_array_equal(batched.values, batched.x[None, :] + 10.0 * batched.y[:, None])


def test_prepared_landscape_is_reused_without_objective_calls() -> None:
    """Three views draw one prepared landscape without calling the objective again."""

    def forbidden(points: FloatArray) -> NoReturn:
        """Fail the test if a view calls the objective after the landscape is prepared."""
        raise AssertionError("a prepared landscape must not call the objective")

    fixture = gradient_trace_result(2)
    grid = objective_landscape(fixture, resolution=7)
    result = _with_objective(fixture, forbidden)
    # The schematic finite-difference arrow evaluates the objective, so it is disabled.
    dashboard = plot_point_optimization_results(
        result, landscape_grid=grid, gradient_arrow_scale=0.0
    )
    contour = plot_point_optimization_contour_2d(None, result.problem.bounds, landscape_grid=grid)
    progress = plot_point_gradient_progress(result, landscape_grid=grid, animate=False)
    for plotted in (dashboard, contour, progress):
        assert isinstance(plotted, PlotResult)
        assert any(
            isinstance(item, QuadContourSet) for axis in plotted.axes for item in axis.collections
        )


def _patterned_objective(pattern: str) -> Callable[[FloatArray], FloatArray]:
    """Return ``x0 + x1`` with a literal pattern of unavailable or malformed values.

    Parameters
    ----------
    pattern : str
        ``"half"`` (``+inf`` where ``x0 > 0``), ``"all"`` (``+inf`` everywhere), ``"nan"``
        (one NaN), or ``"negative infinity"`` (one ``-inf``).
    """

    def objective(points: FloatArray) -> FloatArray:
        """Return ``x0 + x1`` with the requested pattern."""
        values = points[:, 0] + points[:, 1]
        if pattern == "half":
            values[points[:, 0] > 0.0] = np.inf
        elif pattern == "all":
            values[:] = np.inf
        elif pattern == "nan":
            values[0] = np.nan
        else:
            values[0] = -np.inf
        return values

    return objective


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("half", None),
        ("all", "no finite value"),
        ("nan", "must not be NaN or negative infinity"),
        ("negative infinity", "must not be NaN or negative infinity"),
    ],
)
def test_positive_infinity_is_masked_and_nan_or_negative_infinity_is_rejected(
    pattern: str, message: str | None
) -> None:
    """Positive infinity is hatched and left out of the levels; NaN and -inf raise."""

    bounds = Bounds([-1.0, -1.0], [1.0, 1.0])
    objective = _patterned_objective(pattern)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            plot_point_optimization_contour_2d(objective, bounds, grid_relative_step_size=0.25)
        return
    plotted = plot_point_optimization_contour_2d(objective, bounds, grid_relative_step_size=0.25)
    axis = plotted.axes[0]
    hatches = [item for item in axis.collections if item.get_gid() == "objective-unavailable"]
    assert len(hatches) == 1 and hatches[0].get_label() == "objective unavailable"
    lines = next(
        item for item in axis.collections if isinstance(item, QuadContourSet) and not item.filled
    )
    levels = np.asarray(lines.levels)
    assert levels.size and np.all(np.isfinite(levels))
    # With +inf where x0 > 0, the finite values x0 + x1 lie in [-2, 1].
    assert np.all((levels > -2.0) & (levels < 1.0))
    legend = axis.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["objective unavailable"]


def test_landscape_field_and_lines_leave_out_every_hatched_cell() -> None:
    """Field and lines draw nothing in a hatched cell; a caller corner mask is rejected."""

    # One cell [0, 1]^2 with one unavailable corner: the hatch covers the whole cell.
    grid = LandscapeGrid(
        first=0,
        second=1,
        x=np.array([0.0, 1.0]),
        y=np.array([0.0, 1.0]),
        values=np.array([[0.0, 1.0], [2.0, np.inf]]),
    )
    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="corner_mask unset or False"):
        plot_point_optimization_contour_2d(
            None, bounds, landscape_grid=grid, contour_options={"corner_mask": True}
        )
    for options in (None, {"corner_mask": False}):
        plotted = plot_point_optimization_contour_2d(
            None, bounds, landscape_grid=grid, contour_options=options
        )
        axis = plotted.axes[0]
        contours = [item for item in axis.collections if isinstance(item, QuadContourSet)]
        assert any(item.filled for item in contours)
        assert any(not item.filled for item in contours)
        for contour in contours:
            for path in contour.get_paths():
                if contour.filled:
                    # Corner masking would fill the lower-left triangle, which holds (0.25, 0.25).
                    assert not path.contains_point((0.25, 0.25))
                else:
                    assert path.vertices.size == 0
        hatches = [item for item in axis.collections if item.get_gid() == "objective-unavailable"]
        assert len(hatches) == 1 and len(hatches[0].get_paths()) == 1


def test_contour_map_with_its_key_fills_the_figure_height() -> None:
    """The equal-scale contour map and its side key leave no wide white bands above and below."""

    def bowl(points: FloatArray) -> FloatArray:
        return np.sum(np.asarray(points) ** 2, axis=1)

    plotted = plot_point_optimization_contour_2d(
        bowl, Bounds([-1.0, -1.0], [1.0, 1.0]), grid_relative_step_size=0.25
    )
    plotted.figure.draw_without_rendering()
    assert plotted.axes[0].get_position().height >= 0.75
