# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the raw objective views of a scalarized run against hand-computed columns."""

from __future__ import annotations

from dataclasses import replace
from typing import NoReturn

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose
from point_plot_fixtures import single_step_result

from designoptpy.core.arrays import FloatArray
from designoptpy.point.plotting import (
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    plot_point_scalarized_objective_results,
)
from designoptpy.point.problem import ConstraintValues, OptimizationProblem
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


def _two_objectives(points: FloatArray) -> FloatArray:
    """Return the squared distances of each design to (0, 0) and to (1, 0)."""
    return np.column_stack(
        (points[:, 0] ** 2 + points[:, 1] ** 2, (points[:, 0] - 1.0) ** 2 + points[:, 1] ** 2)
    )


def _scalarized_result(problem: OptimizationProblem | None = None) -> OptimizationResult:
    """Build the path (0, 0), (0.5, 0), (1, 0) at iterations 0, 1, 3 with scalar 0.5 * (f1 + f2).

    Parameters
    ----------
    problem : OptimizationProblem | None
        Stored problem; None uses :func:`_two_objectives` on ``[-2, 2]**2``.
    """
    if problem is None:
        problem = OptimizationProblem.from_bounds(
            _two_objectives, [0.0, 0.0], [-2.0, -2.0], [2.0, 2.0]
        )
    designs = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    scalars = 0.5 * np.sum(_two_objectives(designs), axis=1)
    return OptimizationResult(
        problem=problem,
        point=designs[-1],
        objective_value=float(scalars[-1]),
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="recorded scalarized path",
        n_iterations=3,
        counts=EvaluationCounts(),
        initial_point=designs[0],
        initial_objective_value=float(scalars[0]),
        # Records 1 and 3 leave a gap, so a renumbered history would show other x values.
        history=(
            IterationRecord(iteration=1, point=designs[1], objective_value=float(scalars[1])),
            IterationRecord(iteration=3, point=designs[2], objective_value=float(scalars[2])),
        ),
    )


def _lines(plot: PlotResult, identifier: str) -> list[tuple[FloatArray, FloatArray]]:
    """Return the x and y data of every line with the given artist identifier, in axes order."""
    return [
        (np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float))
        for axis in plot.axes
        for line in axis.get_lines()
        if line.get_gid() == identifier
    ]


def test_scalarized_view_draws_raw_histories_and_final_minus_current_differences() -> None:
    """Draw each raw column, its final-minus-current difference, and both normalized forms."""
    plotted = plot_point_scalarized_objective_results(_scalarized_result())
    f1, f2 = [0.0, 0.25, 1.0], [1.0, 0.25, 0.0]
    # The final row is (1, 0), so final minus current gives these differences. Each column
    # spans [0, 1], so normalization keeps the values and the differences.
    differences = ([1.0, 0.75, 0.0], [-1.0, -0.25, 0.0])
    for identifier, expected in (
        ("scalarized-objective-history", (f1, f2)),
        ("scalarized-difference", differences),
        ("scalarized-normalized", (f1, f2)),
        ("scalarized-normalized-difference", differences),
    ):
        lines = _lines(plotted, identifier)
        assert len(lines) == 2, identifier
        for (x_data, y_data), values in zip(lines, expected, strict=True):
            assert_allclose(x_data, [0.0, 1.0, 3.0], atol=1e-12)
            assert_allclose(y_data, values, atol=1e-12)


def test_scalarized_view_uses_supplied_rows_without_calling_the_objective() -> None:
    """Supplied raw rows replace the objective callback, and the scalar colors the projections."""

    def refuse(points: FloatArray) -> NoReturn:
        """Fail on every call, so the test detects a callback."""
        raise AssertionError("the objective must not be called")

    result = _scalarized_result(
        OptimizationProblem.from_bounds(refuse, [0.0, 0.0], [-2.0, -2.0], [2.0, 2.0])
    )
    rows = _two_objectives(result.point_history)
    plotted = plot_point_scalarized_objective_results(result, base_objectives=rows)
    projections = [
        collection
        for axis in plotted.axes
        for collection in axis.collections
        if collection.get_gid() == "scalarized-objective-projection"
    ]
    # Two objectives give one objective pair.
    assert len(projections) == 1
    for projection in projections:
        assert_allclose(np.asarray(projection.get_array()), result.objective_history, atol=1e-12)


def test_scalarized_view_rejects_one_column_and_a_pareto_result() -> None:
    """Reject a one-column objective and a Pareto archive result before drawing."""
    one_column = _scalarized_result(
        OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2, [0.0, 0.0], [-2.0, -2.0], [2.0, 2.0]
        )
    )
    with pytest.raises(ValueError, match="at least two objective columns"):
        plot_point_scalarized_objective_results(one_column)
    # This archive repeats the literal fields of the Pareto fixture of the result-plot tests.
    pareto = MultiobjectiveOptimizationResult(
        problem=single_step_result().problem,
        pareto_designs=np.array([[0.75], [0.25]]),
        pareto_objectives=np.array([[0.75, 0.25], [0.25, 0.75]]),
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled tradeoffs",
        n_iterations=0,
        counts=EvaluationCounts(),
        final_population=np.array([[0.0], [0.5], [1.0]]),
        final_population_objectives=np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
        final_population_constraints=ConstraintValues.empty(3),
    )
    with pytest.raises(TypeError, match="Pareto archive"):
        plot_point_scalarized_objective_results(pareto)  # type: ignore[arg-type]


def _normalized_first_column(plot: PlotResult) -> FloatArray:
    """Return the drawn normalized values of the first objective column."""
    return _lines(plot, "scalarized-normalized")[0][1]


def test_scalarized_normalization_covers_tiny_and_large_finite_ranges() -> None:
    """Normalize extreme finite ranges onto [0, 1], and reject magnitudes above 1e307 early."""
    result = _scalarized_result()
    second = [1.0, 0.5, 0.0]
    for first, expected in (
        # The range is below the smallest normal float64; dividing by the floor tiny gives 2.2e-16.
        ([0.0, 5e-324, 0.0], [0.0, 1.0, 0.0]),
        # The documented magnitude limit.
        ([-1e307, 0.0, 1e307], [0.0, 0.5, 1.0]),
    ):
        plotted = plot_point_scalarized_objective_results(
            result, base_objectives=np.column_stack((first, second))
        )
        assert_allclose(_normalized_first_column(plotted), expected, atol=1e-12)
    # This range overflows float64, and Matplotlib axes cannot place these magnitudes.
    with pytest.raises(ValueError, match="must not exceed 1e307 in magnitude"):
        plot_point_scalarized_objective_results(
            result, base_objectives=np.column_stack(([-1e308, 0.0, 1e308], second))
        )


def test_scalarized_projections_mark_only_designs_with_a_recorded_scalar() -> None:
    """Projections omit start and final markers of designs without a recorded scalar."""
    base = _scalarized_result()
    rows = _two_objectives(base.point_history)
    # The initial scalar is infinite (unavailable). Infinite record scalars leave no drawn
    # design; finite ones draw and mark the final design but not the start.
    for scalars, expected in (
        ((np.inf, np.inf), ["recorded order"]),
        ((0.25, 0.5), ["recorded order", "recorded design", "final design"]),
    ):
        result = replace(
            base,
            initial_objective_value=np.inf,
            history=tuple(
                replace(record, objective_value=scalar)
                for record, scalar in zip(base.history, scalars, strict=True)
            ),
        )
        plotted = plot_point_scalarized_objective_results(result, base_objectives=rows)
        projections = [
            axis
            for axis in plotted.axes
            if any(line.get_label() == "recorded order" for line in axis.get_lines())
        ]
        assert len(projections) == 1
        for axis in projections:
            labels = [line.get_label() for line in axis.get_lines()]
            final = "final design"
            assert ("start" in labels, final in labels) == (False, final in expected)
        legend = projections[0].get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == expected


def test_scalarized_view_rejects_an_empty_name_tuple() -> None:
    """An empty ``objective_value_names`` tuple raises instead of selecting default names."""
    with pytest.raises(ValueError, match="objective_value_names must match"):
        plot_point_scalarized_objective_results(_scalarized_result(), objective_value_names=())


def _stack_notes(plot: PlotResult) -> list[str]:
    """Return the texts of the final-stack notes of a scalarized view, on one line each."""
    return [
        " ".join(text.get_text().split())
        for axis in plot.axes
        for text in axis.texts
        if text.get_gid() == "scalarized-final-stack"
    ]


def test_scalarized_projection_counts_the_records_under_the_final_marker() -> None:
    """A note counts the earlier records that share the place of the final marker."""
    base = _scalarized_result()
    # The path (0, 0), (0.5, 0), (1, 0) spreads its records, so no note is drawn.
    assert _stack_notes(plot_point_scalarized_objective_results(base)) == []
    designs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    scalars = 0.5 * np.sum(_two_objectives(designs), axis=1)
    converged = replace(
        base,
        point=designs[-1],
        objective_value=float(scalars[-1]),
        history=tuple(
            IterationRecord(iteration=index, point=design, objective_value=float(scalar))
            for index, (design, scalar) in enumerate(zip(designs[1:], scalars[1:], strict=True), 1)
        ),
    )
    assert _stack_notes(plot_point_scalarized_objective_results(converged)) == [
        "final + 2 earlier records here"
    ]


def test_scalarized_stack_count_uses_the_styled_limits_and_the_final_marker_size() -> None:
    """The stack count follows the plot-option limits and the size of the final marker."""
    result = _scalarized_result()
    close = np.array([[0.0, 0.0], [0.99, 0.0], [1.0, 0.0]])
    assert _stack_notes(plot_point_scalarized_objective_results(result, base_objectives=close)) == [
        "final + 1 earlier record here"
    ]
    # The narrow x limits place the two records about 9 px apart, more than a 7 px marker.
    zoomed = PlotOptions(axes_options={"xlim": (0.9, 1.1)})
    assert (
        _stack_notes(
            plot_point_scalarized_objective_results(
                result, base_objectives=close, plot_options=zoomed
            )
        )
        == []
    )
    # About 9 px apart: outside a default marker, inside a large final marker of 400 pt^2.
    apart = np.array([[0.0, 0.0], [0.95, 0.0], [1.0, 0.0]])
    assert (
        _stack_notes(plot_point_scalarized_objective_results(result, base_objectives=apart)) == []
    )
    large_final = ProgressStyleOptions(optimum_candidate={"s": [1.0, 1.0, 400.0]})
    assert _stack_notes(
        plot_point_scalarized_objective_results(
            result, base_objectives=apart, style_options=large_final
        )
    ) == ["final + 1 earlier record here"]


def test_scalarized_view_closes_its_figure_when_the_plot_options_fail() -> None:
    """A failed call closes the figure that it created and keeps the open figures."""
    figure = plt.figure()
    try:
        before = plt.get_fignums()
        with pytest.raises(ValueError, match="dpi must be finite and positive"):
            plot_point_scalarized_objective_results(
                _scalarized_result(), plot_options=PlotOptions(save_options={"dpi": -1})
            )
        assert plt.get_fignums() == before
    finally:
        plt.close(figure)
