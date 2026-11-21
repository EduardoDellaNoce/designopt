# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the raw objective views of a scalarized run against hand-computed columns.

A scalarized run optimizes one scalar built from two objective columns. The fixture records
three designs whose raw columns, differences, and normalized values follow by hand.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose
from point_plot_fixtures import single_step_result

from designoptpy.core.arrays import FloatArray
from designoptpy.point.plotting import PlotResult, plot_point_scalarized_objective_results
from designoptpy.point.problem import ConstraintValues, OptimizationProblem
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


def _two_objectives(points: FloatArray) -> FloatArray:
    """Return the squared distances of each design to (0, 0) and to (1, 0).

    Parameters
    ----------
    points : FloatArray
        Finite design rows, shape (n_rows, 2).

    Returns
    -------
    FloatArray
        Columns ``x0**2 + x1**2`` and ``(x0 - 1)**2 + x1**2``, shape (n_rows, 2).
    """
    return np.column_stack(
        (points[:, 0] ** 2 + points[:, 1] ** 2, (points[:, 0] - 1.0) ** 2 + points[:, 1] ** 2)
    )


def _scalarized_result(problem: OptimizationProblem | None = None) -> OptimizationResult:
    """Build a recorded path (0, 0), (0.5, 0), (1, 0) at iterations 0, 1, and 3.

    Parameters
    ----------
    problem : OptimizationProblem | None
        Problem to store in the result; None uses :func:`_two_objectives` on ``[-2, 2]**2``.

    Returns
    -------
    OptimizationResult
        Literal result whose recorded scalar is ``0.5 * (f1 + f2)``: 0.5, 0.25, and 0.5.

    Notes
    -----
    The raw columns are ``f1 = [0, 0.25, 1]`` and ``f2 = [1, 0.25, 0]``. The record
    numbers 1 and 3 leave a gap, so a renumbered history would show other x values.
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
        history=(
            IterationRecord(iteration=1, point=designs[1], objective_value=float(scalars[1])),
            IterationRecord(iteration=3, point=designs[2], objective_value=float(scalars[2])),
        ),
    )


def _lines(plot: PlotResult, identifier: str) -> list[tuple[FloatArray, FloatArray]]:
    """Return the x and y data of every line with an artist identifier, in axes order.

    Parameters
    ----------
    plot : PlotResult
        Figure and axes of the view.
    identifier : str
        Artist identifier to match with ``get_gid()``.

    Returns
    -------
    list[tuple[FloatArray, FloatArray]]
        The x and y data of each matching line.
    """
    return [
        (np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float))
        for axis in plot.axes
        for line in axis.get_lines()
        if line.get_gid() == identifier
    ]


def test_scalarized_view_draws_raw_histories_and_final_minus_current_differences() -> None:
    """Draw each raw column, its final-minus-current difference, and both normalized forms.

    No inputs.

    Returns
    -------
    None
        Assertions raise if the drawn data changes.

    Notes
    -----
    The raw columns are ``f1 = [0, 0.25, 1]`` and ``f2 = [1, 0.25, 0]`` at iterations
    ``[0, 1, 3]``. The final row is ``(1, 0)``, so the differences are ``[1, 0.75, 0]`` and
    ``[-1, -0.25, 0]``. Each column spans ``[0, 1]``, so normalization keeps the values and
    the normalized differences equal the differences.

    Regression: a wrong difference sign, renumbered iterations, or a wrong normalization.
    """
    plotted = plot_point_scalarized_objective_results(_scalarized_result())
    f1, f2 = [0.0, 0.25, 1.0], [1.0, 0.25, 0.0]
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
    """Supplied raw rows replace the objective callback, and the scalar colors the projections.

    No inputs.

    Returns
    -------
    None
        Assertions raise if the view calls the objective or loses the recorded scalar.

    Notes
    -----
    The stored objective raises, so any callback would fail the plot. Each projection colors
    the recorded designs by ``result.objective_history`` (0.5, 0.25, 0.5).

    Regression: an extra callback despite supplied rows.
    """

    def refuse(points: FloatArray) -> NoReturn:
        """Fail on every call, so the test detects a callback.

        Parameters
        ----------
        points : FloatArray
            Design rows of a callback that must not happen.

        Returns
        -------
        None
            This callback never returns.

        Raises
        ------
        AssertionError
            Always.
        """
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
    assert len(projections) == 2
    for projection in projections:
        assert_allclose(np.asarray(projection.get_array()), result.objective_history, atol=1e-12)


def test_scalarized_view_rejects_one_column_and_a_pareto_result() -> None:
    """Reject a one-column objective and a Pareto archive result before drawing.

    No inputs.

    Returns
    -------
    None
        Assertions raise if either input draws a figure.

    Notes
    -----
    One column is the objective history that the dashboard draws, not a scalarized run. A
    Pareto archive result has its own view. The archive below repeats the literal fields of
    the Pareto fixture of the result-plot tests.

    Regression: a silent one-objective "multiobjective" view.
    """
    one_column = _scalarized_result(
        OptimizationProblem.from_bounds(
            lambda points: points[:, 0] ** 2, [0.0, 0.0], [-2.0, -2.0], [2.0, 2.0]
        )
    )
    with pytest.raises(ValueError, match="at least two objective columns"):
        plot_point_scalarized_objective_results(one_column)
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
    """Return the drawn normalized values of the first objective column.

    Parameters
    ----------
    plot : PlotResult
        Figure and axes of the view.

    Returns
    -------
    FloatArray
        y data of the first ``"scalarized-normalized"`` line, shape (n_designs,).
    """
    return _lines(plot, "scalarized-normalized")[0][1]


def test_scalarized_normalization_covers_tiny_and_large_finite_ranges() -> None:
    """Normalize extreme finite ranges onto [0, 1], and reject magnitudes above 1e307 early.

    No inputs.

    Returns
    -------
    None
        Assertions raise if a normalized column misses its range or a late library error
        replaces the input check.

    Notes
    -----
    The first column ``[0, 5e-324, 0]`` has a range below the smallest normal float64, so a
    division by the floor ``tiny`` would give ``[0, 2.2e-16, 0]`` instead of ``[0, 1, 0]``. The
    column ``[-1e307, 0, 1e307]`` lies at the documented magnitude limit and maps to
    ``[0, 0.5, 1]``. The column ``[-1e308, 0, 1e308]`` has a range that overflows float64 and
    magnitudes that Matplotlib axes cannot place, so the view rejects it before drawing.

    Regression: an overflowing or floored normalization, or a late Matplotlib error for
    magnitudes outside the supported domain.
    """
    result = _scalarized_result()
    second = [1.0, 0.5, 0.0]
    for first, expected in (
        ([0.0, 5e-324, 0.0], [0.0, 1.0, 0.0]),
        ([-1e307, 0.0, 1e307], [0.0, 0.5, 1.0]),
    ):
        plotted = plot_point_scalarized_objective_results(
            result, base_objectives=np.column_stack((first, second))
        )
        assert_allclose(_normalized_first_column(plotted), expected, atol=1e-12)
    with pytest.raises(ValueError, match="must not exceed 1e307 in magnitude"):
        plot_point_scalarized_objective_results(
            result, base_objectives=np.column_stack(([-1e308, 0.0, 1e308], second))
        )


def test_scalarized_projections_mark_only_designs_with_a_recorded_scalar() -> None:
    """Omit the start and final markers of designs whose recorded scalar is unavailable.

    No inputs.

    Returns
    -------
    None
        Assertions raise if a projection marks a design that it does not draw.

    Notes
    -----
    The fixture path gets an infinite (unavailable) initial scalar. With infinite record
    scalars, no recorded scalar is finite, so the projections draw no design and no end
    marker, and the legend names only the recorded order. With the finite record scalars, the
    final design is drawn and marked, but the start design is not.

    Regression: start and final markers, with legend entries, for designs that the
    projections do not draw.
    """
    base = _scalarized_result()
    rows = _two_objectives(base.point_history)
    for scalars, expected in (
        ((np.inf, np.inf), ["recorded order"]),
        ((0.25, 0.5), ["recorded order", "recorded design", "final"]),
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
        assert len(projections) == 2
        for axis in projections:
            labels = [line.get_label() for line in axis.get_lines()]
            assert ("start" in labels, "final" in labels) == (False, "final" in expected)
        legend = projections[0].get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == expected


def test_scalarized_view_rejects_an_empty_name_tuple() -> None:
    """Reject an empty ``objective_value_names`` tuple for a two-objective run.

    No inputs.

    Returns
    -------
    None
        Assertions raise if the empty tuple draws a figure with default names.

    Notes
    -----
    Only None selects the default names. A supplied tuple, also an empty one, must hold one
    name per objective column.

    Regression: an empty tuple that bypasses the name-count check.
    """
    with pytest.raises(ValueError, match="objective_value_names must match"):
        plot_point_scalarized_objective_results(_scalarized_result(), objective_value_names=())
