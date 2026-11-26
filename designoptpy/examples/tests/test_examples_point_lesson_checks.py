# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the independent lesson check, the comparison figures, and the swarm stability terms.

The point-optimization lessons share ``examples/simple_examples/point_lessons.py``. Its check
evaluates the original functions again at a returned design. The cases here are hand-built
runs with known answers, so no solver runs. pytest.mark.parametrize runs a test once for each
specified input case.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from examples.simple_examples.point_lessons import (
    INVALID_NUMERICAL_RESULT,
    PointLesson,
    PointRun,
    plot_point_lesson,
    summarize_point_result,
    swarm_order_two_terms,
)

_NAN = math.nan


def _sum_of_squares(points: FloatArray) -> FloatArray:
    """Return ``x1**2 + x2**2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Objective values, shape (n_samples,).
    """
    return np.sum(points**2, axis=1)


def _x1_at_most_half(points: FloatArray) -> FloatArray:
    """Return the inequality residual ``x1 - 0.5`` (feasible at or below zero).

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Residuals, shape (n_samples, 1).
    """
    return points[:, [0]] - 0.5


def _lesson(
    constrained: bool, references: list[list[float]], reference_objective: float = 0.0
) -> PointLesson:
    """Build the lesson of the check cases on the box ``[-3, 3]^2``.

    Parameters
    ----------
    constrained : bool
        Add the inequality ``x1 - 0.5 <= 0``.
    references : list of list of float
        Analytical minima, one row each.
    reference_objective : float, default=0.0
        Objective value at the minima.

    Returns
    -------
    PointLesson
        The lesson with the objective ``x1**2 + x2**2``.
    """
    problem = OptimizationProblem.from_bounds(
        _sum_of_squares,
        [0.0, 0.0],
        [-3.0, -3.0],
        [3.0, 3.0],
        constraints=NonlinearConstraints(inequality=_x1_at_most_half) if constrained else None,
    )
    return PointLesson(
        name="check case",
        problem=problem,
        reference_points=references,
        reference_objective=reference_objective,
    )


def _run(point: list[float], objective_value: float, status: str, success: bool) -> PointRun:
    """Build a hand-made run whose path holds only its returned design.

    Parameters
    ----------
    point : list of float
        Returned design.
    objective_value : float
        Returned objective, NaN allowed.
    status : str
        Solver status value.
    success : bool
        Solver success verdict.

    Returns
    -------
    PointRun
        The run, with three completed iterations.
    """
    return PointRun(
        method="hand-built",
        point=point,
        objective_value=objective_value,
        status=status,
        n_iterations=3,
        solver_success=success,
        iterations=[0.0],
        path=[point],
        path_objectives=[objective_value],
    )


# (case, constrained, references, point, objective, status, success, tolerance, expected)
# The expected fields are recomputed objective, reason, violation, feasible, useful completion,
# distance, and objective error.
_CASES: list[
    tuple[
        str,
        bool,
        list[list[float]],
        list[float],
        float,
        str,
        bool,
        float,
        tuple[float, str, float | None, bool | None, bool, float | None, float | None],
    ]
] = [
    (
        "a",
        False,
        [[0.0, 0.0], [2.0, 0.0]],
        [1.9, 0.1],
        3.62,
        "max_iterations",
        False,
        1e-6,
        (
            3.6199999999999997,
            "max_iterations",
            0.0,
            True,
            False,
            0.14142135623730956,
            3.6199999999999997,
        ),
    ),
    (
        "b",
        False,
        [[0.0, 0.0], [2.0, 0.0]],
        [1.9, 0.1],
        3.62,
        "converged",
        True,
        1e-6,
        (3.6199999999999997, "converged", 0.0, True, True, 0.14142135623730956, 3.6199999999999997),
    ),
    (
        "c",
        True,
        [[0.0, 0.0]],
        [0.500002, 0.0],
        0.25,
        "converged",
        True,
        1e-6,
        (
            0.25000200000399997,
            "converged",
            1.999999999946489e-06,
            False,
            False,
            0.500002,
            0.25000200000399997,
        ),
    ),
    (
        "d",
        True,
        [[0.0, 0.0]],
        [0.500002, 0.0],
        0.25,
        "converged",
        True,
        1e-5,
        (
            0.25000200000399997,
            "converged",
            1.999999999946489e-06,
            True,
            True,
            0.500002,
            0.25000200000399997,
        ),
    ),
    (
        "e",
        True,
        [[0.0, 0.0]],
        [-3.001, 0.0],
        9.0,
        "converged",
        True,
        1e-6,
        (9.006001, "converged", 0.0009999999999998899, False, False, 3.001, 9.006001),
    ),
    (
        "f",
        True,
        [[0.0, 0.0]],
        [0.5, 0.0],
        _NAN,
        "converged",
        True,
        1e-6,
        (0.25, INVALID_NUMERICAL_RESULT, None, None, False, 0.5, 0.25),
    ),
    (
        "g",
        True,
        [[0.0, 0.0]],
        [_NAN, 0.0],
        0.25,
        "stalled",
        False,
        1e-6,
        (_NAN, INVALID_NUMERICAL_RESULT, None, None, False, None, None),
    ),
]


def _assert_optional_close(actual: float | None, expected: float | None) -> None:
    """Assert that two optional numbers are both None or close.

    Parameters
    ----------
    actual, expected : float or None
        Checked and expected values. NaN equals NaN.

    Returns
    -------
    None
        No return value. A failed assertion reports the difference.
    """
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-15, equal_nan=True)


@pytest.mark.parametrize(
    (
        "case",
        "constrained",
        "references",
        "point",
        "objective",
        "status",
        "success",
        "tolerance",
        "expected",
    ),
    _CASES,
    ids=[case[0] for case in _CASES],
)
def test_point_run_summaries_match_reference_vectors(
    case: str,
    constrained: bool,
    references: list[list[float]],
    point: list[float],
    objective: float,
    status: str,
    success: bool,
    tolerance: float,
    expected: tuple[float, str, float | None, bool | None, bool, float | None, float | None],
) -> None:
    """The check reports the hand-derived fields of seven stopped, converged, and invalid runs.

    Parameters
    ----------
    case : str
        Case label a to g, the cases of the reference-vector file
        ``G243-point-lesson-checks.json``.
    constrained : bool
        Whether the lesson has the inequality ``x1 - 0.5 <= 0``.
    references : list of list of float
        Analytical minima.
    point : list of float
        Returned design of the run.
    objective : float
        Returned objective of the run.
    status : str
        Solver status of the run.
    success : bool
        Solver success verdict of the run.
    tolerance : float
        Feasibility tolerance of the check.
    expected : tuple
        Recomputed objective, termination reason, violation, verdict, useful completion,
        distance, and objective error.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The objective is ``x1**2 + x2**2`` on ``[-3, 3]^2``. Case a keeps the stopped status, and
    its distance is to the nearer minimum ``[2, 0]``: ``sqrt(0.1**2 + 0.1**2)``. Cases c and d
    exceed ``x1 <= 0.5`` by ``2e-6``: infeasible at the tolerance ``1e-6``, feasible at
    ``1e-5``, where success and feasibility make a useful completion. Case e leaves the lower
    bound by ``1e-3``. Case f returned a NaN objective at a finite design: the callbacks run,
    but the result is numerically invalid. Case g has a NaN design: no callback runs.

    Regression: a solver status overwritten by the check, a bound excess ignored, a loose
    verdict at a strict tolerance, or a numerically invalid run reported as feasible.
    """
    summary = summarize_point_result(
        _lesson(constrained, references),
        _run(point, objective, status, success),
        feasibility_tolerance=tolerance,
    )
    recomputed, reason, violation, feasible, useful, distance, error = expected
    assert_allclose(summary.recomputed_objective, recomputed, rtol=1e-12, equal_nan=True)
    assert summary.termination_reason == reason
    _assert_optional_close(summary.constraint_violation, violation)
    assert summary.feasible is feasible
    assert summary.useful_completion is useful
    _assert_optional_close(summary.reference_distance, distance)
    _assert_optional_close(summary.objective_error, error)


def _shifted_bowl(points: FloatArray) -> FloatArray:
    """Return ``(x1 - 1)**2 + (x2 - 1)**2`` for each design row.

    Parameters
    ----------
    points : FloatArray
        Finite design matrix of shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Objective values, shape (n_samples,), zero at ``[1, 1]``.
    """
    return np.sum((points - 1.0) ** 2, axis=1)


def _find(figure: Figure, gid: str) -> list[Artist]:
    """Return the artists of a figure with one identifier.

    Parameters
    ----------
    figure : Figure
        Figure to search.
    gid : str
        Artist identifier.

    Returns
    -------
    list of Artist
        Every artist whose ``get_gid()`` equals ``gid``.
    """
    return [artist for artist in figure.findobj() if artist.get_gid() == gid]


def test_lesson_figures_draw_each_path_and_its_objective_error() -> None:
    """The figures draw one path and one error line per run with the exact run data.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The lesson minimizes ``(x1 - 1)**2 + (x2 - 1)**2`` with ``x1 - 1.5 <= 0`` on
    ``[-3, 3]^2``; the minimum is ``[1, 1]`` with value zero. The first run moves from
    ``[0, 0]`` to the minimum, so its errors are ``[2, 0]``; the second moves from ``[2, 2]`` to
    ``[1.5, 1.5]``, so its errors are ``[2, 0.5]``. The exact zero error adds the note.
    The folder conftest closes the figures.

    Regression: a missing or misaligned path, an error measured from the final value instead of
    the reference, or a lost boundary.
    """
    problem = OptimizationProblem.from_bounds(
        _shifted_bowl,
        [0.0, 0.0],
        [-3.0, -3.0],
        [3.0, 3.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, [0]] - 1.5),
    )
    lesson = PointLesson(
        name="shifted bowl", problem=problem, reference_points=[[1.0, 1.0]], reference_objective=0.0
    )
    paths = ([[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [1.5, 1.5]])
    path_objectives = ([2.0, 0.0], [2.0, 0.5])
    summaries = [
        summarize_point_result(
            lesson,
            PointRun(
                method=f"run {index}",
                point=path[-1],
                objective_value=values[-1],
                status="converged",
                n_iterations=1,
                solver_success=True,
                iterations=[0.0, 1.0],
                path=path,
                path_objectives=values,
            ),
        )
        for index, (path, values) in enumerate(zip(paths, path_objectives, strict=True))
    ]
    with plt.ioff():
        path_figure, error_figure = plot_point_lesson(lesson, summaries)
    for index, (path, errors) in enumerate(zip(paths, ([2.0, 0.0], [2.0, 0.5]), strict=True)):
        (path_line,) = _find(path_figure, f"search-path-{index}")
        assert isinstance(path_line, Line2D)
        assert_allclose(np.column_stack(path_line.get_data()), path, atol=1e-12)
        (error_line,) = _find(error_figure, f"objective-error-{index}")
        assert isinstance(error_line, Line2D)
        assert_allclose(error_line.get_xdata(), [0.0, 1.0], atol=1e-12)
        assert_allclose(error_line.get_ydata(), errors, atol=1e-12)
    assert _find(path_figure, "constraint-boundary")
    assert len(_find(error_figure, "zero-error-note")) == 1


# (inertia, cognitive, social, expected left and right, or None)
_SWARM_CASES: list[tuple[float, float, float, tuple[float, float] | None]] = [
    (0.7298, 1.49618, 1.49618, (0.808494612408, 0.6601223468378)),
    (0.95, 0.9, 1.9, (0.19012500000000015, 0.7333750000000001)),
    (0.7298, 0.0, 3.3, (0.808494612408, 1.5715141444079999)),
    (1.0, 1.0, 1.0, None),
    (-0.5, 1.0, 1.0, (0.375, 0.4583333333333333)),
    (0.001, 0.0, 0.0, (1.0009989989999997, 1.0009989989999997)),
]


@pytest.mark.parametrize(("inertia", "cognitive", "social", "expected"), _SWARM_CASES)
def test_swarm_order_two_terms_match_reference_vectors(
    inertia: float, cognitive: float, social: float, expected: tuple[float, float] | None
) -> None:
    """The order-2 terms match the formula, including the unstable asymmetric swarm.

    Parameters
    ----------
    inertia, cognitive, social : float
        Swarm coefficients of one case of ``G242-swarm-order-two-terms.json``.
    expected : tuple of float, or None
        Expected ``(left, right)``, or None outside every stability region.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The default lesson swarm is stable (``0.8085 > 0.6601``). ``w = 0.95, c1 = 0.9, c2 = 1.9``
    and ``w = 0.7298, c1 = 0, c2 = 3.3`` are unstable. The second asymmetric swarm passes the
    sum test ``c1 + c2 < 24 (1 - w**2) / (7 - 5 w)``, which is exact only for equal
    coefficients. ``|w| = 1`` lies outside every stability region. ``c1 = c2 = 0`` is the
    equality case ``left = right``: the particles feel no attraction, so the test must not
    report a stable swarm. A negative cognitive coefficient and coefficients above ``1e150``
    are outside the domain.

    Regression: the sum test that passes an unstable asymmetric swarm, rounded terms that
    report the equality case of zero coefficients as stable, or an uncontrolled overflow of
    the coefficient squares.
    """
    terms = swarm_order_two_terms(inertia, cognitive, social)
    if expected is None:
        assert terms is None
    else:
        assert terms is not None
        assert_allclose(terms, expected, rtol=1e-12)
        assert (terms[0] > terms[1]) is (expected[0] > expected[1])
    with pytest.raises(ValueError, match="nonnegative"):
        swarm_order_two_terms(0.7298, -1.0, 1.0)
    with pytest.raises(ValueError, match="1e150"):
        swarm_order_two_terms(0.5, 1e200, 1e200)
