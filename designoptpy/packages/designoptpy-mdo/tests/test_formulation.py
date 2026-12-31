# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check multidisciplinary feasible (MDF) and individual discipline feasible (IDF) solves."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.mdo import (
    IDF,
    MDF,
    AnalysisOptions,
    Design,
    Discipline,
    HistoryOptions,
    Output,
    Problem,
    Term,
    formulate,
    solve,
)


def test_idf_shares_targets_and_scales_only_solver_residuals() -> None:
    """A shared component must reach every consumer unchanged, even after its producer runs."""
    x = Design("x", 3.0)
    y = Output("y", width=2, scale=[1.0, 4.0])
    a, b = Output("a"), Output("b")
    problem = Problem(
        (x,),
        (
            Discipline("producer", lambda u: np.column_stack((u, 2 * u)), (x,), (y,)),
            Discipline("first", lambda u: u + 1, (y[1],), (a,)),
            Discipline("second", lambda u: u - 1, (y[1],), (b,)),
        ),
        objectives=(Term(lambda u: u.sum(axis=1), (y[1], a, b)),),
        equalities=(Term(lambda u: u - 6, (y[1],)),),
    )
    form = formulate(problem, IDF(), initial_couplings={y: [0.0, 2.0]})
    assert form.variables == ("x", "target:y[1]")
    rows = np.array([[3.0, 2.0], [1.0, 4.0]])
    trial = form.evaluate(rows)
    np.testing.assert_array_equal(trial.objectives, [10, 10])
    np.testing.assert_array_equal(trial.consistency, [[-4], [2]])
    residuals = form.point_problem.evaluate_constraints(rows)
    np.testing.assert_array_equal(residuals.equality, [[0, -1], [-4, 0.5]])
    assert form.evaluate(rows.copy()).number == 1
    rows[1, 0] = np.nextafter(1.0, 2.0)
    assert form.evaluate(rows).number == 2


@pytest.mark.parametrize("architecture", [MDF(), IDF()])
def test_architectures_find_same_constrained_minimum(architecture: MDF | IDF) -> None:
    """At consistency a = 4x/3 and b = 5x/3, so b >= 5 requires x >= 3."""
    x = Design("x", 4.0, (0.0, 6.0))
    a, b = Output("a"), Output("b")
    problem = Problem(
        (x,),
        (
            Discipline("first", lambda u: u[:, 0] + 0.2 * u[:, 1], (x, b), (a,)),
            Discipline("second", lambda u: u[:, 0] + 0.5 * u[:, 1], (x, a), (b,)),
        ),
        objectives=(Term(lambda u: u[:, 0] ** 2 + u[:, 1] ** 2 / 4, (x, a)),),
        inequalities=(Term(lambda u: 5 - u, (b,)),),
    )
    result = solve(
        problem,
        architecture,
        initial_couplings={a: 4.0, b: 5.0},
        history_options=HistoryOptions(history_limit=1),
    )
    assert result.success and result.feasible and result.consistent
    assert result.point_result is not None and result.point_result.success
    assert result.design is not None and result.final is not None
    np.testing.assert_allclose(result.design, [3.0], atol=1e-6)
    np.testing.assert_allclose(result.outputs[a], [4.0], atol=1e-6)
    assert result.objective_value == pytest.approx(13.0)
    assert result.history == (result.final,)
    assert result.final.discipline_rows == sum(result.rows.values())
    assert result.final.number == result.n_evaluations > 1


def test_failed_analysis_and_row_limit_stop_before_objective() -> None:
    """An incomplete model must never send an objective to Point."""
    x, y = Design("x", 1.0), Output("y")

    def unexpected(u: FloatArray) -> FloatArray:
        """Reject a call on an incomplete analysis."""
        pytest.fail(f"Objective ran on {u}")

    problem = Problem(
        (x,),
        (Discipline("loop", lambda u: u.sum(axis=1), (x, y), (y,)),),
        objectives=(Term(unexpected, (y,)),),
    )
    architecture = MDF(AnalysisOptions(max_sweeps=2))
    failed = solve(problem, architecture, initial_couplings={y: 0.0})
    assert failed.status == "analysis_failed" and not failed.success
    assert failed.failed_analysis is not None and not failed.failed_analysis.converged[0]
    limited = solve(problem, architecture, initial_couplings={y: 0.0}, max_discipline_rows=1)
    assert limited.status == "max_discipline_rows" and not limited.success
    assert limited.rows == limited.calls == {"loop": 1}
    assert limited.feasible is None and limited.final is None


def test_scaled_equation_is_representable_when_raw_difference_overflows() -> None:
    """Scaling large opposite values must recover the finite solver equality."""
    x, y = Design("x", 1.0), Output("y", scale=1e308)
    problem = Problem(
        (x,),
        (Discipline("negate", lambda u: -u, (y,), (y,)),),
        objectives=(Term(lambda u: u, (x,)),),
    )
    form = formulate(problem, IDF(), initial_couplings={y: 1e308})
    with np.errstate(over="raise"):
        trial = form.evaluate([[1.0, 1e308], [1.0, -1e308]])
        equalities = form.point_problem.evaluate_constraints(trial.packed).equality
    np.testing.assert_array_equal(equalities, [[2.0], [-2.0]])
    np.testing.assert_array_equal(trial.consistency, [[np.inf], [-np.inf]])


def test_moving_asymptotes_can_solve_a_bounded_inequality() -> None:
    """A scalar inequality must reach Point's method of moving asymptotes."""
    x, y = Design("x", 1.5, bounds=(0, 2)), Output("y")
    problem = Problem(
        (x,),
        (Discipline("square", lambda u: u**2, (x,), (y,)),),
        objectives=(Term(lambda u: u, (y,)),),
        inequalities=(Term(lambda u: 1 - u, (x,)),),
    )
    result = solve(problem, MDF(), solver="mma")
    assert result.success and result.feasible and result.design is not None
    np.testing.assert_allclose(result.design, [1.0], atol=1e-5)
