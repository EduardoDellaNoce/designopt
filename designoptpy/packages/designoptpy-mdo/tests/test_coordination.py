# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the evidence that distributed methods share at the system boundary."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.analysis import HistoryOptions
from designoptpy.mdo.coordination import CoordinationOptions, CoordinationStop, Session, Values
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term
from designoptpy.mdo.states import LocalSolveOptions


def _session(*, limit: int | None = None, controls: HistoryOptions | None = None) -> Session:
    """Return one local design linked to a shared design by a feedback response."""
    a = Design("a", 1.0, bounds=(0, 3))
    b = Design("b", 2.0, owner="branch")
    y = Output("y", scale=2.0)
    d = Discipline("branch", lambda u: u.sum(axis=1) / 2, (a, b, y), (y,))
    problem = Problem(
        (a, b),
        (d,),
        objectives=(Term(lambda u: u**2, (y,)), Term(lambda u: u, (b,), owner="branch")),
        inequalities=(Term(lambda u: u - 3.0, (y,)),),
    )
    return Session(
        problem, initial_couplings={y: 0.0}, max_discipline_rows=limit, history_options=controls
    )


def test_verification_uses_the_submitted_inputs_and_exact_responses() -> None:
    """A low target cost cannot establish feasibility or a successful optimization."""
    session = _session()
    proposal = np.array([1.0])
    assert not session.record(session.x, proposal)
    proposal[:] = 3.0
    session.finish()
    result = session.result("probe", session.options)
    assert not result.success and result.status == "verification_failed"
    assert result.final is not None
    np.testing.assert_array_equal(result.final.outputs, [1.0])
    np.testing.assert_array_equal(result.final.responses, [2.0])
    np.testing.assert_array_equal(result.final.consistency, [-1.0])
    assert result.final.scaled_error == 0.5
    assert result.objective_value == 6.0 and result.constraints_satisfied
    assert result.feasible is False and result.consistent is False
    assert not result.final.outputs.flags.writeable


def test_history_thinning_keeps_the_final_check_and_actual_work() -> None:
    """Copy disagreements must still reject a converged equilibrium with no history."""
    session = _session(controls=HistoryOptions(history_limit=0))
    y = session.analyze(session.x, session.y)
    np.testing.assert_allclose(y, [3.0])
    assert not session.record(session.x, y, mismatch=np.array([-0.25]))
    assert session.final is not None and session.final.scaled_error == 0.25
    assert session.record(session.x, y)
    session.finish()
    result = session.result("probe", session.options)
    assert result.success and result.feasible
    assert result.final is not None and result.final.number == 2 and not result.history
    assert result.final.discipline_rows == result.rows["branch"] > 2


def test_row_cap_stops_a_nested_analysis_and_preserves_previous_checks() -> None:
    """A row limit must include checks and interrupted feedback sweeps."""
    session = _session(limit=2)
    assert session.record(session.x, np.array([3.0]))
    with pytest.raises(CoordinationStop, match="max_discipline_rows"):
        session.analyze(session.x, np.array([0.0]))
    result = session.result("probe", CoordinationOptions())
    assert result.status == "max_discipline_rows" and not result.success
    assert result.feasible and result.final is not None
    assert result.final.discipline_rows == 1
    assert result.calls["branch"] == result.rows["branch"] == 2


def test_failed_fixed_subproblem_cannot_be_ignored() -> None:
    """A branch without free variables must meet its local constraints."""
    session = _session()
    empty = np.empty(0)
    with pytest.raises(CoordinationStop, match="subproblem_failed"):
        session.minimize("branch", empty, empty, empty, lambda _: Values(0.0, empty, np.ones(1)))
    result = session.result("probe", session.options)
    assert result.final is None and result.success is False
    assert result.pending[-1].status == "infeasible"


def test_point_solver_shares_across_objective_and_constraint_calls() -> None:
    """The same trial must reuse the nested optimization for both scalar calls."""
    session = _session()
    seen: set[float] = set()

    def evaluate(z: FloatArray) -> Values:
        """Minimize a square above one while rejecting repeated work."""
        assert z[0] not in seen
        seen.add(float(z[0]))
        return Values(float(z[0] ** 2), 1.0 - z, np.empty(0))

    end = session.minimize("system", np.array([1.5]), np.zeros(1), np.array([2.0]), evaluate)
    np.testing.assert_allclose(end, [1.0], atol=1e-6)
    assert session.pending[-1].metrics["evaluations"] == len(seen)


def test_unsolved_discipline_records_its_residual_and_all_equation_rows() -> None:
    """A local equation solver can fail before the first coordination step."""
    x, y = Design("x", 1.0), Output("y")
    seen: list[int] = []

    def no_root(inputs: FloatArray) -> FloatArray:
        """Return the residual of an equation with no real root."""
        seen.append(len(inputs))
        return inputs[:, 1] ** 2 + 1

    d = Discipline("branch", None, (x,), (y,), residual=no_root, local_solve=LocalSolveOptions(0.0))
    model = Problem((x,), (d,), objectives=(Term(lambda u: u, (y,)),))
    session = Session(model)
    with pytest.raises(CoordinationStop, match="local_solve_failed"):
        session.analyze(session.x, session.y)
    result = session.result("probe", session.options)
    assert result.final is None and not result.success
    assert result.rows[d.name] == sum(seen) > 1
    assert result.calls[d.name] == len(seen)
    np.testing.assert_array_equal(result.pending[-1].metrics["residuals"], [1.0])
