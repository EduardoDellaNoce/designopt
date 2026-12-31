# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the distinction between analysis, verification and solver completion."""

from pathlib import Path

from designoptpy import mdo
from designoptpy.point.adapters import ScipyMinimizeOptions


def test_loose_feedback_does_not_certify_the_design(tmp_path: Path) -> None:
    """A completed feedback solve can still fail the run's agreement criterion."""
    x = mdo.Design("x", 1.0, bounds=(0, 3))
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("loop", lambda u: u.mean(axis=1), (x, y), (y,)),),
        (mdo.Term(lambda u: (u - 1) ** 2, (x,)),),
    )
    method = mdo.MDF(mdo.AnalysisOptions(tolerance=0.1))
    run = mdo.solve(model, method, tolerance=1e-6, initial_couplings={y: 0.0})
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.RunRecord)
    assert saved == mdo.record_run(run)
    assert saved.final is not None and saved.final.converged.all()
    assert saved.status == "verification_failed"
    assert saved.consistent is False and saved.feasible is False and not saved.success
    assert saved.best_feasible is None


def test_work_limit_preserves_feasible_probes_without_history(tmp_path: Path) -> None:
    """An interrupted run must retain its best feasible probe without promoting it."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("identity", lambda u: u, (x,), (y,)),),
        (mdo.Term(lambda u: u**2, (y,)),),
    )
    cases = tuple(
        mdo.Case(str(i), mdo.MDF(), options=ScipyMinimizeOptions(scipy_options={"maxiter": i}))
        for i in (5, 10)
    )
    study = mdo.compare(
        model, cases, max_discipline_rows=1, history_options=mdo.HistoryOptions(history_limit=0)
    )
    saved = mdo.read_study(study.write(tmp_path))
    assert saved.cases == study.cases
    a, b = saved.runs
    assert a.settings["solver_options"] != b.settings["solver_options"]
    assert a.first_feasible == a.best_feasible == study.runs[0].best_feasible
    assert a.best_feasible is not None and a.best_feasible.objective_value == 1
    assert a.status == "max_discipline_rows" and not a.history and a.final is None
    assert a.feasible is None and not a.success


def test_a_small_step_can_produce_an_inconsistent_response(tmp_path: Path) -> None:
    """A strongly amplified error must not certify the returned response vector."""
    x = mdo.Design("x", 0.0, bounds=(0, 0), owner="branch")
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("branch", lambda u: 1e-8 + 1e8 * u, (y,), (y,)),),
        (mdo.Term(lambda u: u**2, (y,), owner="branch"),),
    )
    controls = mdo.CoordinationOptions(
        analysis=mdo.AnalysisOptions(method="jacobi", relaxation=1e-8, tolerance=1e-6),
        max_iterations=1,
    )
    run = mdo.solve(model, mdo.MDOIS(), initial_couplings={y: 0.0}, coordination_options=controls)
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert saved == mdo.record_run(run)
    assert run.final is not None and run.final.response_check is not None
    assert abs(run.final.consistency[0]) < run.tolerance < run.final.scaled_error
    assert not run.success and not run.consistent and run.best_feasible is None
