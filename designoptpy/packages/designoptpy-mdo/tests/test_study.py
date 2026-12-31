# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect model ownership and the distinction between skipped and attempted runs."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.plotting import plot_session, plot_study
from designoptpy.point.adapters import ScipyMinimizeOptions


def test_invalid_late_case_stops_before_the_first_model_call() -> None:
    """Skipping incompatible architectures must never hide invalid settings in a later case."""

    def unexpected(_: FloatArray) -> FloatArray:
        pytest.fail("The first case started before all settings were checked.")

    x = mdo.Design("x", 1.0, bounds=(0, 3))
    a, b = mdo.Output("a", bounds=(0, 3)), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", unexpected, (x,), (a,)),
            mdo.Discipline("next", unexpected, (a,), (b,)),
        ),
        (mdo.Term(unexpected, (b,)),),
    )
    with pytest.raises(ValueError, match="Missing initial"):
        mdo.compare(model, (mdo.MDF(), mdo.IDF()), skip_incompatible=True)
    with pytest.raises(ValueError, match="bounds"):
        mdo.compare(model, (mdo.MDF(), mdo.CO1()), initial_couplings={a: 4.0})
    wrong = mdo.Case("wrong", mdo.MDF(), solver="sqp", options=ScipyMinimizeOptions())
    with pytest.raises(TypeError, match="solver options"):
        mdo.compare(model, (mdo.MDF(), wrong))
    invalid = mdo.Case("invalid", mdo.MDF(), coordination_options=mdo.CoordinationOptions())
    with pytest.raises(ValueError, match="coordination options"):
        mdo.compare(model, (mdo.MDF(), invalid))
    bounded = mdo.Case("bounded", mdo.MDF(), options=ScipyMinimizeOptions(method="BFGS"))
    with pytest.raises(ValueError, match=r"bounded.*BFGS.*bounds"):
        mdo.compare(model, (mdo.MDF(), bounded))
    generated = mdo.Case("targets", mdo.IDF(), options=ScipyMinimizeOptions(method="COBYLA"))
    with pytest.raises(ValueError, match=r"targets.*COBYLA.*equality"):
        mdo.compare(model, (mdo.MDF(), generated), initial_couplings={a: 1.0})
    skipped = mdo.Case("missing", mdo.SAND(), options=ScipyMinimizeOptions(method="Newton-CG"))
    with pytest.raises(ValueError, match=r"missing.*gradient"):
        mdo.compare(model, (mdo.MDF(), skipped), skip_incompatible=True)
    unlimited = mdo.Design("unlimited", 1.0)
    free = mdo.Problem(
        (unlimited,), (mdo.Discipline("first", unexpected, (unlimited,), (b,)),), model.objectives
    )
    controls = mdo.CoordinationOptions(
        system_solver=mdo.SubproblemSolver("scipy-differential-evolution")
    )
    with pytest.raises(ValueError, match=r"ATC.*finite bounds"):
        mdo.compare(free, (mdo.MDF(), mdo.ATC()), coordination_options=controls)
    skipped = mdo.Case("skipped", mdo.SAND(), solver="mistyped")
    with pytest.raises(ValueError, match=r"skipped.*unknown solver"):
        mdo.compare(model, (mdo.MDF(), skipped), skip_incompatible=True)
    controls = mdo.CoordinationOptions(
        system_solver=mdo.SubproblemSolver("scipy-minimize", bounded.options)
    )
    with pytest.raises(ValueError, match=r"ATC.*BFGS.*bounds"):
        mdo.compare(
            model, (mdo.MDF(), mdo.ATC()), initial_couplings={a: 1.0}, coordination_options=controls
        )


def test_reassigning_a_vector_preserves_column_order_and_original_problem() -> None:
    """Changing owners must preserve the order of sliced inputs and the output key."""
    x = mdo.Design("x", [2.0, 3.0])
    y = mdo.Output("y")
    d = mdo.Discipline("subtract", lambda u: u[:, 0] - u[:, 1], (x[1], x[0]), (y,))
    cost = mdo.Term(lambda u: u.sum(axis=1), (y, x[1]))
    problem = mdo.Problem((x,), (d,), (cost,))
    assignment = mdo.Decomposition(local_designs={d: (x,)}, local_objectives={d: (cost,)})
    bound = assignment.apply(problem)
    assert bound.designs[0].owner == bound.objectives[0].owner == d.name
    assert x.owner is None and cost.owner is None
    assert bound.columns(x) == (0, 1)
    assert mdo.Decomposition().apply(bound).columns(x[1]) == (1,)
    assert bound.disciplines[0].outputs[0] is y
    np.testing.assert_allclose(mdo.analyze(bound, [2.0, 3.0]).values, [[2, 3, 1]])
    with pytest.raises(ValueError, match="Conflicting"):
        mdo.Decomposition(local_designs={d: (x,)}, shared_designs=(x,)).apply(problem)


def test_archive_keeps_work_stops_separate_from_incompatible_cases(tmp_path: Path) -> None:
    """Skipping an unsupported formulation must never hide an attempted numerical stop."""
    x = mdo.Design("x", 1.0, bounds=(0, 3))
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("scale", lambda u: u * 2, (x,), (y,)),),
        (mdo.Term(lambda u: u**2, (y,)),),
    )
    with pytest.raises(ValueError, match="SAND"):
        mdo.compare(model, (mdo.MDF(), mdo.SAND()))
    live = mdo.compare(
        model,
        (mdo.Case("Capped", mdo.MDF()), mdo.SAND()),
        max_discipline_rows=0,
        skip_incompatible=True,
    )
    saved = mdo.read_study(live.write(tmp_path))
    assert saved.labels == ("Capped",)
    assert saved.cases == live.cases
    assert [case.label for case in saved.cases] == ["Capped", "SAND"]
    assert saved.runs[0].status == "max_discipline_rows"
    assert saved.skipped == live.skipped and saved.skipped[0][0] == "SAND"
    with plot_session(show=False) as record:
        checks = plot_study(saved, metric="feasibility")
        record("checks", checks)
        assert any(t.get_text() == "Unknown" for t in checks.figure.axes[0].texts)


def test_unverified_returned_design_survives_replay(tmp_path: Path) -> None:
    """A work stop before verification must preserve the solver's returned design."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    d = mdo.Discipline("double", lambda u: 2 * u, (x,), (y,))
    model = mdo.Problem((x,), (d,), (mdo.Term(lambda u: (u - 2) ** 2, (y,)),))
    live = mdo.compare(model, (mdo.MDF(),), max_discipline_rows=4)
    saved = mdo.read_study(live.write(tmp_path))
    assert saved.runs[0].final is None
    with plot_session(show=False) as record:
        view = plot_study(saved, metric="solution", design=0)
        record("design", view)
        assert any(t.get_text() == "1" for t in view.figure.axes[0].texts)
