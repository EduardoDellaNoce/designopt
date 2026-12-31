# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check architecture selection before any discipline or cost evaluation."""

import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.compatibility import check_compatibility
from designoptpy.mdo.decomposition import Decomposition


def _unexpected(_: FloatArray) -> FloatArray:
    """Reject evaluations while planning a study."""
    pytest.fail("The structural check evaluated a model.")


def test_architecture_can_require_an_equation_without_running_the_model() -> None:
    """Coupled analysis accepts a black box, but full-state optimization needs equations."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y", bounds=(2.0, 4.0))
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("loop", _unexpected, (x, y), (y,)),),
        objectives=(mdo.Term(_unexpected, (y,)),),
    )
    assert check_compatibility(model, mdo.MDF()).compatible
    assert check_compatibility(model, mdo.IDF()).compatible
    analytical = mdo.AnalysisOptions(method="newton", differentiation="analytical")
    assert not check_compatibility(model, mdo.MDF(analytical)).compatible
    report = check_compatibility(model, mdo.AAO())
    assert not report.compatible and "loop" in report.summary and "algebraic" in report.summary


def test_ownership_changes_which_methods_apply_to_the_same_functions() -> None:
    """Changing the local owners must not change later checks on the physical problem."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    branch = mdo.Discipline("branch", _unexpected, (x,), (y,))
    cost = mdo.Term(_unexpected, (y,))
    model = mdo.Problem((x,), (branch,), objectives=(cost,))
    local = Decomposition(local_designs={branch: (x,)}, local_objectives={branch: (cost,)})
    assert check_compatibility(model, mdo.MDOIS(), decomposition=local).compatible
    assert not check_compatibility(model, mdo.CO1(), decomposition=local).compatible
    assert check_compatibility(model, mdo.CO1()).compatible
    report = check_compatibility(model, mdo.MDOIS())
    assert not report.compatible and "shared" in report.issues[0]


def test_reject_incomplete_hierarchy_and_wrong_budget_count() -> None:
    """A missing leaf or extra budget must be detected before a nested solve."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("branch", _unexpected, (x,), (y,)),),
        objectives=(mdo.Term(_unexpected, (y,), owner="branch"),),
    )
    assert check_compatibility(model, mdo.ATC()).compatible
    assert not check_compatibility(model, mdo.ATC(parents={"other": "system"})).compatible
    assert check_compatibility(model, mdo.QSD()).compatible
    report = check_compatibility(model, mdo.QSD(initial_budgets=(1.0, 1.0)))
    assert not report.compatible and "initial_budgets" in report.summary


def test_target_without_local_control_is_a_risk_not_a_rejection() -> None:
    """A fixed producer can still meet the target at some system trials."""
    x = mdo.Design("x", 1.0, bounds=(1, 1), owner="supply")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("supply", _unexpected, (x,), (a,)),
            mdo.Discipline("demand", _unexpected, (a,), (b,)),
        ),
        objectives=(mdo.Term(_unexpected, (a,), owner="supply"),),
    )
    report = check_compatibility(model, mdo.QSD())
    assert report.compatible and "supply" in report.warnings[0]
    assert len(report.warnings) == 1 and report.warnings[0] in report.summary
