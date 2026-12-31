# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test signed margins in quasiseparable decomposition (QSD)."""

import numpy as np
import pytest

from designoptpy import mdo


def test_optimized_margin_uses_both_reference_scales() -> None:
    """A budget of 6 gives equal slacks (6-x)/2 and (x-1)/3 at x = 4."""
    x, y = mdo.Design("x", 2.0, bounds=(0.0, 8.0), owner="local"), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u, (y,), owner="local"),),
        inequalities=(mdo.Term(lambda u: 1 - u, (x,), owner="local"),),
    )
    method = mdo.QSD(initial_budgets=(6.0,), objective_scales=(2.0,), inequality_scales=(3.0,))
    result = mdo.solve(model, method)
    first = result.history[0]
    assert first.metrics["minimum_margin"] == pytest.approx(1.0)
    np.testing.assert_allclose(first.design, [4.0])
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design, [1.0], atol=1e-6)


def test_tight_budget_does_not_relax_a_target_equality() -> None:
    """The producer must deliver the target even when its budget cannot cover the cost."""
    x = mdo.Design("x", 1.0, bounds=(0, 2), owner="supply")
    a, b = mdo.Output("a", bounds=(0, 2)), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("supply", lambda u: u, (x,), (a,)),
            mdo.Discipline("demand", lambda u: 2 - u, (a,), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: u**2, (x,), owner="supply"),
            mdo.Term(lambda u: u**2, (b,), owner="demand"),
        ),
    )
    result = mdo.solve(
        model,
        mdo.QSD(initial_budgets=(1.0, 1.0)),
        initial_couplings={a: 1.5},
        coordination_options=mdo.CoordinationOptions(max_iterations=1, max_system_evaluations=100),
    )
    first = result.history[0]
    assert first.metrics["minimum_margin"] == pytest.approx(-1.25)
    np.testing.assert_allclose(first.design, [1.5])
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design, [1.0], atol=1e-5)


def test_system_limit_stops_before_another_margin_solve() -> None:
    """The first probe must respect the limit even when the initial budget is feasible."""
    x, y = mdo.Design("x", 1.0, bounds=(0, 2), owner="local"), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u**2, (y,), owner="local"),),
    )
    result = mdo.solve(
        model,
        mdo.QSD(initial_budgets=(1.0,)),
        coordination_options=mdo.CoordinationOptions(max_system_evaluations=1),
    )
    assert result.status == "max_system_evaluations" and not result.success
    assert len(result.history) == 1


def test_system_enforces_equations_with_no_free_local_design() -> None:
    """A fixed producer cannot repair a mismatched system target by changing its margin."""
    x = mdo.Design("x", 1.0, bounds=(0, 4))
    a, b = mdo.Output("a", scale=2.0), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("supply", lambda u: 2 * u, (x,), (a,)),
            mdo.Discipline("demand", lambda u: u, (a,), (b,)),
        ),
        objectives=(mdo.Term(lambda u: u**2, (b,), owner="demand"),),
        equalities=(mdo.Term(lambda u: u - 4, (a,), owner="supply"),),
    )
    result = mdo.solve(
        model,
        mdo.QSD(initial_budgets=(0.0, 0.0), objective_scales=(1.0, 2.0)),
        initial_couplings={a: 1.0},
        coordination_options=mdo.CoordinationOptions(max_system_evaluations=200),
    )
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.history[0].metrics["margins"], [0.0, -0.5])
    np.testing.assert_allclose(result.final.design, [2.0])
    np.testing.assert_allclose(result.final.outputs, [4.0, 4.0])


def test_system_term_cannot_read_local_design() -> None:
    """A system variable missing from the outer search must fail before optimization."""
    x, y = mdo.Design("x", 1.0, owner="local"), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u, (x,)),),
    )
    with pytest.raises(ValueError, match="owner"):
        mdo.solve(model, mdo.QSD())
