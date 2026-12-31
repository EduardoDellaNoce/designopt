# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check enhanced collaborative optimization (ECO) on a linear feasibility problem."""

import numpy as np
import pytest

from designoptpy import mdo


def _model() -> mdo.Problem:
    """The first discipline must satisfy 4 <= u <= x. The second sees its linear model."""
    x = mdo.Design("x", 1.0, bounds=(0, 6))
    u = mdo.Design("u", 1.0, bounds=(0, 6), owner="first")
    a, b = mdo.Output("a"), mdo.Output("b")
    return mdo.Problem(
        (x, u),
        (
            mdo.Discipline("first", lambda z: z, (u,), (a,)),
            mdo.Discipline("second", lambda z: z, (x,), (b,)),
        ),
        objectives=(mdo.Term(lambda z: (z - 4) ** 2, (x,)),),
        inequalities=(
            mdo.Term(
                lambda z: np.column_stack((z[:, 1] - z[:, 0], 2 - 0.5 * z[:, 1])),
                (x, a),
                owner="first",
                width=2,
            ),
        ),
    )


@pytest.mark.parametrize("method", [mdo.ECO(), mdo.ECO(sensitivity="kkt")])
def test_peer_slope_includes_the_optimized_local_adjustment(method: mdo.ECO) -> None:
    """Near x = 1 the optimal u equals x. Holding u fixed would give the wrong slopes."""
    result = mdo.solve(_model(), method)
    first = result.history[0]
    linear = next(d.metrics for d in first.decisions if d.label == "linear:first")
    np.testing.assert_allclose(linear["elastic"], [0.0, 1.5], atol=1e-6)
    np.testing.assert_allclose(linear["local_slope"], [[1.0]], atol=1e-6)
    np.testing.assert_allclose(linear["slope"], [[0.0], [-0.5]], atol=1e-6)
    np.testing.assert_allclose(first.design, [4.0, 4.0], atol=1e-6)
    if method.sensitivity == "kkt":
        # At x = 4 both inequalities and both elastic bounds are active for three variables.
        assert result.status == "sensitivity_unavailable" and not result.success
    else:
        assert result.success and result.feasible
        assert result.objective_value == pytest.approx(0.0, abs=1e-8)


def test_disagreement_survives_reconciliation() -> None:
    """A low elastic penalty allows the second proposal below 4. Averaging cannot certify it."""
    result = mdo.solve(
        _model(),
        mdo.ECO(elastic_weight=0.1),
        coordination_options=mdo.CoordinationOptions(max_iterations=1),
    )
    assert result.final is not None
    assert not result.success and not result.feasible
    assert result.final.scaled_error > 0.1
    assert result.final.violation > 0.1


def test_downstream_limit_changes_the_upstream_design() -> None:
    """A fixed incoming response makes b >= 2 impossible at the initial a = 1."""
    x = mdo.Design("x", 1.0, bounds=(0, 4))
    a, b = mdo.Output("a"), mdo.Output("b")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", lambda z: z, (x,), (a,)),
            mdo.Discipline("second", lambda z: z, (a,), (b,)),
        ),
        objectives=(mdo.Term(lambda z: (z - 1) ** 2, (x,)),),
        inequalities=(mdo.Term(lambda z: 2 - z, (b,), owner="second"),),
    )
    result = mdo.solve(problem, mdo.ECO(model_couplings=True), initial_couplings={a: 1.0, b: 1.0})
    assert result.success and result.feasible and result.final is not None
    np.testing.assert_allclose(result.final.design, [2.0], atol=1e-6)
    np.testing.assert_allclose(result.final.outputs, [2.0, 2.0], atol=1e-6)


def test_zero_response_gap_keeps_the_local_sensitivity() -> None:
    """The exact local correction u = a - x has a regular optimum even at zero gap."""
    x = mdo.Design("x", 1.0, bounds=(0, 4))
    u = mdo.Design("u", 0.5, bounds=(0, 4), owner="first")
    a, b = mdo.Output("a"), mdo.Output("b")
    problem = mdo.Problem(
        (x, u),
        (
            mdo.Discipline("first", lambda z: z.sum(axis=1), (x, u), (a,)),
            mdo.Discipline("second", lambda z: z, (a,), (b,)),
        ),
        objectives=(mdo.Term(lambda z: (z[:, 0] - 1) ** 2 + (z[:, 1] - 2) ** 2, (x, a)),),
    )
    result = mdo.solve(
        problem,
        mdo.ECO(model_couplings=True, sensitivity="kkt"),
        initial_couplings={a: 2.0, b: 2.0},
    )
    assert result.success and result.feasible
    linear = next(d.metrics for d in result.history[0].decisions if d.label == "linear:first")
    np.testing.assert_allclose(linear["local_slope"], [[-1.0, 1.0, 0.0]], atol=1e-6)
