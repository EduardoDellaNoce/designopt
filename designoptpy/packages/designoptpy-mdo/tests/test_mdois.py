# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test multidisciplinary design optimization of independent subspaces (MDOIS)."""

import numpy as np
import pytest

from designoptpy import mdo


def test_local_updates_share_one_input_state_and_refresh_before_return() -> None:
    """A two-round stop must reveal requirements violated after the second analysis."""
    x = mdo.Design("x", 0.0, owner="first")
    z = mdo.Design("z", 0.0, owner="second")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x, z),
        (
            mdo.Discipline("first", lambda u: u[:, 0] + u[:, 1] / 4, (x, b), (a,)),
            mdo.Discipline("second", lambda u: u[:, 0] + u[:, 1] / 4, (z, a), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: u, (x,), owner="first"),
            mdo.Term(lambda u: u, (z,), owner="second"),
        ),
        inequalities=(
            mdo.Term(lambda u: 4 / 3 - u, (a,), owner="first"),
            mdo.Term(lambda u: 4 / 3 - u, (b,), owner="second"),
        ),
    )
    result = mdo.solve(
        model,
        mdo.MDOIS(),
        initial_couplings={a: 0.0, b: 0.0},
        coordination_options=mdo.CoordinationOptions(max_iterations=2, max_system_evaluations=1),
    )
    first, second = result.history
    np.testing.assert_allclose(first.design, [4 / 3, 4 / 3])
    np.testing.assert_allclose(second.design, [8 / 9, 8 / 9])
    np.testing.assert_allclose(second.outputs, [32 / 27, 32 / 27])
    assert second.violation == pytest.approx(4 / 27)
    assert result.status == "max_iterations" and not result.success and not result.feasible


def test_shared_design_is_rejected_before_analysis() -> None:
    """A shared design must not silently disappear from the local solves."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("model", lambda _: pytest.fail("unexpected analysis"), (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u, (y,), owner="model"),),
    )
    with pytest.raises(ValueError, match="shared"):
        mdo.solve(model, mdo.MDOIS())


def test_failed_local_problem_cannot_complete_a_sweep() -> None:
    """A requirement outside the local bounds must propagate a failed solve."""
    x, y = mdo.Design("x", 0.0, bounds=(0, 1), owner="model"), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("model", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u, (x,), owner="model"),),
        inequalities=(mdo.Term(lambda u: 2 - u, (y,), owner="model"),),
    )
    result = mdo.solve(model, mdo.MDOIS())
    assert result.status == "subproblem_failed" and not result.success
    assert result.final is None and result.pending[-1].label == "model"
