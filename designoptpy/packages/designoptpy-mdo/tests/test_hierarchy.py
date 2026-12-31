# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check target routing in hierarchical analytical target cascading (ATC)."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo


def test_only_crossing_targets_reach_the_parent(tmp_path: Path) -> None:
    """Separate subsystem solves must affect the first proposal and survive replay."""
    x = mdo.Design("x", 0.0, owner="source")
    a, b, c = mdo.Output("a"), mdo.Output("b"), mdo.Output("c")
    problem = mdo.Problem(
        (x,),
        (
            mdo.Discipline("source", lambda u: u, (x,), (a,)),
            mdo.Discipline("relay", lambda u: u, (a,), (b,)),
            mdo.Discipline("sink", lambda u: u, (b,), (c,)),
        ),
        (
            mdo.Term(lambda u: (u - 1) ** 2 / 2, (a,), owner="source"),
            mdo.Term(lambda u: (u - 2) ** 2 / 2, (b,), owner="relay"),
            mdo.Term(lambda u: (u - 3) ** 2 / 2, (c,), owner="sink"),
        ),
    )
    parents = {
        "source": "state",
        "relay": "state",
        "state": "unit",
        "unit": "system",
        "sink": "system",
    }
    result = mdo.solve(
        problem,
        mdo.ATC(parents=parents),
        initial_couplings={a: 0, b: 0},
        coordination_options=mdo.CoordinationOptions(max_iterations=80),
    )
    assert result.success and result.final is not None
    np.testing.assert_allclose(result.final.design, [2.0], atol=2e-6)
    saved = mdo.read_results(mdo.write_results(tmp_path, result))
    assert isinstance(saved, mdo.CoordinationRecord)
    assert saved == mdo.record_run(result)
    first = saved.history[0]
    edges = {d.label: d.metrics for d in first.decisions}
    # The source and relay agree on a within their common parent.
    np.testing.assert_array_equal(edges["edge:state"]["columns"], problem.columns(b))
    np.testing.assert_allclose(first.outputs[:2], [7 / 12, 5 / 6], atol=1e-7)
    # Each coordinator halves the relay's b proposal against its previous parent target.
    np.testing.assert_allclose(edges["edge:state"]["copies"], [1 / 3], atol=1e-7)
    np.testing.assert_allclose(edges["edge:unit"]["copies"], [1 / 6], atol=1e-7)
    np.testing.assert_allclose(edges["edge:unit"]["multipliers"], [-2 / 3], atol=1e-7)
    np.testing.assert_allclose(edges["edge:sink"]["multipliers"], [2 / 3], atol=1e-7)


@pytest.mark.parametrize(
    "parents",
    [
        {"leaf": "absent"},
        {"leaf": "sub", "sub": "sub"},
        {"leaf": "system", "extra": "system"},
        {"leaf": "system", "system": "leaf"},
    ],
)
def test_invalid_tree_fails_before_optimization(parents: dict[str, str]) -> None:
    """Every leaf must name a discipline and reach the system through declared parents."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("leaf", lambda u: u, (x,), (y,)),),
        (mdo.Term(lambda u: u**2, (y,), owner="leaf"),),
    )
    with pytest.raises(ValueError, match="ATC"):
        mdo.solve(model, mdo.ATC(parents=parents))
