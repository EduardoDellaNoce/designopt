# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check assignment of Point optimizers to system and discipline problems."""

from pathlib import Path

import pytest

from designoptpy import mdo
from designoptpy.point.methods.pattern_search import PatternSearchOptions


@pytest.mark.parametrize("level", ["state", "system"])
def test_iteration_limit_applies_only_to_selected_level(level: str, tmp_path: Path) -> None:
    """A stopped optimizer must identify its level, even for a reserved archive name."""
    x = mdo.Design("x", 0.0, bounds=(-4, 4), owner="state")
    a = mdo.Output("a", bounds=(-4, 4))
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("state", lambda u: u, (x,), (a,)),),
        objectives=(
            mdo.Term(lambda u: (u - 3) ** 2, (a,)),
            mdo.Term(lambda u: (u - 1) ** 2, (x,), owner="state"),
        ),
    )
    stopped = mdo.SubproblemSolver("pattern-search", PatternSearchOptions(max_iterations=0))
    controls = mdo.CoordinationOptions(
        system_solver=stopped if level == "system" else None,
        discipline_solvers={"state": stopped} if level == "state" else {},
    )
    run = mdo.solve(model, mdo.ATC(), initial_couplings={a: 0.0}, coordination_options=controls)
    assert not run.success and run.status == "subproblem_failed"
    assert run.pending[-1].label == level
    assert run.pending[-1].status == "max_iterations"
    assert mdo.read_results(mdo.write_results(tmp_path, run)) == mdo.record_run(run)


def test_specialized_updates_reject_an_unused_system_optimizer() -> None:
    """The independent subspace method has no system optimization step to replace."""
    x, y = mdo.Design("x", 1.0, owner="local"), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u**2, (y,), owner="local"),),
    )
    controls = mdo.CoordinationOptions(system_solver=mdo.SubproblemSolver("pattern-search"))
    with pytest.raises(ValueError, match="system solver"):
        mdo.solve(model, mdo.MDOIS(), coordination_options=controls)
