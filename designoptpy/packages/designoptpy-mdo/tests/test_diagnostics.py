# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check diagnostic records from retained coordination exchanges."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.mdo.diagnostics import (
    ATCDecision,
    QSDDecision,
    coordination_work,
    decision_at,
)


def test_decision_selection_uses_original_numbers_after_thinning(tmp_path: Path) -> None:
    """An omitted exchange must not select a different retained row by position."""
    x = mdo.Design("x", 0.0, bounds=(0, 3))
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("leaf", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: (u - 2) ** 2 / 2, (y,), owner="leaf"),),
    )
    run = mdo.solve(
        model,
        mdo.ATC(parents={"leaf": "group", "group": "system"}),
        history_options=mdo.HistoryOptions(history_stride=3),
        coordination_options=mdo.CoordinationOptions(max_iterations=4),
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.CoordinationRecord)
    with pytest.raises(ValueError, match="exchange"):
        decision_at(saved, 2)
    first = decision_at(saved, 1)
    assert isinstance(first, ATCDecision) and first == decision_at(run, 1)
    link = next(item for item in first.links if item.child == "leaf")
    edge = next(item for item in first.edges if item.child == "leaf")
    np.testing.assert_array_equal(link.columns, [0])
    np.testing.assert_allclose(link.copies, [1.0], atol=1e-6)
    np.testing.assert_allclose(edge.residuals, link.copies - edge.targets)
    assert not edge.residuals.flags.writeable
    last = decision_at(saved)
    assert last.number == coordination_work(saved).exchanges == 4


def test_last_check_survives_without_nested_history() -> None:
    """Missing solver entries cannot erase work counts or invent nested observations."""
    x = mdo.Design("x", 0.0, bounds=(0, 1), owner="local")
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u**2, (y,), owner="local"),),
    )
    options = mdo.CoordinationOptions(max_system_evaluations=1)
    method = mdo.QSD(initial_budgets=(-1.0,))
    full = mdo.solve(model, method, coordination_options=options)
    thin = mdo.solve(
        model,
        method,
        coordination_options=options,
        history_options=mdo.HistoryOptions(history_limit=0),
    )
    saved = mdo.record_run(thin)
    last = decision_at(saved)
    assert isinstance(last, QSDDecision) and last == decision_at(full)
    assert last.minimum_margin == pytest.approx(-1)
    all_work = coordination_work(full)
    retained = coordination_work(saved)
    assert retained.discipline_rows == all_work.discipline_rows == sum(full.rows.values())
    assert retained.retained_subproblems == 0 and all_work.retained_subproblems == 1
    assert retained.retained_evaluations == 0 < all_work.retained_evaluations
