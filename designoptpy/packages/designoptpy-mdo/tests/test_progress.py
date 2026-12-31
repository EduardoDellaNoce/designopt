# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect work comparisons across retained batches, coordination checks and failures."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.mdo.progress import plot_study_progress
from designoptpy.point.plotting import AnimationController, plot_session


def _feedback(target: float) -> tuple[mdo.Problem, mdo.Output]:
    x = mdo.Design("x", 1.0, bounds=(1.0, 3.0))
    y = mdo.Output("y")
    discipline = mdo.Discipline("average", lambda u: u.mean(axis=1), (x, y), (y,))
    cost = mdo.Term(lambda u: (u - target) ** 2, (y,))
    return mdo.Problem((x,), (discipline,), (cost,)), y


def test_saved_replay_preserves_feasible_work_and_gaps_before_a_stop(tmp_path: Path) -> None:
    """A work stop must retain feasible evidence without joining discarded checks."""
    problem, output = _feedback(2.0)
    live = mdo.compare(
        problem,
        (mdo.MDF(),),
        initial_couplings={output: 0.0},
        history_options=mdo.HistoryOptions(retain_evaluations=False),
        max_discipline_rows=180,
    )
    saved = mdo.read_study(live.write(tmp_path))
    result = saved.runs[0]
    assert not result.history and result.status == "max_discipline_rows"
    first, best = result.first_feasible, result.best_feasible
    assert first is not None and best is not None and best.number > first.number + 1
    with plot_session(show=False) as record:
        replay = plot_study_progress(saved, animate=True)
        record("replay", replay)
        assert isinstance(replay, AnimationController)
        chart, table = replay.figure.axes[:2]
        replay.set_frame(0)
        np.testing.assert_array_equal(chart.lines[0].get_xdata(), [first.discipline_rows])
        assert all(t.get_text() != "Max discipline rows" for t in table.texts)
        replay.set_frame(replay.frame_count - 1)
        np.testing.assert_array_equal(
            chart.lines[0].get_ydata(), [first.objective_value, np.nan, best.objective_value]
        )
        assert any(t.get_text() == "Max discipline rows" for t in table.texts)


def test_inconsistent_low_cost_is_excluded_but_its_agreement_error_is_visible() -> None:
    """A cheap inconsistent probe must never lower the best verified cost."""
    problem, output = _feedback(0.0)
    study = mdo.compare(
        problem,
        (mdo.IDF(), mdo.ATC()),
        initial_couplings={output: 0.0},
        coordination_options=mdo.CoordinationOptions(max_iterations=2),
    )
    first, second = study.runs
    assert isinstance(first, mdo.MdoResult) and isinstance(second, mdo.CoordinationResult)
    assert first.history[0].objectives[0] < 0.5
    with plot_session(show=False) as record:
        costs = plot_study_progress(study)
        record("costs", costs)
        best = np.asarray(costs.figure.axes[0].lines[0].get_ydata())
        assert np.isnan(best[0]) and np.nanmin(best) > 0.99
        errors = plot_study_progress(study, metric="agreement")
        record("errors", errors)
        lines = errors.figure.axes[0].lines
        assert np.asarray(lines[0].get_ydata())[0] == 0.5
        np.testing.assert_array_equal(
            lines[1].get_xdata(), [s.discipline_rows for s in second.history]
        )
        np.testing.assert_array_equal(
            lines[1].get_ydata(), [s.scaled_error for s in second.history]
        )


def test_case_selection_preserves_the_full_study_key() -> None:
    """Selecting one case must keep its marker and color across metrics."""
    model, output = _feedback(0.0)
    study = mdo.compare(model, (mdo.MDF(), mdo.IDF()), initial_couplings={output: 0.0})
    for selection in ((), ("IDF", "IDF"), ("other",)):
        with pytest.raises(ValueError, match="labels"):
            plot_study_progress(study, labels=selection)
    with plot_session(show=False) as record:
        costs = plot_study_progress(study)
        record("cost", costs)
        errors = plot_study_progress(study, labels=("IDF",), metric="agreement")
        record("agreement", errors)
        full = costs.figure.axes[0].lines[1]
        selected = errors.figure.axes[0].lines[0]
        assert full.get_label() == selected.get_label() == "IDF"
        assert full.get_marker() == selected.get_marker()
        assert full.get_color() == selected.get_color()
