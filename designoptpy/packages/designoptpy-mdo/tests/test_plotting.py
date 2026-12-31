# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check replay of saved multidisciplinary design optimization histories."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.mdo.plotting import (
    plot_connections,
    plot_coordination_progress,
    plot_coupling_progress,
    plot_equation_progress,
    plot_session,
)
from designoptpy.point.plotting import AnimationController


def test_replay_preserves_sweep_numbers_in_a_saved_evaluation(tmp_path: Path) -> None:
    """Selecting a trial after thinning must replay its original sweep numbers."""
    x = mdo.Design("x", 1.0, bounds=(0.0, 3.0))
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("average", lambda u: u.mean(axis=1), (x, y), (y,)),),
        objectives=(mdo.Term(lambda u: (u[:, 0] - 2) ** 2, (y,)),),
    )
    result = mdo.solve(
        model,
        mdo.MDF(),
        initial_couplings={y: 0.0},
        history_options=mdo.HistoryOptions(history_stride=4),
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, result))
    assert isinstance(saved, mdo.RunRecord)
    with pytest.raises(ValueError, match="batch"):
        plot_coupling_progress(saved, evaluation=2)
    trial = saved.history[0]
    with plot_session(show=False) as record:
        replay = plot_coupling_progress(saved, evaluation=trial.number, animate=True)
        record("coupling", replay)
        assert isinstance(replay, AnimationController)
        assert replay.frame_count == len(trial.sweeps)
        replay.set_frame(1)
        np.testing.assert_array_equal(replay.figure.axes[0].lines[0].get_xdata(), [1, 4])
        replay.set_frame(replay.frame_count - 1)
        np.testing.assert_array_equal(
            replay.figure.axes[0].lines[0].get_ydata(),
            [sweep.incoming[0, 0] for sweep in trial.sweeps],
        )


def test_replay_failed_analysis_without_completed_trials(tmp_path: Path) -> None:
    """The first failed analysis must remain inspectable after saving the interrupted solve."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("shift", lambda u: u + 1, (y,), (y,)),),
        objectives=(mdo.Term(lambda u: u, (x,)),),
    )
    run = mdo.solve(model, mdo.MDF(mdo.AnalysisOptions(max_sweeps=2)), initial_couplings={y: 0.0})
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.RunRecord)
    assert not saved.history and not saved.success
    with plot_session(show=False) as record:
        replay = plot_coupling_progress(saved, evaluation=1, animate=True)
        record("failure", replay)
        assert isinstance(replay, AnimationController) and replay.frame_count == 2


def test_replay_separates_governing_equations_and_targets(tmp_path: Path) -> None:
    """A saved all-at-once replay must retain both error families without future probes."""
    x, y = mdo.Design("x", 1.0, bounds=(0, 3)), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("average", lambda u: u.mean(axis=1), (x, y), (y,), algebraic=True),),
        objectives=(mdo.Term(lambda u: u**2, (x,)),),
    )
    run = mdo.solve(model, mdo.AAO(), initial_couplings={y: 2.0})
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.RunRecord)
    with plot_session(show=False) as record:
        replay = plot_equation_progress(saved, animate=True)
        record("equations", replay)
        assert isinstance(replay, AnimationController) and replay.frame_count > 1
        replay.set_frame(0)
        equations, targets = replay.figure.axes[1].lines[:2]
        np.testing.assert_array_equal(equations.get_ydata(), [0.5])
        np.testing.assert_array_equal(targets.get_ydata(), [0.0])


@pytest.mark.parametrize("tight_budget", [True, False])
def test_replay_selects_a_saved_local_metric(tmp_path: Path, tight_budget: bool) -> None:
    """A negative margin can come from either a proposed budget or a local inequality."""
    x, y = mdo.Design("x", 1.0, bounds=(0, 1), owner="local"), mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("local", lambda u: u, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: u**2, (y,), owner="local"),),
        inequalities=() if tight_budget else (mdo.Term(lambda u: 2 - u, (x,), owner="local"),),
    )
    run = mdo.solve(
        model,
        mdo.QSD(initial_budgets=(-1.0 if tight_budget else 100.0,)),
        coordination_options=mdo.CoordinationOptions(max_system_evaluations=2),
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.CoordinationRecord)
    assert saved == mdo.record_run(run)
    with plot_session(tmp_path, show=False, save_gifs=False) as record:
        record("connections", plot_connections(saved))
        replay = plot_coordination_progress(saved, metric="minimum_margin", animate=True)
        record("margins", replay)
        assert (tmp_path / "margins.pickle.gz").is_file()
        assert isinstance(replay, AnimationController) and replay.frame_count > 1
        replay.set_frame(0)
        top = replay.figure.axes[0]
        np.testing.assert_allclose(np.asarray(top.lines[0].get_ydata()), [-1.0])
        assert "inequality" in top.get_title(loc="left").lower()
        assert saved.history[0].feasible == tight_budget
