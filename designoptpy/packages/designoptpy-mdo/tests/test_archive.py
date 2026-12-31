# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Verify callback-free replay of coupled analysis and optimization."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import write_run_results
from designoptpy.mdo.analysis import AnalysisOptions, HistoryOptions, analyze
from designoptpy.mdo.archive import (
    CoordinationRecord,
    RunRecord,
    read_results,
    record_run,
    write_results,
)
from designoptpy.mdo.coordination import CoordinationOptions, Session
from designoptpy.mdo.formulation import AAO, IDF, MDF, SAND, solve
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, State, Term


def test_replay_preserves_partial_convergence(tmp_path: Path) -> None:
    """A failed row must keep its own sweep evidence after recording."""
    x = Design("x", 1.0)
    y = Output("y", scale=2.0)
    problem = Problem((x,), (Discipline("state", lambda u: u.mean(axis=1), (x, y), (y,)),))
    result = analyze(
        problem,
        [[0.0], [1.0]],
        initial_couplings={y: 0.0},
        options=AnalysisOptions(max_sweeps=2),
    )
    path = write_results(tmp_path, result)
    saved = read_results(path)
    assert isinstance(saved, RunRecord)
    assert saved == record_run(result)
    assert saved.final is not None
    np.testing.assert_array_equal(saved.final.converged, [True, False])
    np.testing.assert_array_equal(saved.final.sweeps[-1].rows, [1])
    assert not saved.final.values.flags.writeable
    with pytest.raises(ValueError, match="success"):
        read_results(write_results(tmp_path, replace(saved, success=True)))


@pytest.mark.parametrize("architecture", [MDF(), IDF()])
def test_replay_uses_only_recorded_values(tmp_path: Path, architecture: MDF | IDF) -> None:
    """A saved final candidate must survive a discarded history without new model calls."""
    x = Design("x", 1.0, bounds=(0.0, 3.0))
    y = Output("y")
    running = True

    def feedback(u: FloatArray) -> FloatArray:
        """Return the input mean per row, but fail if replay calls the model."""
        assert running
        return (u[:, 0] + u[:, 1]) / 2

    problem = Problem(
        (x,),
        (Discipline("model", feedback, (x, y), (y,)),),
        objectives=(Term(lambda u: (u[:, 0] - 2) ** 2, (y,)),),
    )
    result = solve(
        problem,
        architecture,
        initial_couplings={y: 0.0},
        history_options=HistoryOptions(history_limit=0),
    )
    running = False
    saved = read_results(write_results(tmp_path, result))
    assert isinstance(saved, RunRecord)
    assert saved == record_run(result)
    assert saved.final is not None and not saved.history
    assert saved.n_evaluations > 0
    assert saved.point is not None and result.point_result is not None
    assert result.point_result.history
    assert saved.point["history"] == [
        {
            "iteration": step.iteration,
            "point": step.point.tolist(),
            "objective_value": step.objective_value,
        }
        for step in result.point_result.history
    ]
    np.testing.assert_array_equal(saved.final.values[0, 1:], result.outputs[y])


def test_reject_foreign_results(tmp_path: Path) -> None:
    """The Core envelope alone does not identify a replayable model."""
    path = write_run_results(tmp_path, run_name="other", elapsed_seconds=0, settings={}, results={})
    with pytest.raises(ValueError, match="MDO"):
        read_results(path)


@pytest.mark.parametrize("architecture", [SAND(), AAO()])
def test_full_state_replay_keeps_both_equation_groups(
    tmp_path: Path, architecture: SAND | AAO
) -> None:
    """Keep state equations independent of the target equalities during playback."""
    x, y = Design("x", 1.0), Output("y", scale=4.0)
    s = State("s", initial=2.0)

    def residual(u: FloatArray) -> FloatArray:
        """Return the residuals of the internal state and output equations."""
        x, target, state, output = u.T
        return np.column_stack((state - x - target / 2, output - state))

    problem = Problem(
        (x,),
        (
            Discipline(
                "loop",
                None,
                (x, y),
                (y,),
                states=(s,),
                residual=residual,
                residual_scale=[2.0, 3.0],
            ),
        ),
        objectives=(Term(lambda u: (u[:, 0] - 4.0) ** 2, (y,)),),
    )
    run = solve(problem, architecture, initial_couplings={y: 1.0})
    saved = read_results(write_results(tmp_path, run))
    assert isinstance(saved, RunRecord) and saved == record_run(run)
    first = saved.history[0]
    np.testing.assert_array_equal(first.governing, [[0.5, -1.0]])
    np.testing.assert_array_equal(first.scaled_governing, [[0.25, -1.0 / 3]])
    assert first.scaled_consistency.shape == (1, int(isinstance(architecture, AAO)))
    assert saved.state_names == ("s",)


def test_coordination_replay_keeps_pending_decisions_and_array_shapes(tmp_path: Path) -> None:
    """An interrupted coordination must retain earlier checks and newer decisions separately."""
    x, y = Design("x", 1.0), Output("y")
    problem = Problem(
        (x,),
        (Discipline("state", lambda u: u, (x,), (y,)),),
        objectives=(Term(lambda u: u, (y,)),),
    )
    session = Session(problem, initial_couplings={y: 1.0})
    session.note("local", state=np.empty((0, 2)))
    session.record(session.x, session.y, penalty=2.0)
    session.note("retry", inputs=np.eye(2))
    session.finish("max_iterations")
    result = session.result("atc", CoordinationOptions())
    saved = read_results(write_results(tmp_path, result))
    assert isinstance(saved, CoordinationRecord) and saved == record_run(result)
    assert saved.final is not None and saved.final.feasible and not saved.success
    np.testing.assert_array_equal(saved.pending[0].metrics["inputs"], np.eye(2))
    np.testing.assert_array_equal(saved.final.decisions[0].metrics["state"], np.empty((0, 2)))
