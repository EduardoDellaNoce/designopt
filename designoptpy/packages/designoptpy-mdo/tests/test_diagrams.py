# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check recorded dependencies, local target gaps and event chronology."""

from pathlib import Path

from designoptpy import mdo
from designoptpy.mdo.diagrams import plot_execution, plot_hierarchy, plot_xdsm
from designoptpy.point.plotting import AnimationController, plot_session


def test_replay_does_not_disclose_a_later_failure(tmp_path: Path) -> None:
    """A failed feedback analysis must reveal its stop only after the retained sweeps."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    model = mdo.Problem((x,), (mdo.Discipline("shift", lambda u: u + 1, (y,), (y,)),))
    result = mdo.analyze(
        model, [1.0], initial_couplings={y: 0}, options=mdo.AnalysisOptions(max_sweeps=2)
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, result))
    with plot_session(show=False) as record:
        replay = plot_execution(saved, animate=True)
        record("events", replay)
        assert isinstance(replay, AnimationController)
        replay.set_frame(0)
        axis = replay.figure.axes[0]
        assert not any("failed" in t.get_text().lower() for t in axis.texts)
        replay.set_frame(replay.frame_count - 1)
        assert any("failed" in t.get_text().lower() for t in axis.texts)


def test_archived_target_diagram_distinguishes_the_edges(tmp_path: Path) -> None:
    """A producer and consumer must show opposite gaps against the same updated target."""
    x = mdo.Design("x", 0.0, owner="producer")
    a, b = mdo.Output("signal"), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("producer", lambda u: u, (x,), (a,)),
            mdo.Discipline("consumer", lambda u: u, (a,), (b,)),
        ),
        (
            mdo.Term(lambda u: (u - 1) ** 2 / 2, (a,), owner="producer"),
            mdo.Term(lambda u: (u - 3) ** 2 / 2, (b,), owner="consumer"),
        ),
    )
    result = mdo.solve(
        model,
        mdo.ATC(),
        initial_couplings={a: 0.0},
        coordination_options=mdo.CoordinationOptions(max_iterations=2),
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, result))
    assert isinstance(saved, mdo.CoordinationRecord)
    with plot_session(show=False) as record:
        matrix = plot_xdsm(saved)
        record("matrix", matrix)
        assert any("signal" in t.get_text() for t in matrix.figure.axes[0].texts)
        replay = plot_hierarchy(saved, animate=True)
        record("tree", replay)
        assert isinstance(replay, AnimationController) and replay.frame_count == 2
        replay.set_frame(0)
        labels = [t.get_text() for t in replay.figure.axes[0].texts if "signal" in t.get_text()]
        assert len(labels) == 2 and any("-0.5" in t for t in labels)
        assert any("1.5" in t for t in labels)


def test_failed_local_equation_identifies_the_discipline(tmp_path: Path) -> None:
    """A local solve failure must retain the discipline name in the event view."""
    x, y = mdo.Design("x", 0), mdo.Output("y")
    d = mdo.Discipline(
        "impossible",
        None,
        (x,),
        (y,),
        residual=lambda u: u[:, 1] ** 2 + 1,
        local_solve=mdo.LocalSolveOptions(initial_outputs=0.0),
    )
    model = mdo.Problem((x,), (d,), (mdo.Term(lambda u: u**2, (x,)),))
    run = mdo.solve(model, mdo.MDF())
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    with plot_session(show=False) as record:
        view = plot_execution(saved)
        record("failure", view)
        assert any(t.get_text() == d.name for t in view.figure.axes[0].texts)
