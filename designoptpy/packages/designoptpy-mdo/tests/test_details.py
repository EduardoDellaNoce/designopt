# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check architecture-specific replay of multidisciplinary design optimization decisions."""

from pathlib import Path

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.mdo.details import plot_method_details
from designoptpy.point.plotting import AnimationController, plot_session


def test_nested_replay_changes_the_inner_sweeps_with_the_batch(tmp_path: Path) -> None:
    """The selected batch must replace earlier inner sweeps, including after history thinning."""
    x = mdo.Design("x", 1.0, bounds=(0, 3))
    y = mdo.Output("y")
    model = mdo.Problem(
        (x,),
        (mdo.Discipline("average", lambda u: u.mean(axis=1), (x, y), (y,)),),
        objectives=(mdo.Term(lambda u: (u - 2) ** 2, (y,)),),
    )
    run = mdo.solve(
        model,
        mdo.MDF(),
        initial_couplings={y: 0.0},
        history_options=mdo.HistoryOptions(history_stride=3),
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.RunRecord)
    with plot_session(show=False) as record:
        view = plot_method_details(saved, animate=True)
        record("nested", view)
        assert isinstance(view, AnimationController) and view.frame_count > 1
        for frame in (0, view.frame_count - 1):
            view.set_frame(frame)
            outer, inner = view.figure.axes[:2]
            np.testing.assert_array_equal(
                outer.lines[0].get_xdata(), [t.number for t in saved.history[: frame + 1]]
            )
            sweeps = saved.history[frame].sweeps
            np.testing.assert_array_equal(inner.lines[0].get_xdata(), [s.number for s in sweeps])
            np.testing.assert_array_equal(
                inner.lines[0].get_ydata(), [s.scaled_error[0] for s in sweeps]
            )


def test_projection_replay_uses_unscaled_output_copies(tmp_path: Path) -> None:
    """The physical output gap is twice the scaled copy discrepancy in this model."""
    x = mdo.Design("x", 2.0, owner="producer")
    a, b = mdo.Output("a", scale=2.0), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("producer", lambda u: 2 * u, (x,), (a,)),
            mdo.Discipline("receiver", lambda u: u + 1, (a,), (b,)),
        ),
        objectives=(mdo.Term(lambda u: u.sum(axis=1), (x, a)),),
    )
    run = mdo.solve(
        model,
        mdo.CO2(),
        initial_couplings={a: 0.0},
        coordination_options=mdo.CoordinationOptions(max_system_evaluations=1),
    )
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    with pytest.raises(ValueError, match="link"):
        plot_method_details(saved, component=2)
    with plot_session(tmp_path, show=False, save_gifs=False) as record:
        for i, result in enumerate((run, saved)):
            view = plot_method_details(result, component=1)
            record(f"projection{i}", view)
            top, bottom = view.figure.axes
            np.testing.assert_array_equal(top.lines[0].get_ydata(), [0])
            np.testing.assert_allclose(np.asarray(top.lines[1].get_ydata()), [2.0])
            np.testing.assert_allclose(np.asarray(bottom.lines[0].get_ydata()), [2.0])


def test_unavailable_error_has_no_tolerance_verdict(tmp_path: Path) -> None:
    """An overflowing discrepancy must be unavailable during replay."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    d = mdo.Discipline("negate", lambda u: -u, (y,), (y,))
    model = mdo.Problem((x,), (d,), (mdo.Term(lambda u: u**2, (x,)),))
    method = mdo.MDF(analysis=mdo.AnalysisOptions(max_sweeps=1))
    run = mdo.solve(model, method, initial_couplings={y: 1e308})
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    with plot_session(show=False) as record:
        view = plot_method_details(saved)
        record("error", view)
        assert "unavailable" in view.figure.axes[1].get_xlabel().lower()
