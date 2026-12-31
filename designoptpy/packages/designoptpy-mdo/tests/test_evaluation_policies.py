# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check optional feedback restarts and independent discipline execution."""

from pathlib import Path
from threading import get_ident

import numpy as np
import pytest

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray


def _loop() -> tuple[mdo.Problem, mdo.Output]:
    """The unique fixed point of the mean of x and y is y = x."""
    x, y = mdo.Design("x", 1.0), mdo.Output("y")
    discipline = mdo.Discipline("state", lambda u: u.mean(axis=1), (x, y), (y,))
    return mdo.Problem((x,), (discipline,), objectives=(mdo.Term(lambda u: u**2, (y,)),)), y


def test_warm_start_uses_only_the_previous_single_design() -> None:
    """The cache and multirow evaluations must preserve independent row semantics."""
    model, y = _loop()
    for warm in (False, True):
        form = mdo.formulate(model, mdo.MDF(warm_start=warm), initial_couplings={y: 0.0})
        first = form.evaluate([1.0])
        assert form.evaluate([1.0]) is first
        form.evaluate([1.1])
        form.evaluate([[1.2], [1.3]])
        form.evaluate([1.4])
        assert [a.stage for a in form.attempts] == [
            "cold",
            "warm" if warm else "cold",
            "cold",
            "cold",
        ]
        expected = first.outputs[y][0] if warm else [0.0]
        np.testing.assert_array_equal(form.attempts[1].initial_feedback, expected)


def test_failed_warm_start_retries_from_declared_values() -> None:
    """A retry must start cold and survive history thinning with its primary attempt."""
    model, y = _loop()
    method = mdo.MDF(
        mdo.AnalysisOptions(max_sweeps=1),
        warm_start=True,
        fallback=mdo.AnalysisOptions(method="newton"),
    )
    form = mdo.formulate(
        model,
        method,
        initial_couplings={y: 0.0},
        history_options=mdo.HistoryOptions(history_limit=1),
    )
    first = form.evaluate([1.0])
    second = form.evaluate([2.0])
    primary, retry = form.attempts
    assert primary.number == retry.number == second.number
    assert (primary.stage, primary.status) == ("warm", "analysis_failed")
    assert (retry.stage, retry.status) == ("fallback", "converged")
    np.testing.assert_array_equal(primary.initial_feedback, first.outputs[y][0])
    np.testing.assert_array_equal(retry.initial_feedback, [0.0])
    np.testing.assert_allclose(second.outputs[y], [[2.0]])
    assert (
        second.discipline_rows - first.discipline_rows
        == primary.rows["state"] + retry.rows["state"]
    )
    with pytest.raises(ValueError, match="tolerance"):
        mdo.MDF(mdo.AnalysisOptions(tolerance=1e-8), fallback=mdo.AnalysisOptions(tolerance=1e-5))


def test_interrupted_retry_preserves_work_and_replay(tmp_path: Path) -> None:
    """The row cap covers both attempts and stops the optimizer before an objective."""
    model, y = _loop()
    primary = mdo.AnalysisOptions(max_sweeps=1)
    first = mdo.analyze(model, [1.0], initial_couplings={y: 0.0}, options=primary)
    cap = first.rows["state"] + 1
    method = mdo.MDF(primary, fallback=mdo.AnalysisOptions())
    for retain in (True, False):
        run = mdo.solve(
            model,
            method,
            initial_couplings={y: 0.0},
            history_options=mdo.HistoryOptions(retain_evaluations=retain),
            max_discipline_rows=cap,
        )
        assert run.status == "max_discipline_rows" and not run.success
        assert run.rows == run.calls == {"state": cap} and run.n_evaluations == 0
        if retain:
            original, retry = run.attempts
            assert original.rows == first.rows and original.status == "analysis_failed"
            assert retry.rows == {"state": 1} and retry.status == run.status
            assert not retry.converged.size
            saved = mdo.read_results(mdo.write_results(tmp_path, run))
            assert isinstance(saved, mdo.RunRecord)
            assert saved.attempts == run.attempts
        else:
            assert not run.attempts


def test_replay_checks_failed_retry_against_its_own_tolerance(tmp_path: Path) -> None:
    """A final error of 0.125 passes the primary tolerance but fails the retry."""
    model, y = _loop()
    run = mdo.solve(
        model,
        mdo.MDF(
            mdo.AnalysisOptions(max_sweeps=1, tolerance=0.2),
            fallback=mdo.AnalysisOptions(max_sweeps=2, tolerance=0.1),
        ),
        initial_couplings={y: 0.0},
        history_options=mdo.HistoryOptions(retain_evaluations=False),
    )
    assert run.status == "analysis_failed" and not run.attempts
    saved = mdo.read_results(mdo.write_results(tmp_path, run))
    assert isinstance(saved, mdo.RunRecord)
    assert saved.failed_analysis is not None and saved.failed_analysis.fallback
    np.testing.assert_array_equal(saved.failed_analysis.scaled_error, [0.125])
    assert not saved.failed_analysis.converged[0]


def test_parallel_idf_reads_only_targets_and_respects_the_cap() -> None:
    """Individual discipline feasible (IDF) workers must read a common snapshot."""
    x, a, b = mdo.Design("x", 1.0), mdo.Output("a"), mdo.Output("b")
    workers: list[int] = []

    def double(rows: FloatArray) -> FloatArray:
        workers.append(get_ident())
        return 2 * rows

    model = mdo.Problem(
        (x,),
        (mdo.Discipline("first", double, (b,), (a,)), mdo.Discipline("second", double, (a,), (b,))),
        objectives=(mdo.Term(lambda u: u, (a,)),),
    )
    method, seed = mdo.IDF(workers=2), {a: 3.0, b: 5.0}
    form = mdo.formulate(model, method, initial_couplings=seed)
    checked = form.evaluate([1.0, 3.0, 5.0])
    np.testing.assert_array_equal(checked.values, [[1.0, 10.0, 6.0]])
    limited = mdo.solve(model, method, initial_couplings=seed, max_discipline_rows=1)
    assert limited.status == "max_discipline_rows"
    assert limited.rows == {"first": 1, "second": 0}
    assert len(workers) == 3 and get_ident() not in workers
