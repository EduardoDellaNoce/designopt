# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the compensation benchmark study and its live progress reports.

The compensation study counts feasible and infeasible compensations for two search policies.
Progress events arrive while work occurs, not after the study completes. The surrogate study
has its own tests in ``test_examples_surrogate_benchmark.py``.

Every study call passes ``results_folder=None``, so the tests write no file.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from designoptpy.point.benchmarks import BenchmarkDefinition
from examples.simple_examples import (
    benchmarking_solution_compensation_spaces as compensation_study,
)
from examples.simple_examples.benchmarking_solution_compensation_spaces import (
    CompensationBenchmarkResult,
    print_compensation_summary,
    run_compensation_sweep,
)


def test_compensation_sweep_returns_one_result_per_requested_benchmark() -> None:
    """Retain requested compensation benchmark order and result types.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each requested key owns a separate study result.

    Regression: compensation sweeps dropping or reordering requested benchmarks.
    """
    results = run_compensation_sweep(
        benchmark_keys=("Booth", "Branin"), n_points_per_run=5, n_runs=1, results_folder=None
    )
    assert all(isinstance(result, CompensationBenchmarkResult) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "Branin"]


def test_compensation_sweep_accounts_for_every_sample_in_each_mode() -> None:
    """Two runs of six A-space samples give twelve classified samples per mode.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Satisfying and returned-violating samples partition each mode's twelve evaluations.

    Regression: compensation studies losing or double-counting classified samples.
    """
    (result,) = run_compensation_sweep(
        benchmark_keys=("Booth",), n_points_per_run=6, n_runs=2, results_folder=None
    )
    assert {mode.mode_name for mode in result.mode_results} == {"ModeA", "ModeB"}
    for mode in result.mode_results:
        assert mode.n_samples == 12
        assert mode.satisfying_count + mode.returned_violating_count == mode.n_samples
        assert 0.0 <= mode.satisfying_fraction <= 1.0


def test_compensation_sweep_is_deterministic_given_the_same_seed() -> None:
    """Repeat compensation evidence for the same random seed.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Paired runs use identical benchmark requests and an explicit seed.

    Regression: compensation studies ignoring their seed or using ambient random state.
    """
    first = run_compensation_sweep(
        benchmark_keys=("Booth",), n_points_per_run=5, n_runs=1, seed=31, results_folder=None
    )
    second = run_compensation_sweep(
        benchmark_keys=("Booth",), n_points_per_run=5, n_runs=1, seed=31, results_folder=None
    )
    assert first == second


def test_benchmark_sweeps_do_not_depend_on_an_executor() -> None:
    """A process pool gives the results and the progress reports of the serial sweep.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each compensation repetition draws its sample from its own seed and builds new
    evaluators. Neither the process nor the order of the tasks can therefore change a
    result. With an executor, the progress callback runs in this process,
    in benchmark and repetition order, so it receives the serial sequence of reports.

    Regression: an executor that changes a count or an error rate, drops a task, or reports
    progress out of order.
    """
    compensation = {
        "benchmark_keys": ("Booth", "Branin"),
        "n_points_per_run": 4,
        "n_runs": 2,
        "results_folder": None,
    }
    serial_reports: list[tuple[str, str, int]] = []
    pooled_reports: list[tuple[str, str, int]] = []
    serial = run_compensation_sweep(
        **compensation,  # type: ignore[arg-type]
        progress=lambda *report: serial_reports.append(report),
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        pooled = run_compensation_sweep(
            **compensation,  # type: ignore[arg-type]
            progress=lambda *report: pooled_reports.append(report),
            executor=pool,
        )
    assert pooled == serial
    assert pooled_reports == serial_reports


def test_compensation_sweep_rejects_an_unknown_benchmark_key() -> None:
    """Reject an unknown compensation benchmark key.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The registry lookup has no fallback for an unknown physical problem.

    Regression: misspelled benchmark keys silently selecting another study.
    """
    with pytest.raises(KeyError):
        run_compensation_sweep(benchmark_keys=("NotARealBenchmark",), results_folder=None)


def test_compensation_study_rejects_negative_repetitions() -> None:
    """Independent Monte Carlo runs must have a positive repetition count.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A repetition count specifies independent Monte Carlo runs. Negative counts cannot
    produce meaningful feasibility evidence.

    Regression: negative study repetition counts producing empty success evidence.
    """
    with pytest.raises(ValueError, match="n_runs"):
        run_compensation_sweep(n_runs=-1, results_folder=None)


def test_compensation_progress_precedes_physical_evaluation_and_prints_only_the_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live policy event identifies current work before the controlled mapping evaluates
    rows, and the study prints only its summary.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest patch fixture that restores each changed attribute or environment variable
        after the test.
    capsys : pytest.CaptureFixture[str]
        Pytest text-capture fixture used to inspect the command's standard output and error.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controlled affine response is always within its limits. Synchronous progress must
    identify each policy before that response runs. The progress callback prints nothing, so
    the output of each study call must be exactly its summary.

    Regression: late progress, changed compensation results, or output other than the summary.
    """
    current: tuple[str, str, int] | None = None
    observed_modes: set[str] = set()
    progress_required = True

    def response(designs: np.ndarray) -> np.ndarray:
        """Return a bounded affine response while observing the current public progress event.

        Parameters
        ----------
        designs : np.ndarray
            Finite two-coordinate rows from the controlled unit-box compensation domain.

        Returns
        -------
        np.ndarray
            A single response column copied by slicing from the bounded affine design rows.

        Notes
        -----
        Captured progress identifies the benchmark, policy, and repetition before physical
        evaluation begins.
        """
        if progress_required:
            assert current is not None
            assert current[0] == "ProgressFixture"
            assert current[2] in {1, 2}
            observed_modes.add(current[1])
        return designs[:, :1]

    entry = BenchmarkDefinition(
        "Affine fixture",
        response,
        np.zeros(2),
        np.ones(2),
        np.array([0.0]),
        np.array([1.0]),
        (True, False),
    )
    monkeypatch.setattr(compensation_study, "BENCHMARK_REGISTRY", {"ProgressFixture": entry})

    def report(key: str, mode: str, repetition: int) -> None:
        """Keep the currently announced policy and repetition available to the physical
        mapping.

        Parameters
        ----------
        key : str
            Current benchmark key announced by the study's progress callback.
        mode : str
            Current compensation policy name, ModeA or ModeB.
        repetition : int
            Current one-based independent repetition number.

        Returns
        -------
        None
            No value is returned. The captured current tuple is replaced.

        Notes
        -----
        Synchronous event delivery makes this state available to the next controlled
        physical evaluation.
        """
        nonlocal current
        current = (key, mode, repetition)

    live = run_compensation_sweep(
        benchmark_keys=("ProgressFixture",),
        n_points_per_run=2,
        n_runs=2,
        progress=report,
        results_folder=None,
    )
    assert observed_modes == {"ModeA", "ModeB"}
    assert all(mode.satisfying_count == mode.n_samples for mode in live[0].mode_results)
    progress_required = False
    quiet = run_compensation_sweep(
        benchmark_keys=("ProgressFixture",), n_points_per_run=2, n_runs=2, results_folder=None
    )
    assert live == quiet
    printed = capsys.readouterr().out
    print_compensation_summary(quiet)
    assert printed == 2 * capsys.readouterr().out


def test_progress_observer_failure_stops_the_study() -> None:
    """A synchronous caller failure propagates instead of silently continuing scientific work.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The observer runs synchronously in the study call. Its exception therefore cancels
    further work through normal exception propagation.

    Regression: observer exceptions being swallowed while expensive study work continues.
    """

    def fail(_key: str, _stage: str, _count: int) -> None:
        """Stop this controlled observation at the first live event.

        Parameters
        ----------
        _key : str
            Unused benchmark key from the progress callback.
        _stage : str
            Unused public progress stage name.
        _count : int
            Unused stage count from the progress callback.

        Returns
        -------
        None
            No value is returned; RuntimeError always stops the study.

        Notes
        -----
        The callback is synchronous, so its failure must reach the caller before further
        expensive work.
        """
        raise RuntimeError("controlled_progress_stop")

    with pytest.raises(RuntimeError, match="controlled_progress_stop"):
        run_compensation_sweep(
            benchmark_keys=("Booth",),
            n_points_per_run=2,
            n_runs=1,
            progress=fail,
            results_folder=None,
        )
