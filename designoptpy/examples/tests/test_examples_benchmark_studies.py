# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the compensation and surrogate benchmark studies and their live progress reports.

The compensation study counts feasible and infeasible compensations for two search policies.
The surrogate study compares random sampling with active learning at each training budget.
Requested and observed training counts stay distinct when an injected active learner stops
early. Progress events arrive while work occurs, not after the study completes.

Every study call passes ``results_folder=None``, so the tests write no file.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import cast

import numpy as np
import pytest

from designoptpy.point.benchmarks import BenchmarkDefinition
from designoptpy.surrogate import ActiveLearningResult, GaussianProcessSurrogate
from designoptpy.surrogate.active_learning import ActiveLearningIteration, train_active
from examples.simple_examples import (
    benchmarking_solution_compensation_spaces as compensation_study,
)
from examples.simple_examples.benchmarking_solution_compensation_spaces import (
    CompensationBenchmarkResult,
    print_compensation_summary,
    run_compensation_sweep,
)
from examples.simple_examples.benchmarking_surrogate import (
    BenchmarkSurrogateResult,
    SurrogateSweepSettings,
    print_surrogate_summary,
    run_surrogate_sweep,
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
    """A process pool gives the results and the progress reports of the serial sweeps.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each compensation repetition draws its sample from its own seed and builds new
    evaluators, and each surrogate benchmark builds its own generators. The Gaussian process
    fit is deterministic for equal rows. Neither the process nor the order of the tasks can
    therefore change a result. With an executor, the progress callback runs in this process,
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
    surrogate = {
        "benchmark_keys": ("Booth", "Branin"),
        "budgets": (4, 6),
        "n_test_samples": 100,
        "fast_model_fitting": True,
        "results_folder": None,
    }
    serial_reports: list[tuple[str, str, int]] = []
    pooled_reports: list[tuple[str, str, int]] = []
    serial = (
        run_compensation_sweep(
            **compensation,  # type: ignore[arg-type]
            progress=lambda *report: serial_reports.append(report),
        ),
        run_surrogate_sweep(**surrogate),  # type: ignore[arg-type]
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        pooled = (
            run_compensation_sweep(
                **compensation,  # type: ignore[arg-type]
                progress=lambda *report: pooled_reports.append(report),
                executor=pool,
            ),
            run_surrogate_sweep(**surrogate, executor=pool),  # type: ignore[arg-type]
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


def test_surrogate_sweep_returns_one_curve_point_per_budget_for_each_benchmark() -> None:
    """Retain each benchmark and training checkpoint for both learning policies.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Misclassification error is a fraction in [0,1] on a nonempty common test set.

    Regression: surrogate sweeps losing checkpoints or reporting invalid error fractions.
    """
    results = run_surrogate_sweep(
        benchmark_keys=("Booth", "Branin"),
        budgets=(8, 10),
        n_test_samples=50,
        fast_model_fitting=True,
        results_folder=None,
    )
    assert all(isinstance(result, BenchmarkSurrogateResult) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "Branin"]
    for result in results:
        for curve in (result.random_gp, result.active_learning):
            assert [point.n_training_samples for point in curve] == [8, 10]
            assert all(0.0 <= point.error_rate <= 1.0 for point in curve)


def test_surrogate_sweep_rejects_a_benchmark_with_more_than_one_output_limit() -> None:
    """Reject benchmarks outside the study's single-limit contract.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    This comparison defines one acceptance boundary per benchmark.

    Regression: multi-output limits being silently reduced to one classification target.
    """
    with pytest.raises(ValueError):
        run_surrogate_sweep(
            benchmark_keys=("TridZakharov",), budgets=(8,), n_test_samples=20, results_folder=None
        )


@pytest.mark.parametrize("budgets", [(), (0,), (8, 8), (1.5,)])
def test_surrogate_study_rejects_invalid_budgets(budgets: tuple[int | float, ...]) -> None:
    """Training budgets represent distinct nonzero integer sample counts.

    Parameters
    ----------
    budgets : tuple[int | float, ...]
        Invalid training-budget tuple: empty, zero, repeated, or fractional in the selected
        case.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each budget identifies a distinct training checkpoint. Counts must be positive integers,
    and the checkpoint list cannot be empty.

    Regression: empty, zero, duplicate, or fractional training budgets entering surrogate studies.
    """
    with pytest.raises(ValueError, match="budgets"):
        run_surrogate_sweep(budgets=cast(tuple[int, ...], budgets), results_folder=None)


def test_surrogate_study_rejects_an_empty_test_set() -> None:
    """Classification error requires at least one validation observation.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Misclassification error divides incorrect labels by test-set size. An empty test set
    makes that fraction undefined.

    Regression: empty validation sets producing meaningless classification error estimates.
    """
    with pytest.raises(ValueError, match="n_test_samples"):
        run_surrogate_sweep(n_test_samples=0, results_folder=None)


def _stopped_learner(
    _factory: Callable[..., GaussianProcessSurrogate],
    function: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    **_options: np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None],
) -> ActiveLearningResult:
    """Return only the initial observations to represent a bounded early acquisition stop.

    Parameters
    ----------
    _factory : Callable[..., GaussianProcessSurrogate]
        Unused Gaussian-process model factory accepted by the public learner interface.
    function : Callable[[np.ndarray], np.ndarray]
        Benchmark response callback returning one output row per finite design row.
    initial : np.ndarray
        Finite initial design matrix with one sample per row and the benchmark's coordinate
        width.
    **_options : np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None]
        Ignored keyword options accepted to preserve the injected callback's public calling
        contract.

    Returns
    -------
    ActiveLearningResult
        An ActiveLearningResult retaining the initial rows, their responses, a fitted
        Gaussian process, and no iterations.

    Notes
    -----
    The no-novel-designs stop reason reports that no additional observation was acquired.
    """
    values = np.asarray(function(initial)).reshape(len(initial), -1)
    return ActiveLearningResult(
        model=GaussianProcessSurrogate().fit(initial, values),
        design_samples=initial,
        measures=values,
        iterations=(),
        stop_reason="no-novel-designs",
    )


def _unavailable_learner(
    _factory: Callable[..., GaussianProcessSurrogate],
    _function: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    **_options: np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None],
) -> ActiveLearningResult:
    """Return no model or observations, as an injected learner without a fit can report.

    Parameters
    ----------
    _factory : Callable[..., GaussianProcessSurrogate]
        Unused Gaussian-process model factory accepted by the public learner interface.
    _function : Callable[[np.ndarray], np.ndarray]
        Unused benchmark response callback; the unavailable-learner fixture never evaluates
        it.
    initial : np.ndarray
        Finite initial design matrix with one sample per row and the benchmark's coordinate
        width.
    **_options : np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None]
        Ignored keyword options accepted to preserve the injected callback's public calling
        contract.

    Returns
    -------
    ActiveLearningResult
        An ActiveLearningResult with no model, empty design and response arrays, and
        no-novel-designs as its reason.

    Notes
    -----
    The empty design matrix retains the initial coordinate dimension; no fitting is
    attempted.
    """
    return ActiveLearningResult(
        model=None,
        design_samples=np.empty((0, initial.shape[1])),
        measures=np.empty((0, 1)),
        iterations=(),
        stop_reason="no-novel-designs",
    )


def _learner_with_copied_models(
    factory: Callable[..., GaussianProcessSurrogate],
    *arguments: Callable[[np.ndarray], np.ndarray] | np.ndarray,
    **options: np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None],
) -> ActiveLearningResult:
    """Run ``train_active`` on copies of the study models, so the study keeps no fitted model.

    Parameters
    ----------
    factory : Callable[..., GaussianProcessSurrogate]
        Model factory of the study. Each model it returns is copied before the learner fits it.
    *arguments : Callable[[np.ndarray], np.ndarray] | np.ndarray
        Positional arguments of ``train_active`` after the factory: the benchmark callback and
        the initial design matrix.
    **options : np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None]
        Keyword arguments of ``train_active``.

    Returns
    -------
    ActiveLearningResult
        The result of ``train_active`` with the same model configuration as the study.

    Notes
    -----
    The study keeps the unfitted originals, which match no checkpoint, so every checkpoint
    fits a new model.
    """
    return train_active(lambda **_: copy.deepcopy(factory()), *arguments, **options)


def test_checkpoints_reuse_learner_models_without_changing_error_rates() -> None:
    """Checkpoint error rates agree with reused learner models and with new checkpoint fits.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The default learner fits each prefix with a model of the study factory, and each checkpoint
    reuses the model of its own rows. The injected learner fits copies, so each checkpoint fits
    a new model on the same rows. The fit is deterministic for equal rows, so both curves must
    agree exactly.

    Regression: a checkpoint reuse that selects a model of other rows or changes an error rate.
    """
    settings = {
        "benchmark_keys": ("Booth",),
        "budgets": (4, 6),
        "n_test_samples": 200,
        "fast_model_fitting": True,
        "results_folder": None,
    }
    reused = run_surrogate_sweep(**settings)  # type: ignore[arg-type]
    refitted = run_surrogate_sweep(  # type: ignore[arg-type]
        **settings, active_learning_function=_learner_with_copied_models
    )
    assert reused[0].active_learning == refitted[0].active_learning


def test_early_learning_stop_reports_actual_and_requested_training_counts() -> None:
    """An unavailable four-row checkpoint must remain a two-observation estimate.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A two-row initial model cannot provide a four-observation checkpoint without new
    acquisitions.

    Regression: unacquired training rows being reported as observed after early stopping.
    """
    results = run_surrogate_sweep(
        benchmark_keys=("Booth",),
        budgets=(2, 4),
        n_test_samples=8,
        fast_model_fitting=True,
        active_learning_function=_stopped_learner,
        results_folder=None,
    )
    points = results[0].active_learning
    assert [point.n_training_samples for point in points] == [2, 2]
    assert [point.requested_training_samples for point in points] == [2, 4]
    assert all(0 <= point.error_rate <= 1 for point in points)
    print_surrogate_summary(results)


def test_unavailable_learning_model_reports_reason_before_fitting_empty_data() -> None:
    """An exhausted initialization stops with its cause instead of an empty-data fitting error.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    An absent model cannot predict validation labels. Its acquisition stop reason explains
    the failure before any checkpoint refit.

    Regression: missing learner models being replaced by misleading empty-data fit errors.
    """
    with pytest.raises(ValueError, match="no-novel-designs"):
        run_surrogate_sweep(
            benchmark_keys=("Booth",),
            budgets=(2,),
            n_test_samples=8,
            active_learning_function=_unavailable_learner,
            results_folder=None,
        )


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


def test_surrogate_progress_is_live_and_preserves_checkpoint_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Completed acquisition events reach the observer before the controlled learner returns.

    The study prints only its summary table.

    Parameters
    ----------
    capsys : pytest.CaptureFixture[str]
        Pytest text-capture fixture used to inspect the command's standard output and error.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    One injected acquisition extends the initial two rows to three. The trace callback runs
    before the learner returns its model. The progress callback prints nothing, so the output
    of each study call must be exactly its summary table.

    Regression: learning progress being delayed until return, changing checkpoint results, or
    output other than the summary table.
    """
    events: list[tuple[str, str, int]] = []
    learner_running = False

    def report(key: str, stage: str, count: int) -> None:
        """Observe completed work immediately rather than after the learning result exists.

        Parameters
        ----------
        key : str
            Current benchmark key announced by the study's progress callback.
        stage : str
            Current public learning stage or completed-acquisition event name.
        count : int
            Requested checkpoint size or completed acquisition-round count for the announced
            stage.

        Returns
        -------
        None
            No value is returned. The captured event list receives one tuple per call.

        Notes
        -----
        The learner_running flag separates live event delivery from replay after completion.
        """
        if stage == "active-round":
            assert learner_running
        events.append((key, stage, count))

    def learner(
        _factory: Callable[..., GaussianProcessSurrogate],
        function: Callable[[np.ndarray], np.ndarray],
        initial: np.ndarray,
        **options: np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None],
    ) -> ActiveLearningResult:
        """Evaluate one chosen observation and emit the public completed-round record.

        Parameters
        ----------
        _factory : Callable[..., GaussianProcessSurrogate]
            Unused Gaussian-process model factory accepted by the public learner interface.
        function : Callable[[np.ndarray], np.ndarray]
            Benchmark response callback returning one output row per finite design row.
        initial : np.ndarray
            Finite initial design matrix with one sample per row and the benchmark's
            coordinate width.
        **options : np.ndarray | int | np.random.Generator | Callable[..., np.ndarray | None]
            Optional learner bounds, limits, iteration count, random generator, acquisition
            callback, or trace sink.

        Returns
        -------
        ActiveLearningResult
            An ActiveLearningResult with the initial rows plus [0.75,0.75], a fitted model,
            and completed-iteration status.

        Notes
        -----
        The optional trace sink receives one completed-round record before the
        learner_running flag is cleared.
        """
        nonlocal learner_running
        learner_running = True
        selected = np.array([[0.75, 0.75]])
        designs = np.vstack((initial, selected))
        measures = np.asarray(function(designs)).reshape(len(designs), -1)
        model = GaussianProcessSurrogate().fit(designs, measures)
        sink = options.get("trace_sink")
        if sink is not None:
            assert ("Booth", "active-learning", 3) in events
            cast(Callable[[ActiveLearningIteration], None], sink)(
                ActiveLearningIteration(1, selected[0], measures[-1], 0.0)
            )
        learner_running = False
        return ActiveLearningResult(
            model, designs, measures, (), stop_reason="iterations-completed"
        )

    settings = SurrogateSweepSettings(
        benchmark_keys=("Booth",), budgets=(2, 3), n_test_samples=8, fast_model_fitting=True
    )
    quiet = run_surrogate_sweep(**settings, active_learning_function=learner, results_folder=None)
    live = run_surrogate_sweep(
        **settings, active_learning_function=learner, progress=report, results_folder=None
    )
    assert ("Booth", "active-round", 1) in events
    for stage in ("random-fit", "active-fit"):
        assert {count for key, event, count in events if event == stage} == {2, 3}
    for quiet_curve, live_curve in (
        (quiet[0].random_gp, live[0].random_gp),
        (quiet[0].active_learning, live[0].active_learning),
    ):
        np.testing.assert_allclose(
            [point.error_rate for point in live_curve],
            [point.error_rate for point in quiet_curve],
            atol=1e-12,
        )
        assert [point.n_training_samples for point in live_curve] == [2, 3]
    printed = capsys.readouterr().out
    print_surrogate_summary(quiet)
    quiet_summary = capsys.readouterr().out
    print_surrogate_summary(live)
    assert printed == quiet_summary + capsys.readouterr().out


@pytest.mark.parametrize("study", [run_compensation_sweep, run_surrogate_sweep])
def test_progress_observer_failure_stops_the_study(
    study: Callable[
        ..., tuple[CompensationBenchmarkResult, ...] | tuple[BenchmarkSurrogateResult, ...]
    ],
) -> None:
    """A synchronous caller failure propagates instead of silently continuing scientific work.

    Parameters
    ----------
    study : callable
        Compensation or surrogate study callback invoked with its controlled small-workload
        options.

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
        if study is run_compensation_sweep:
            study(
                benchmark_keys=("Booth",),
                n_points_per_run=2,
                n_runs=1,
                progress=fail,
                results_folder=None,
            )
        else:
            study(
                benchmark_keys=("Booth",),
                budgets=(2,),
                n_test_samples=3,
                fast_model_fitting=True,
                progress=fail,
                results_folder=None,
            )
