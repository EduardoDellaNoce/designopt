"""Check the compensation and surrogate benchmark studies and their live progress reports.

The compensation study counts feasible and infeasible compensations for two search policies.
The surrogate study compares random sampling with active learning at each training budget.
Requested and observed training counts stay distinct when an injected active learner stops
early. Progress events arrive while work occurs, not after the study completes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from designopt.point.benchmarks import BenchmarkDefinition
from designopt.surrogate import ActiveLearningResult, GaussianProcessSurrogate
from designopt.surrogate.active_learning import ActiveLearningIteration
from examples.simple_examples import (
    benchmarking_solution_compensation_spaces as compensation_study,
)
from examples.simple_examples.benchmarking_solution_compensation_spaces import (
    CompensationBenchmarkResult,
    run_compensation_sweep,
)
from examples.simple_examples.benchmarking_surrogate import (
    BenchmarkSurrogateResult,
    print_surrogate_summary,
    run_surrogate_sweep,
)


def test_compensation_sweep_returns_one_result_per_requested_benchmark() -> None:
    results = run_compensation_sweep(
        benchmark_keys=("Booth", "Branin"), n_points_per_run=5, n_runs=1
    )
    assert all(isinstance(result, CompensationBenchmarkResult) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "Branin"]


def test_compensation_sweep_accounts_for_every_sample_in_each_mode() -> None:
    """Two runs of six A-space samples give twelve classified samples per mode."""
    (result,) = run_compensation_sweep(benchmark_keys=("Booth",), n_points_per_run=6, n_runs=2)
    assert {mode.mode_name for mode in result.mode_results} == {"ModeA", "ModeB"}
    for mode in result.mode_results:
        assert mode.n_samples == 12
        assert mode.satisfying_count + mode.returned_violating_count == mode.n_samples
        assert 0.0 <= mode.satisfying_fraction <= 1.0


def test_compensation_sweep_is_deterministic_given_the_same_seed() -> None:
    first = run_compensation_sweep(benchmark_keys=("Booth",), n_points_per_run=5, n_runs=1, seed=31)
    second = run_compensation_sweep(
        benchmark_keys=("Booth",), n_points_per_run=5, n_runs=1, seed=31
    )
    assert first == second


def test_compensation_sweep_rejects_an_unknown_benchmark_key() -> None:
    with pytest.raises(KeyError):
        run_compensation_sweep(benchmark_keys=("NotARealBenchmark",))


def test_compensation_study_rejects_negative_repetitions() -> None:
    """Independent Monte Carlo runs must have a positive repetition count."""
    with pytest.raises(ValueError, match="n_runs"):
        run_compensation_sweep(n_runs=-1)


def test_surrogate_sweep_returns_one_curve_point_per_budget_for_each_benchmark() -> None:
    results = run_surrogate_sweep(
        benchmark_keys=("Booth", "Branin"), budgets=(8, 10), n_test_samples=50
    )
    assert all(isinstance(result, BenchmarkSurrogateResult) for result in results)
    assert [result.benchmark_key for result in results] == ["Booth", "Branin"]
    for result in results:
        for curve in (result.random_gp, result.active_learning):
            assert [point.n_training_samples for point in curve] == [8, 10]
            assert all(0.0 <= point.error_rate <= 1.0 for point in curve)


def test_surrogate_sweep_rejects_a_benchmark_with_more_than_one_output_limit() -> None:
    with pytest.raises(ValueError):
        run_surrogate_sweep(benchmark_keys=("TridZakharov",), budgets=(8,), n_test_samples=20)


@pytest.mark.parametrize("budgets", [(), (0,), (8, 8), (1.5,)])
def test_surrogate_study_rejects_invalid_budgets(budgets: tuple[int | float, ...]) -> None:
    """Training budgets represent distinct nonzero integer sample counts."""
    with pytest.raises(ValueError, match="budgets"):
        run_surrogate_sweep(budgets=cast(tuple[int, ...], budgets))


def test_surrogate_study_rejects_an_empty_test_set() -> None:
    """Classification error requires at least one validation observation."""
    with pytest.raises(ValueError, match="n_test_samples"):
        run_surrogate_sweep(n_test_samples=0)


def _stopped_learner(
    _factory: Callable[..., object],
    function: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    **_options: object,
) -> ActiveLearningResult:
    """Return only the initial observations to represent a bounded early acquisition stop."""
    values = np.asarray(function(initial)).reshape(len(initial), -1)
    return ActiveLearningResult(
        model=GaussianProcessSurrogate().fit(initial, values),
        design_samples=initial,
        measures=values,
        iterations=(),
        stop_reason="no_novel_designs",
    )


def _unavailable_learner(
    _factory: Callable[..., object],
    _function: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    **_options: object,
) -> ActiveLearningResult:
    """Return no model or observations, as an injected learner without a fit can report."""
    return ActiveLearningResult(
        model=None,
        design_samples=np.empty((0, initial.shape[1])),
        measures=np.empty((0, 1)),
        iterations=(),
        stop_reason="no_novel_designs",
    )


def test_early_learning_stop_reports_actual_and_requested_training_counts() -> None:
    """An unavailable four-row checkpoint must remain a two-observation estimate."""
    results = run_surrogate_sweep(
        benchmark_keys=("Booth",),
        budgets=(2, 4),
        n_test_samples=8,
        active_learning_function=_stopped_learner,
    )
    points = results[0].active_learning
    assert [point.n_training_samples for point in points] == [2, 2]
    assert [point.requested_training_samples for point in points] == [2, 4]
    assert all(0 <= point.error_rate <= 1 for point in points)
    print_surrogate_summary(results)


def test_unavailable_learning_model_reports_reason_before_fitting_empty_data() -> None:
    """An exhausted initialization stops with its cause instead of an empty-data fitting error."""
    with pytest.raises(ValueError, match="no_novel_designs"):
        run_surrogate_sweep(
            benchmark_keys=("Booth",),
            budgets=(2,),
            n_test_samples=8,
            active_learning_function=_unavailable_learner,
        )


def test_compensation_progress_precedes_physical_evaluation_and_keeps_imported_calls_quiet(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live policy event identifies current work before the controlled mapping evaluates rows."""
    current: tuple[str, str, int] | None = None
    observed_modes: set[str] = set()
    progress_required = True

    def response(designs: np.ndarray) -> np.ndarray:
        """Return a bounded affine response while observing the current public progress event."""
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
        """Keep the currently announced policy and repetition available to the physical mapping."""
        nonlocal current
        current = (key, mode, repetition)

    live = run_compensation_sweep(
        benchmark_keys=("ProgressFixture",), n_points_per_run=2, n_runs=2, progress=report
    )
    assert observed_modes == {"ModeA", "ModeB"}
    assert all(mode.satisfying_count == mode.n_samples for mode in live[0].mode_results)
    progress_required = False
    quiet = run_compensation_sweep(
        benchmark_keys=("ProgressFixture",), n_points_per_run=2, n_runs=2
    )
    assert live == quiet
    assert not capsys.readouterr().out


def test_surrogate_progress_is_live_and_preserves_checkpoint_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Completed acquisition events reach the observer before the controlled learner returns."""
    events: list[tuple[str, str, int]] = []
    learner_running = False

    def report(key: str, stage: str, count: int) -> None:
        """Observe completed work immediately rather than after the learning result exists."""
        if stage == "active-round":
            assert learner_running
        events.append((key, stage, count))

    def learner(
        _factory: Callable[..., object],
        function: Callable[[np.ndarray], np.ndarray],
        initial: np.ndarray,
        **options: object,
    ) -> ActiveLearningResult:
        """Evaluate one chosen observation and emit the public completed-round record."""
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
            model, designs, measures, (), stop_reason="iterations_completed"
        )

    settings = dict(benchmark_keys=("Booth",), budgets=(2, 3), n_test_samples=8)
    quiet = run_surrogate_sweep(**settings, active_learning_function=learner)
    live = run_surrogate_sweep(**settings, active_learning_function=learner, progress=report)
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
    assert not capsys.readouterr().out


@pytest.mark.parametrize("study", [run_compensation_sweep, run_surrogate_sweep])
def test_progress_observer_failure_stops_the_study(study: Callable[..., object]) -> None:
    """A synchronous caller failure propagates instead of silently continuing scientific work."""

    def fail(_key: str, _stage: str, _count: int) -> None:
        """Stop this controlled observation at the first live event."""
        raise RuntimeError("controlled_progress_stop")

    with pytest.raises(RuntimeError, match="controlled_progress_stop"):
        if study is run_compensation_sweep:
            study(benchmark_keys=("Booth",), n_points_per_run=2, n_runs=1, progress=fail)
        else:
            study(benchmark_keys=("Booth",), budgets=(2,), n_test_samples=3, progress=fail)
