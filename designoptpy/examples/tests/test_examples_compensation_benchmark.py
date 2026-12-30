# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the compensation benchmark study of the start-reuse policies Old, ModeA, and ModeB."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation, coerce_evaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import read_run_results
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition
from designoptpy.sso import (
    CompensationEvaluationMetadata,
    CompensationOptimizationStep,
    CompensationScoring,
    MappingEvaluator,
)
from examples.research_studies import (
    benchmarking_solution_compensation_spaces as compensation_study,
)
from examples.research_studies.benchmarking_solution_compensation_spaces import (
    POLICY_NAMES,
    CompensationBenchmarkResult,
    CompensationSweepSettings,
    LimitedSolve,
    LimitedSolveOutput,
    plot_policy_evaluations,
    print_compensation_summary,
    run_compensation_sweep,
    search_compensation_witnesses,
    summarize_policy_run,
)

# Designs that the scripted solvers request, in order.
_SCRIPTED_POINTS = (1.0, 0.75, 0.5, 0.125, 0.0625)
# Small settings of the studies on registry benchmarks.
_SMALL_STUDY: CompensationSweepSettings = {
    "n_runs": 2,
    "n_points_per_run": 4,
    "n_witness_samples": 500,
}


def _affine_fixture(
    monkeypatch: pytest.MonkeyPatch,
    response: Callable[[FloatArray], FloatArray] | None = None,
) -> None:
    """Replace the study registry with ``AffineFixture``, a two-variable benchmark of valid designs.

    Parameters
    ----------
    response : callable, optional
        Maps ``(n, 2)`` designs to ``(n, 1)`` outputs in ``[0, 1]``. ``None`` uses ``x[:, :1]``.
    """
    entry = BenchmarkDefinition(
        "Affine fixture",
        (lambda designs: designs[:, :1]) if response is None else response,
        np.zeros(2),
        np.ones(2),
        np.array([0.0]),
        np.array([1.0]),
        (True, False),
    )
    monkeypatch.setattr(compensation_study, "BENCHMARK_REGISTRY", {"AffineFixture": entry})


def _line_evaluator(*, physical: bool) -> Callable[[FloatArray], DesignEvaluation]:
    """Return an evaluator of ``[b]`` with the performance deficit ``b - 0.25``.

    Parameters
    ----------
    physical : bool
        Add the physical feasibility deficit ``0.25 - b``.
    """

    def evaluate(design: FloatArray) -> DesignEvaluation:
        """Evaluate one vector ``[b]``."""
        value = float(design[0])
        physical_deficit = np.array([[0.25 - value]]) if physical else np.empty((1, 0))
        return DesignEvaluation(np.array([[value - 0.25]]), physical_deficit)

    return evaluate


def _scripted_solver(
    evaluate: Callable[[FloatArray], DesignEvaluation],
    initial_design: FloatArray,
    lower_bound: FloatArray,
    upper_bound: FloatArray,
    /,
    *,
    scoring: CompensationScoring,
    noisy_repeats: bool,
    max_iterations: int,
    tolerance: float,
) -> CompensationOptimizationStep:
    """Evaluate ``_SCRIPTED_POINTS`` in order and return the last step."""
    del initial_design, lower_bound, upper_bound, noisy_repeats, max_iterations, tolerance
    steps = []
    for value in _SCRIPTED_POINTS:
        design = np.array([value])
        evaluation = evaluate(design)
        steps.append(CompensationOptimizationStep(design, evaluation, scoring.score(evaluation)))
    return steps[-1]


def _swallowing_solver(
    evaluate: Callable[[FloatArray], DesignEvaluation],
    initial_design: FloatArray,
    lower_bound: FloatArray,
    upper_bound: FloatArray,
    /,
    *,
    scoring: CompensationScoring,
    noisy_repeats: bool,
    max_iterations: int,
    tolerance: float,
) -> CompensationOptimizationStep:
    """Evaluate ``_SCRIPTED_POINTS``, swallow every exception, and return the last good step."""
    del initial_design, lower_bound, upper_bound, noisy_repeats, max_iterations, tolerance
    steps = []
    for value in _SCRIPTED_POINTS:
        design = np.array([value])
        try:
            evaluation = evaluate(design)
        except Exception:  # The swallowed stop is the behavior under test.
            continue
        steps.append(CompensationOptimizationStep(design, evaluation, scoring.score(evaluation)))
    return steps[-1]


def _is_valid_design(evaluator: MappingEvaluator, design: FloatArray) -> bool:
    """Return whether a new model evaluation of one full design is valid."""
    evaluation = coerce_evaluation(evaluator.evaluate(design[None, :]), 1)
    return bool(
        np.all(evaluation.performance_deficit <= 0)
        and np.all(evaluation.physical_feasibility_deficit <= 0)
    )


def _assert_same_benchmark_results(
    first: CompensationBenchmarkResult, second: CompensationBenchmarkResult
) -> None:
    """Assert equal random draws, prepared designs, witness flags, and policy totals."""
    assert first.benchmark_key == second.benchmark_key
    np.testing.assert_array_equal(first.preparation.starts, second.preparation.starts)
    np.testing.assert_array_equal(
        first.preparation.prepared_designs, second.preparation.prepared_designs
    )
    for first_run, second_run in zip(first.runs, second.runs, strict=True):
        np.testing.assert_array_equal(first_run.a_space_samples, second_run.a_space_samples)
        np.testing.assert_array_equal(
            first_run.witness_search.witness_found, second_run.witness_search.witness_found
        )
    for name in POLICY_NAMES:
        assert first.policy_totals(name) == second.policy_totals(name)


# Cases of the reference vector G229-limited-solve-stops.json; the score is b - 0.25.
# a: the fourth request stops, and the best of three designs returns. b: [0.125] is the first
# score below 0. d: reaching the cap exactly does not stop. e: every negative-score design is
# physically infeasible, so the objective limit never applies. f: the solver swallows the stop,
# and the guard still reports it.
@pytest.mark.parametrize(
    ("solver", "max_evaluations", "objective_limit", "physical", "reason", "count", "b", "score"),
    [
        pytest.param(
            _scripted_solver, 3, -math.inf, False, "evaluation-limit", 3, 0.5, 0.25, id="a"
        ),
        pytest.param(_scripted_solver, 10, 0.0, False, "objective-limit", 4, 0.125, -0.125, id="b"),
        pytest.param(_scripted_solver, 10, -math.inf, False, "solver", 5, 0.0625, -0.1875, id="c"),
        pytest.param(_scripted_solver, 5, -math.inf, False, "solver", 5, 0.0625, -0.1875, id="d"),
        pytest.param(_scripted_solver, 10, 0.0, True, "solver", 5, 0.0625, -0.1875, id="e"),
        pytest.param(
            _swallowing_solver, 3, -math.inf, False, "evaluation-limit", 3, 0.5, 0.25, id="f"
        ),
    ],
)
def test_limited_solve_stops_at_the_evaluation_and_objective_limits(
    solver: Callable[..., CompensationOptimizationStep],
    max_evaluations: int,
    objective_limit: float,
    physical: bool,
    reason: str,
    count: int,
    b: float,
    score: float,
) -> None:
    """A limited solve stops past its evaluation cap or at a feasible score below its limit."""
    limited = LimitedSolve(
        solver=solver, max_evaluations=max_evaluations, objective_limit=objective_limit
    )
    step = limited(
        _line_evaluator(physical=physical),
        np.array([1.0]),
        np.array([0.0]),
        np.array([1.0]),
        scoring=CompensationScoring(score_good="worst-case", score_bad="worst-case"),
        noisy_repeats=False,
    )
    output = step.optimizer_output
    assert isinstance(output, LimitedSolveOutput)
    assert (output.stop_reason, output.number_of_evaluations) == (reason, count)
    np.testing.assert_array_equal(step.design, [b])
    assert step.score == score


@pytest.mark.parametrize(
    ("n_preparation_starts", "n_prepared_designs", "n_solved"),
    [
        pytest.param(5, 2, 2, id="target-2"),
        pytest.param(5, "all", 5, id="all"),
        pytest.param(0, None, 0, id="no-start"),
    ],
)
def test_preparation_stops_at_the_requested_number_of_valid_designs(
    monkeypatch: pytest.MonkeyPatch,
    n_preparation_starts: int,
    n_prepared_designs: int | str | None,
    n_solved: int,
) -> None:
    """The preparation solves starts until it holds its target of valid designs."""
    # Every fixture design is valid, so each solve prepares one design and adds one recheck row.
    # Without a start, each policy still finds a valid design: the B-space center.
    _affine_fixture(monkeypatch)
    study = run_compensation_sweep(
        benchmark_keys=("AffineFixture",),
        n_runs=1,
        n_points_per_run=2,
        n_witness_samples=0,
        n_preparation_starts=n_preparation_starts,
        n_prepared_designs=n_prepared_designs,  # type: ignore[arg-type]
        results_folder=None,
        show_figures=False,
    )
    (benchmark,) = study.benchmarks
    preparation = benchmark.preparation
    assert preparation.starts.shape == (n_preparation_starts, 2)
    assert preparation.n_solved == n_solved
    assert preparation.prepared_designs.shape == (n_solved, 2)
    solved = preparation.solves[:n_solved]
    assert all(isinstance(solve, LimitedSolveOutput) for solve in solved)
    assert preparation.solves[n_solved:] == (None,) * (n_preparation_starts - n_solved)
    assert preparation.number_of_evaluations == (
        sum(solve.number_of_evaluations for solve in solved if solve is not None) + n_solved
    )
    assert [policy.valid_count for policy in benchmark.runs[0].policies] == [2, 2, 2]


def test_compensation_study_runs_three_policies_with_consistent_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each policy accounts for every A-space design, and the evidence is valid."""
    study = run_compensation_sweep(
        benchmark_keys=("Booth",),
        n_runs=2,
        n_points_per_run=6,
        n_witness_samples=2_000,
        results_folder=None,
        show_figures=False,
    )
    # Without a run folder and a callback, the call prints only the summary and the elapsed time.
    printed = capsys.readouterr().out
    (benchmark,) = study.benchmarks
    entry = BENCHMARK_REGISTRY["Booth"]
    model = MappingEvaluator(
        entry.function,
        performance_lower=entry.desired_output_lower_limit,
        performance_upper=entry.desired_output_upper_limit,
    )
    mask = benchmark.a_space_mask
    assert len(benchmark.runs) == 2
    for run in benchmark.runs:
        witness_found = run.witness_search.witness_found
        assert tuple(policy.policy for policy in run.policies) == POLICY_NAMES
        for policy in run.policies:
            assert policy.valid_count + policy.failed_search_count == 6
            assert (
                policy.valid_evaluations + policy.failed_search_evaluations
                == policy.number_of_evaluations.sum()
            )
            assert np.all(policy.performance_deficit[policy.valid] <= 0)
            assert np.all(policy.physical_feasibility_deficit[policy.valid] <= 0)
            np.testing.assert_array_equal(
                policy.false_negative_samples, np.flatnonzero(witness_found & ~policy.valid)
            )
        for row, witness in enumerate(run.witness_search.witnesses):
            assert (witness is not None) == witness_found[row]
            if witness is not None:
                np.testing.assert_array_equal(witness.design[mask], run.a_space_samples[row])
                assert _is_valid_design(model, witness.design)
    assert all(_is_valid_design(model, design) for design in benchmark.preparation.prepared_designs)
    print_compensation_summary(study.benchmarks)
    summary = capsys.readouterr().out
    assert printed.startswith(summary)
    assert re.fullmatch(r"Elapsed time: \d+\.\d s\.\n", printed[len(summary) :])


def test_compensation_study_results_do_not_depend_on_other_benchmarks() -> None:
    """The results of a benchmark depend only on its own stream identities."""
    # Each stream seed hashes the study seed, benchmark key, run, and purpose, so Booth draws
    # the same values alone and after Branin.
    alone = run_compensation_sweep(
        benchmark_keys=("Booth",), **_SMALL_STUDY, results_folder=None, show_figures=False
    )
    together = run_compensation_sweep(
        benchmark_keys=("Branin", "Booth"), **_SMALL_STUDY, results_folder=None, show_figures=False
    )
    other_seed = run_compensation_sweep(
        benchmark_keys=("Booth",),
        **_SMALL_STUDY,
        seed=14,
        results_folder=None,
        show_figures=False,
    )
    _assert_same_benchmark_results(alone.benchmarks[0], together.benchmarks[1])
    assert not np.array_equal(
        alone.benchmarks[0].runs[0].a_space_samples,
        other_seed.benchmarks[0].runs[0].a_space_samples,
    )


def test_compensation_study_does_not_depend_on_an_executor() -> None:
    """A process pool gives the results and the progress sequence of the serial study."""
    # Each task draws from its own streams, so workers and task order cannot change a result.
    # With an executor, the callback still runs in this process in the serial order.
    serial_reports: list[tuple[str, str, int]] = []
    pooled_reports: list[tuple[str, str, int]] = []
    serial = run_compensation_sweep(
        benchmark_keys=("Booth", "Branin"),
        **_SMALL_STUDY,
        progress=lambda *report: serial_reports.append(report),
        results_folder=None,
        show_figures=False,
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        pooled = run_compensation_sweep(
            benchmark_keys=("Booth", "Branin"),
            **_SMALL_STUDY,
            progress=lambda *report: pooled_reports.append(report),
            executor=pool,
            results_folder=None,
            show_figures=False,
        )
    for serial_result, pooled_result in zip(serial.benchmarks, pooled.benchmarks, strict=True):
        _assert_same_benchmark_results(serial_result, pooled_result)
    assert pooled_reports == serial_reports


def test_compensation_progress_reports_each_stage_before_its_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each progress event comes before the model rows of its stage, and a callback error stops."""
    events: list[tuple[str, str, int]] = []
    evaluated_during: list[tuple[str, str, int]] = []

    def response(designs: FloatArray) -> FloatArray:
        """Record the current progress event and return the affine response."""
        assert events, "the study evaluated a model row before its first progress event"
        evaluated_during.append(events[-1])
        return designs[:, :1]

    def report(key: str, stage: str, count: int) -> None:
        """Record one progress event."""
        events.append((key, stage, count))

    _affine_fixture(monkeypatch, response)
    # The preparation has 20 starts, 10 per design variable.
    expected = [("AffineFixture", "preparation", 20)] + [
        ("AffineFixture", stage, run)
        for run in (1, 2)
        for stage in ("witness-search", *POLICY_NAMES)
    ]
    run_compensation_sweep(
        benchmark_keys=("AffineFixture",),
        n_runs=2,
        n_points_per_run=2,
        n_witness_samples=10,
        progress=report,
        results_folder=None,
        show_figures=False,
    )
    assert events == expected
    # A late event would leave the rows of its stage under the event before it.
    assert set(evaluated_during) == set(expected)

    failing_event = ("AffineFixture", "Old", 2)

    def fail(key: str, stage: str, count: int) -> None:
        """Record one progress event and raise ``RuntimeError`` at ``failing_event``."""
        events.append((key, stage, count))
        if (key, stage, count) == failing_event:
            raise RuntimeError("controlled progress stop")

    events.clear()
    evaluated_during.clear()
    with pytest.raises(RuntimeError, match="controlled progress stop"):
        run_compensation_sweep(
            benchmark_keys=("AffineFixture",),
            n_runs=2,
            n_points_per_run=2,
            n_witness_samples=10,
            progress=fail,
            results_folder=None,
            show_figures=False,
        )
    assert events == expected[: expected.index(failing_event) + 1]
    assert failing_event not in evaluated_during


@pytest.mark.parametrize(
    ("keywords", "error"),
    [
        pytest.param({"seed": -1}, ValueError, id="negative-seed"),
        pytest.param({"seed": 2**32}, ValueError, id="seed-too-large"),
        pytest.param({"n_prepared_designs": 0}, ValueError, id="zero-prepared-designs"),
        pytest.param({"n_prepared_designs": "some"}, ValueError, id="other-text"),
        pytest.param({"max_evaluations": 0}, ValueError, id="zero-evaluation-limit"),
        pytest.param({"n_witness_samples": -1}, ValueError, id="negative-witness-budget"),
        pytest.param({"maximum_optimizations": -1}, ValueError, id="negative-cap"),
        pytest.param({"n_runs": True}, TypeError, id="boolean-runs"),
        pytest.param({"benchmark_keys": "Booth"}, TypeError, id="one-key"),
        pytest.param({"benchmark_keys": ()}, ValueError, id="no-key"),
        # A repeated key would overwrite the figure files of its first run.
        pytest.param({"benchmark_keys": ("Booth", "Booth")}, ValueError, id="repeated-key"),
        pytest.param({"benchmark_keys": ("NotARealBenchmark",)}, KeyError, id="unknown-key"),
    ],
)
def test_compensation_study_rejects_invalid_settings_before_the_run_folder(
    keywords: dict[str, object], error: type[Exception], tmp_path: Path
) -> None:
    """An invalid setting raises before the study creates its run folder."""
    with pytest.raises(error):
        run_compensation_sweep(
            **keywords,  # type: ignore[arg-type]
            results_folder=tmp_path,
            show_figures=False,
        )
    assert list(tmp_path.iterdir()) == []


class _CountingEvaluator:
    """Evaluate ``[a, b]`` designs with witnesses only for ``a < 0.5``, and count the calls."""

    def __init__(self) -> None:
        """Start with zero calls."""
        self.calls = 0

    def evaluate(self, designs: FloatArray, /) -> DesignEvaluation:
        """Return the performance deficit ``b - 2`` for ``a < 0.5`` and ``1`` otherwise."""
        self.calls += 1
        deficit = np.where(designs[:, 0] < 0.5, designs[:, 1] - 2.0, 1.0)
        return DesignEvaluation(deficit[:, None], np.empty((designs.shape[0], 0)))


@pytest.mark.parametrize(
    ("n_samples", "found", "evaluations", "calls"),
    [
        # a = 0 finds a witness in its first batch of 10; a = 1 draws 10, 10, and 5 rows: 4 calls.
        pytest.param(25, [True, False], [10, 25], 4, id="budget-25"),
        pytest.param(0, [False, False], [0, 0], 0, id="no-budget"),
    ],
)
def test_witness_search_finds_witnesses_and_counts_whole_batches(
    n_samples: int, found: list[bool], evaluations: list[int], calls: int
) -> None:
    """The witness search stops at the first valid batch and counts every evaluated row."""
    evaluator = _CountingEvaluator()
    result = search_compensation_witnesses(
        evaluator, [True, False], [0.0], [1.0], [[0.0], [1.0]], n_samples, rng=3, batch_size=10
    )
    np.testing.assert_array_equal(result.witness_found, found)
    np.testing.assert_array_equal(result.number_of_evaluations, evaluations)
    assert evaluator.calls == calls
    first, second = result.witnesses
    assert second is None
    if n_samples == 0:
        assert first is None
    else:
        assert first is not None
        assert first.design[0] == 0.0
        assert np.all(first.performance_deficit < 0)


def test_policy_run_summary_counts_witnessed_false_negatives() -> None:
    """The run summary labels valid designs and finds the witnessed false negatives."""
    # Inputs of the reference vector G230-policy-run-summary.json. Row 0 is valid, row 1 is bad,
    # row 2 is physically infeasible, row 3 is valid (-inf meets a limit), and +inf rejects row 4.
    performance = np.array([[-1.0], [2.0], [-0.5], [-np.inf], [np.inf]])
    physical = np.array([[0.0], [-1.0], [1.0], [-2.0], [0.0]])
    metadata = CompensationEvaluationMetadata(number_of_evaluations=np.array([3, 5, 7, 11, 13]))
    witness_found = np.array([False, True, True, True, False])
    result = summarize_policy_run(
        "ModeB", DesignEvaluation(performance, physical, metadata), witness_found
    )
    np.testing.assert_array_equal(result.valid, [True, False, False, True, False])
    assert (result.valid_count, result.valid_evaluations) == (2, 14)
    assert (result.failed_search_count, result.failed_search_evaluations) == (3, 25)
    np.testing.assert_array_equal(result.false_negative_samples, [1, 2])
    assert result.false_negative_count == 2
    with pytest.raises(TypeError, match="CompensationEvaluationMetadata"):
        summarize_policy_run(
            "ModeB", DesignEvaluation(performance, physical, {"rows": 5}), witness_found
        )
    with pytest.raises(ValueError, match="witness_found"):
        summarize_policy_run(
            "ModeB", DesignEvaluation(performance, physical, metadata), witness_found[:2]
        )


def test_compensation_figure_shows_each_policy_cost_per_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The figure plots the valid-search and failed-search costs of each policy per run."""
    import matplotlib.pyplot as plt

    _affine_fixture(monkeypatch)
    study = run_compensation_sweep(
        benchmark_keys=("AffineFixture",),
        n_runs=2,
        n_points_per_run=2,
        n_witness_samples=0,
        results_folder=None,
        show_figures=False,
    )
    (benchmark,) = study.benchmarks
    figure = plot_policy_evaluations(benchmark)
    try:
        assert figure.get_suptitle() == "Affine fixture"
        panels = (
            ("valid", "Searches that found a valid design", "valid_evaluations"),
            ("failed", "Failed searches", "failed_search_evaluations"),
        )
        assert len(figure.axes) == 2
        for axes, (gid, title, field_name) in zip(figure.axes, panels, strict=True):
            assert axes.get_gid() == gid
            assert axes.get_title() == title
            np.testing.assert_array_equal(axes.get_xticks(), [1, 2])
            lines = axes.get_lines()
            assert [line.get_gid() for line in lines] == [f"{gid}-{name}" for name in POLICY_NAMES]
            for line, name in zip(lines, POLICY_NAMES, strict=True):
                np.testing.assert_array_equal(line.get_xdata(), [1, 2])
                np.testing.assert_array_equal(
                    line.get_ydata(), getattr(benchmark.policy_totals(name), field_name)
                )
    finally:
        plt.close(figure)


def test_compensation_run_folder_holds_figures_and_a_complete_results_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A recorded study saves its figures, its console log, and a complete ``Results.json``."""
    _affine_fixture(monkeypatch)
    study = run_compensation_sweep(
        benchmark_keys=("AffineFixture",),
        n_runs=2,
        n_points_per_run=2,
        n_witness_samples=0,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert study.run_folder is not None
    names = {path.name for path in study.run_folder.iterdir()}
    assert {
        "AffineFixture-ModelEvaluations.png",
        "AffineFixture-ModelEvaluations.pdf",
        "Console Output.txt",
        "Results.json",
    } <= names
    console = (study.run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Affine fixture (AffineFixture)" in console
    assert re.search(r"Elapsed time: \d+\.\d s\.\s*$", console)
    assert study.figures == ()
    results = read_run_results(study.run_folder / "Results.json")["results"]
    assert isinstance(results, dict)
    assert results["complete"] is True
    benchmarks = results["benchmarks"]
    assert isinstance(benchmarks, list) and len(benchmarks) == 1
    benchmark = benchmarks[0]
    assert isinstance(benchmark, dict)
    assert benchmark["completed_runs"] == 2
    runs = benchmark["runs"]
    assert isinstance(runs, list) and len(runs) == 2
    totals = benchmark["policy_totals"]
    assert isinstance(totals, dict)
    old_totals = totals["Old"]
    assert isinstance(old_totals, dict)
    # Every fixture design is valid, so Old finds both A-space designs of each run.
    assert old_totals["valid_count"] == [2, 2]


def test_compensation_results_file_keeps_finished_runs_after_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A study that fails during a run keeps every finished run in ``Results.json``."""

    def fail(key: str, stage: str, count: int) -> None:
        """Raise ``RuntimeError`` at the Old stage of run 2."""
        if (key, stage, count) == ("AffineFixture", "Old", 2):
            raise RuntimeError("controlled progress stop")

    _affine_fixture(monkeypatch)
    with pytest.raises(RuntimeError, match="controlled progress stop"):
        run_compensation_sweep(
            benchmark_keys=("AffineFixture",),
            n_runs=2,
            n_points_per_run=2,
            n_witness_samples=0,
            progress=fail,
            results_folder=tmp_path,
            show_figures=False,
        )
    (results_file,) = tmp_path.glob("*/*/Results.json")
    results = read_run_results(results_file)["results"]
    assert isinstance(results, dict)
    assert results["complete"] is False
    benchmarks = results["benchmarks"]
    assert isinstance(benchmarks, list) and len(benchmarks) == 1
    benchmark = benchmarks[0]
    assert isinstance(benchmark, dict)
    assert benchmark["completed_runs"] == 1
    runs = benchmark["runs"]
    assert isinstance(runs, list) and len(runs) == 1
    totals = benchmark["policy_totals"]
    assert isinstance(totals, dict)
    mode_b_totals = totals["ModeB"]
    assert isinstance(mode_b_totals, dict)
    # The unfinished run 2 has unavailable counts (None), not zero.
    assert mode_b_totals["valid_count"] == [2, None]


def test_compensation_study_closes_its_figures_when_the_show_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call whose show step fails closes the figures that it created and re-raises."""
    import matplotlib.pyplot as plt

    def failing_show(*, block: bool) -> None:
        """Raise ``RuntimeError`` in place of the window display."""
        raise RuntimeError("show failed")

    _affine_fixture(monkeypatch)
    monkeypatch.setattr(plt, "show", failing_show)
    open_before = set(plt.get_fignums())
    try:
        with pytest.raises(RuntimeError, match="show failed"):
            run_compensation_sweep(
                benchmark_keys=("AffineFixture",),
                n_runs=1,
                n_points_per_run=1,
                n_preparation_starts=0,
                n_witness_samples=0,
                results_folder=None,
                show_figures=True,
            )
        assert set(plt.get_fignums()) == open_before
    finally:
        # A regression leaves figures open; close them so later tests start clean.
        for number in set(plt.get_fignums()) - open_before:
            plt.close(number)


def test_compensation_study_keeps_its_figures_without_the_open_figure_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A study that keeps its figures open emits no many-open-figures warning."""
    import matplotlib
    import matplotlib.pyplot as plt

    _affine_fixture(monkeypatch)
    open_before = set(plt.get_fignums())
    # With the limit 1 and one open figure, the kept study figure would cross the limit, as the
    # 21st figure of the default study does with the default limit of 20.
    with matplotlib.rc_context({"figure.max_open_warning": 1}):
        plt.figure()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                study = run_compensation_sweep(
                    benchmark_keys=("AffineFixture",),
                    n_runs=1,
                    n_points_per_run=1,
                    n_preparation_starts=0,
                    n_witness_samples=0,
                    results_folder=None,
                    show_figures=False,
                    keep_figures=True,
                )
            assert len(study.figures) == 1
            assert not [item for item in caught if "figures have been opened" in str(item.message)]
            assert matplotlib.rcParams["figure.max_open_warning"] == 1
        finally:
            # Close the figure of the caller and the kept study figure.
            for number in set(plt.get_fignums()) - open_before:
                plt.close(number)
