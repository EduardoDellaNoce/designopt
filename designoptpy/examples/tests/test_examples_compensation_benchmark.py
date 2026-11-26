# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the compensation benchmark study of three start-reuse policies.

The study prepares valid designs per benchmark, then lets the policies Old, ModeA, and ModeB
search the B-space of the same A-space designs. An independent witness search checks each
A-space design. These tests protect the limited solves, the preparation, the counts and
costs, the stream identities, the executor independence, the progress reports, the input
checks, the witness search, the policy run summary, the figure, the results file and its
checkpoint, the figure cleanup of a failed call, and the kept figures without the Matplotlib
warning about many open figures.

Several tests replace the benchmark registry of the study module with a two-variable affine
fixture. Its response ``x_1`` lies in ``[0, 1]`` on the whole design space, and its limits are
``[0, 1]``, so every design of the fixture is valid. Every call passes ``results_folder=None``
or a temporary folder. Every call passes ``show_figures=False``, except one call that replaces
the show step with a function that raises.
"""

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
from examples.simple_examples import (
    benchmarking_solution_compensation_spaces as compensation_study,
)
from examples.simple_examples.benchmarking_solution_compensation_spaces import (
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
    """Replace the study registry with the one-benchmark affine fixture.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry after the test.
    response : callable, optional
        Response of the fixture, ``(n, 2)`` designs to ``(n, 1)`` outputs. ``None`` uses
        ``x[:, :1]``.

    Returns
    -------
    None
        The study module attribute ``BENCHMARK_REGISTRY`` holds only ``"AffineFixture"``:
        two variables in ``[0, 1]``, the A-space mask ``(True, False)``, and the output limits
        ``[0, 1]``.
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
    """Return the one-variable evaluator of the limited-solve cases.

    Parameters
    ----------
    physical : bool
        Add the physical feasibility deficit ``0.25 - b``.

    Returns
    -------
    callable
        Maps a vector ``[b]`` to a one-row evaluation with the performance deficit
        ``b - 0.25``.
    """

    def evaluate(design: FloatArray) -> DesignEvaluation:
        """Evaluate one vector ``[b]``.

        Parameters
        ----------
        design : FloatArray, shape (1,)
            Searched variable.

        Returns
        -------
        DesignEvaluation
            Performance deficit ``b - 0.25``; physical feasibility deficit ``0.25 - b`` or
            none.
        """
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
    """Evaluate the scripted points in order and return the last one.

    Parameters
    ----------
    evaluate : callable
        Evaluation function of the limited solve.
    initial_design, lower_bound, upper_bound : FloatArray
        Unused start and bounds of the solver interface.
    scoring : CompensationScoring
        Score of the returned step.
    noisy_repeats : bool
        Unused flag of the solver interface.
    max_iterations : int
        Unused limit of the solver interface.
    tolerance : float
        Unused tolerance of the solver interface.

    Returns
    -------
    CompensationOptimizationStep
        The last scripted point ``[0.0625]`` with its evaluation and score. An exception of
        ``evaluate`` propagates.
    """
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
    """Evaluate the scripted points, ignore every exception, and return the last evaluated one.

    Parameters
    ----------
    evaluate : callable
        Evaluation function of the limited solve.
    initial_design, lower_bound, upper_bound : FloatArray
        Unused start and bounds of the solver interface.
    scoring : CompensationScoring
        Score of the returned step.
    noisy_repeats : bool
        Unused flag of the solver interface.
    max_iterations : int
        Unused limit of the solver interface.
    tolerance : float
        Unused tolerance of the solver interface.

    Returns
    -------
    CompensationOptimizationStep
        The last scripted point whose evaluation succeeded.

    Notes
    -----
    The solver breaks the rule that an exception of ``evaluate`` must propagate. It models a
    solver that catches the stop of the limited solve and returns anyway.
    """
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
    """Return whether a model evaluation of one full design is valid.

    Parameters
    ----------
    evaluator : MappingEvaluator
        Full-design evaluator of a benchmark.
    design : FloatArray, shape (n_variables,)
        Design to evaluate again.

    Returns
    -------
    bool
        True when every performance and physical feasibility deficit is at or below zero.
    """
    evaluation = coerce_evaluation(evaluator.evaluate(design[None, :]), 1)
    return bool(
        np.all(evaluation.performance_deficit <= 0)
        and np.all(evaluation.physical_feasibility_deficit <= 0)
    )


def _assert_same_benchmark_results(
    first: CompensationBenchmarkResult, second: CompensationBenchmarkResult
) -> None:
    """Assert equal random draws, prepared designs, witness flags, and policy totals.

    Parameters
    ----------
    first, second : CompensationBenchmarkResult
        Results of one benchmark from two study calls.

    Returns
    -------
    None
        Failed assertions report a difference.
    """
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
    """A limited solve stops at a request beyond its cap or at a feasible score below the limit.

    Parameters
    ----------
    solver : callable
        Scripted study solver that requests ``[1.0], [0.75], [0.5], [0.125], [0.0625]``.
    max_evaluations : int
        Evaluation cap of the limited solve.
    objective_limit : float
        Objective limit of the limited solve.
    physical : bool
        Add the physical feasibility deficit ``0.25 - b``.
    reason : str
        Expected stop reason.
    count : int
        Expected number of evaluations.
    b : float
        Expected returned design.
    score : float
        Expected returned worst-case score.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The performance deficit is ``b - 0.25``, so the worst-case score is ``b - 0.25``. The
    cases are those of the reference vector ``G229-limited-solve-stops.json``. Case a stops at
    the fourth request and returns the best of three designs, ``[0.5]``. Case b stops at
    ``[0.125]``, the first score below 0. Case d shows that reaching the cap exactly does not
    stop. In case e every design with a negative score is physically infeasible, so the
    objective limit never applies. In case f the solver swallows the stop, and the limited
    solve still reports the stop of its guard.

    Regression: a solve that ignores the evaluation cap, stops at a physically infeasible
    design, stops when the cap is only reached, returns a design other than the best
    evaluated one, or reports ``"solver"`` after a swallowed stop.
    """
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
    """The preparation solves starts until it holds its target of valid designs.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry.
    n_preparation_starts : int
        Number of Latin hypercube starts.
    n_prepared_designs : int, "all", or None
        Target number of prepared designs.
    n_solved : int
        Expected number of solved starts.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every design of the affine fixture is valid, so each solve prepares one design. The
    target 2 therefore stops after two solves, and ``"all"`` solves all five starts. Each
    solve adds its own evaluations and one recheck row. Without a start, the policies still
    find a valid design for each A-space design: the B-space center.

    Regression: a preparation that does not stop at its target, ignores ``"all"``, counts no
    recheck row, or fails without starts.
    """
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
    """Each policy accounts for every A-space design, and the evidence is valid.

    Parameters
    ----------
    capsys : pytest.CaptureFixture[str]
        Text-capture fixture of the standard output.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each A-space design ends as a valid design or a failed search, so the two counts add up
    to the six designs of a run, and the two row sums add up to the evaluator counts. A
    witnessed false negative needs a witness and a failed search. A witness and a prepared
    design must be valid when the model evaluates them again, and a witness keeps the fixed
    A-space values. Without a run folder and a callback, the call prints the summary block
    and the elapsed time only.

    Regression: lost or double-counted A-space designs, costs that do not add up, a false
    negative without a witness, an invalid witness or prepared design, or extra console
    output.
    """
    study = run_compensation_sweep(
        benchmark_keys=("Booth",),
        n_runs=2,
        n_points_per_run=6,
        n_witness_samples=2_000,
        results_folder=None,
        show_figures=False,
    )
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
    """The results of a benchmark depend on its own stream identities only.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each stream seed is a hash of the study seed, the benchmark key, the run, and the purpose.
    Booth alone and Booth after Branin therefore draw the same preparation starts and A-space
    designs and give the same counts. Another study seed gives other A-space designs.

    Regression: streams that depend on the selection order of the benchmarks, or a seed that
    does not reach the streams.
    """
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
    """A process pool gives the results and the progress sequence of the serial study.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every preparation and every run is a task that draws from its own streams and builds its
    own evaluators, so the worker process and the task order cannot change a result. With an
    executor, the progress callback runs in this process in the serial order.

    Regression: an executor that changes a count, drops a task, or reorders progress.
    """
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
    """Each progress event arrives before the model rows of its stage, and a failure stops.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The fixture response records the latest progress event at each model call. A late event
    would leave the rows of its stage under the event before it, so every stage of the
    expected sequence must appear among the recorded events. The preparation has 20 starts,
    10 per design variable. The callback runs synchronously, so its exception ends the study
    before the work of the failing stage.

    Regression: late progress, a wrong stage order, or a swallowed callback error.
    """
    events: list[tuple[str, str, int]] = []
    evaluated_during: list[tuple[str, str, int]] = []

    def response(designs: FloatArray) -> FloatArray:
        """Record the current progress event and return the affine response.

        Parameters
        ----------
        designs : FloatArray, shape (n, 2)
            Designs of the fixture.

        Returns
        -------
        FloatArray, shape (n, 1)
            The first coordinate.
        """
        assert events, "the study evaluated a model row before its first progress event"
        evaluated_during.append(events[-1])
        return designs[:, :1]

    def report(key: str, stage: str, count: int) -> None:
        """Record one progress event.

        Parameters
        ----------
        key : str
            Benchmark key.
        stage : str
            Stage name.
        count : int
            Number of preparation starts, or the one-based run number.

        Returns
        -------
        None
            The event is appended to ``events``.
        """
        events.append((key, stage, count))

    _affine_fixture(monkeypatch, response)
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
    assert set(evaluated_during) == set(expected)

    failing_event = ("AffineFixture", "Old", 2)

    def fail(key: str, stage: str, count: int) -> None:
        """Record one progress event and raise at the failing event.

        Parameters
        ----------
        key : str
            Benchmark key.
        stage : str
            Stage name.
        count : int
            Number of preparation starts, or the one-based run number.

        Returns
        -------
        None
            The event is appended to ``events``; the failing event raises ``RuntimeError``.
        """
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
        pytest.param({"benchmark_keys": ("Booth", "Booth")}, ValueError, id="repeated-key"),
        pytest.param({"benchmark_keys": ("NotARealBenchmark",)}, KeyError, id="unknown-key"),
    ],
)
def test_compensation_study_rejects_invalid_settings_before_the_run_folder(
    keywords: dict[str, object], error: type[Exception], tmp_path: Path
) -> None:
    """An invalid setting raises before the study creates its run folder.

    Parameters
    ----------
    keywords : dict of str to object
        One invalid keyword of the study call.
    error : type of Exception
        Expected exception type.
    tmp_path : Path
        Empty results folder of the call.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every check, also the registry lookup, runs before the run folder exists. A Boolean is
    not an integer count. A repeated key would overwrite the figure files of its first run.

    Regression: invalid input that creates a run folder or starts work.
    """
    with pytest.raises(error):
        run_compensation_sweep(
            **keywords,  # type: ignore[arg-type]
            results_folder=tmp_path,
            show_figures=False,
        )
    assert list(tmp_path.iterdir()) == []


class _CountingEvaluator:
    """Evaluate ``[a, b]`` designs with one witness region and count the calls.

    The performance deficit is ``b - 2`` for ``a < 0.5`` and ``1`` otherwise. Every B-space
    value in ``[0, 1]`` is a witness for ``a < 0.5``, and none exists for ``a >= 0.5``. The
    designs have no physical feasibility requirement.
    """

    def __init__(self) -> None:
        """Start with zero calls.

        No inputs.

        Returns
        -------
        None
            No return value.
        """
        self.calls = 0

    def evaluate(self, designs: FloatArray, /) -> DesignEvaluation:
        """Return the deficits of a batch of designs.

        Parameters
        ----------
        designs : FloatArray, shape (n, 2)
            Full designs ``[a, b]``.

        Returns
        -------
        DesignEvaluation
            One performance deficit per row and no physical feasibility deficit.
        """
        self.calls += 1
        deficit = np.where(designs[:, 0] < 0.5, designs[:, 1] - 2.0, 1.0)
        return DesignEvaluation(deficit[:, None], np.empty((designs.shape[0], 0)))


@pytest.mark.parametrize(
    ("n_samples", "found", "evaluations", "calls"),
    [
        pytest.param(25, [True, False], [10, 25], 4, id="budget-25"),
        pytest.param(0, [False, False], [0, 0], 0, id="no-budget"),
    ],
)
def test_witness_search_finds_witnesses_and_counts_whole_batches(
    n_samples: int, found: list[bool], evaluations: list[int], calls: int
) -> None:
    """The witness search stops at the first valid batch and counts every evaluated row.

    Parameters
    ----------
    n_samples : int
        Witness budget per A-space design.
    found : list of bool
        Expected witness flags.
    evaluations : list of int
        Expected evaluated rows per A-space design.
    calls : int
        Expected number of evaluator calls.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    With batches of 10, the design ``a = 0`` finds a witness in its first batch (10 rows). The
    design ``a = 1`` has none, so it draws batches of 10, 10, and 5 rows, its whole budget of
    25. That is four evaluator calls. A zero budget evaluates nothing.

    Regression: a lost batch count, a search that stops early without a witness, an invalid
    witness, or work with a zero budget.
    """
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
    """The run summary labels valid designs and finds the witnessed false negatives.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The inputs are those of the reference vector ``G230-policy-run-summary.json``. Row 0 is
    valid; row 1 violates a performance requirement; row 2 is physically infeasible; row 3 is
    valid, because ``-inf`` satisfies a requirement; row 4 is rejected by ``+inf``. The rows
    with a witness but no valid design are 1 and 2. Metadata of another type and misaligned
    witness flags raise.

    Regression: a valid label that ignores physical feasibility or ``+inf``, costs assigned to
    the wrong group, or a false negative without a witness.
    """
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
    """The figure plots the valid-search and failed-search rows of each policy per run.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The top panel shows ``valid_evaluations`` and the bottom panel
    ``failed_search_evaluations`` of :meth:`CompensationBenchmarkResult.policy_totals`, one
    line per policy at the run numbers 1 and 2.

    Regression: a panel that plots the wrong cost, a missing or reordered policy, or wrong
    run positions.
    """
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
    """A recorded study saves its figures, its console log, and a complete ``Results.json``.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry.
    tmp_path : Path
        Results folder of the call.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    With a run folder, the study draws the figure of each benchmark and saves it as
    ``<key>-ModelEvaluations.png`` and ``.pdf``. The console log ends with the elapsed time,
    so it is complete. Without ``keep_figures``, the call returns no figure. The last file is
    the complete ``Results.json``: every design of the affine fixture is valid, so Old finds a
    valid design for both A-space designs of each run.

    Regression: a missing figure format, a missing figure, an incomplete console log, a results
    file without runs, or an incomplete final results file.
    """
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
    assert old_totals["valid_count"] == [2, 2]


def test_compensation_results_file_keeps_finished_runs_after_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A study that fails during a run keeps every finished run in ``Results.json``.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry.
    tmp_path : Path
        Results folder of the call.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The progress callback raises before the Old search of run 2, so run 1 is the only finished
    run. The checkpoint after run 1 stays the last results file: it is not complete, it holds
    one run, and the counts of the unfinished run 2 are unavailable (``None``), not zero.

    Regression: a failure that loses finished runs, or an unfinished run written as zero.
    """

    def fail(key: str, stage: str, count: int) -> None:
        """Raise ``RuntimeError`` at the Old stage of run 2.

        Parameters
        ----------
        key : str
            Benchmark key.
        stage : str
            Stage name.
        count : int
            Number of preparation starts, or the one-based run number.

        Returns
        -------
        None
            The failing event raises ``RuntimeError``.
        """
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
    assert mode_b_totals["valid_count"] == [2, None]


def test_compensation_study_closes_its_figures_when_the_show_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call whose show step fails closes the figures that it created and re-raises.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry and ``matplotlib.pyplot.show``.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The replaced ``matplotlib.pyplot.show`` raises ``RuntimeError``. The call with
    ``show_figures=True`` must propagate it and leave no new pyplot figure open.

    Regression: a failed show that leaves the figures of the call open.
    """
    import matplotlib.pyplot as plt

    def failing_show(*, block: bool) -> None:
        """Raise ``RuntimeError`` in place of the window display.

        Parameters
        ----------
        block : bool
            Blocking flag of the show call; not used.

        Returns
        -------
        None
            It never returns.
        """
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
    """A study that keeps its figures open draws them without the many-figures warning.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Patch fixture that restores the study registry.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Matplotlib warns when it creates a pyplot figure while ``figure.max_open_warning``
    figures are open. The test sets this limit to 1 and opens one figure before the call, so
    the kept study figure would cross the limit, as the 21st figure of the default study does
    with the default limit of 20. The call must emit no such warning and must leave the limit
    of the caller unchanged.

    Regression: the "More than 20 figures" warning in a default study run with windows.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    _affine_fixture(monkeypatch)
    open_before = set(plt.get_fignums())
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
