# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare two compensation configurations across selected formula-based benchmarks.

Hold A-space variables fixed and optimize B-space
variables to satisfy requirements for each sampled design.
ModeA reuses one closest evaluated candidate and permits an unlimited number of optimizations.
ModeB reuses all closest evaluated candidates, includes
unsuccessful designs, and permits three optimizations per sample.
Each repetition uses fresh evaluator configurations and
the same Latin hypercube A-space samples for both modes.
The study returns and prints counts of found satisfying and returned violating
compensations.
A violating returned candidate does not prove that all allowed B-space choices fail.
ModeB changes cache reuse and the search cap together, so this is a combined-policy comparison.
Its three-start cap can reduce work and the chance of finding a satisfying compensation.
The study has no independent B-space witness search and draws no figure.

A call without options runs the full study: every benchmark of the catalogue with both
A-space and B-space variables (:data:`DEFAULT_BENCHMARK_KEYS`), ten repetitions, and 50 A-space
samples per repetition. This run is long. A fast first run with the small settings of
:data:`FAST_FIRST_RUN` is short::

    from examples.simple_examples.benchmarking_solution_compensation_spaces import (
        FAST_FIRST_RUN,
        run_compensation_sweep,
    )

    run_compensation_sweep(**FAST_FIRST_RUN)

A call, and also direct execution, prints the summary of :func:`print_compensation_summary`.
It records this console output in a new
``RESULTS/benchmarking_solution_compensation_spaces_run_compensation_sweep/<timestamp>``
folder below the current folder. ``results_folder=None``, or the script option ``--no-save``,
writes no file. Direct execution runs the full study and also prints a progress line before
each mode. ``python benchmarking_solution_compensation_spaces.py --fast-first-run`` runs the
small study.

A Latin hypercube divides each coordinate range into equal strata and samples each stratum once.
This spreads samples across each coordinate range while randomizing their combinations.

Finite sample counts limit what a count can show. Suppose that the good A-space choices fill
the fraction ``p`` of the A-space box. Then ``N`` independent uniform samples miss them all
with the probability ``(1 - p)**N``. For ``p = 1/N`` this is about ``exp(-1)``, about 0.37. A
benchmark whose count stays zero therefore has no certified empty good region, and a small
good region needs many samples before it appears in the counts.
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

import numpy as np

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition
from designoptpy.sso import CompensationEvaluator, MappingEvaluator

#: Every catalogue benchmark with at least one fixed A-space and one optimized B-space
#: variable, in catalogue order. The list follows the catalogue, so a new benchmark with such
#: a partition joins the study without an edit here.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = tuple(
    key
    for key, entry in BENCHMARK_REGISTRY.items()
    if entry.compensation_is_a_space is not None
    and bool(np.any(entry.compensation_is_a_space))
    and not bool(np.all(entry.compensation_is_a_space))
)


class CompensationSweepSettings(TypedDict, total=False):
    """Name the study settings that a fast first run replaces.

    Each key is a keyword of :func:`run_compensation_sweep`, with the same meaning and type.
    A typed dictionary declares the value type of each key, so ``**settings`` passes
    type-checked keywords.
    """

    benchmark_keys: Sequence[str]
    n_points_per_run: int
    n_runs: int


#: Small settings of a fast first run: six inexpensive two-variable benchmarks, two
#: repetitions, and 20 A-space samples per repetition. These were the former defaults.
#: Fewer samples give less precise counts.
FAST_FIRST_RUN: Final[CompensationSweepSettings] = {
    "benchmark_keys": (
        "Booth",
        "Branin",
        "McCormick",
        "ThreeHumpCamel",
        "StyblinskiTang-2",
        "Trid-2",
    ),
    "n_points_per_run": 20,
    "n_runs": 2,
}


@dataclass(frozen=True, slots=True, eq=False)
class CompensationModeResult(ImmutableArrayRecord):
    """Store requirement counts for one compensation configuration.

    A-space contains fixed design choices.
    B-space contains the variables optimized to compensate for them.
    Divide the satisfying-compensation count by the sample count to estimate this policy's
    observed success fraction. A returned violating candidate is a search miss, not proof
    that the fixed A-space choice has no satisfying B-space compensation.

    Attributes
    ----------
    mode_name : str
        Configuration label (``"ModeA"`` or ``"ModeB"``).
    satisfying_count : int
        Number of A-space samples for which a satisfying compensation was found.
    returned_violating_count : int
        Number of A-space samples whose returned compensation violated a requirement.
        A violating returned candidate does not certify that no satisfying compensation exists.
    n_samples : int
        Total number of A-space samples evaluated across all runs.
    """

    mode_name: str
    satisfying_count: int
    returned_violating_count: int
    n_samples: int

    @property
    def satisfying_fraction(self) -> float:
        """Return the observed fraction with a found satisfying compensation.

        No explicit inputs.

        Returns
        -------
        float
            ``satisfying_count / n_samples`` in ``[0, 1]``, or ``nan`` if no samples ran.
        """

        return self.satisfying_count / self.n_samples if self.n_samples else float("nan")


@dataclass(frozen=True, slots=True, eq=False)
class CompensationBenchmarkResult(ImmutableArrayRecord):
    """Store each compensation configuration's sampled counts for one benchmark.

    All configurations evaluate the same fixed-variable samples
    within a repetition, which supports a paired comparison.

    Attributes
    ----------
    benchmark_key : str
        Key in the stored benchmark list, for example ``"Booth"``.
    display_name : str
        Human-readable benchmark name.
    mode_results : tuple of CompensationModeResult
        One aggregate result per evaluator configuration.
    """

    benchmark_key: str
    display_name: str
    mode_results: tuple[CompensationModeResult, ...]


def _compensation_evaluator_modes(
    base_evaluator: MappingEvaluator,
    entry: BenchmarkDefinition,
) -> dict[str, CompensationEvaluator]:
    """Create the two compensation evaluators used in this comparison.

    A-space variables remain fixed during each evaluation.
    The evaluator searches B-space values to compensate for them.
    ModeA uses one cached candidate and no optimization cap. ModeB uses the full cache
    and caps optimization attempts at three. ModeB also admits unsuccessful cached designs.
    These changes can supply different starts and reduce search work or solution quality.
    The comparison does not isolate the cap's effect from the cache policy's effect.
    The cache stores previously evaluated designs so nearby A-space inputs can reuse
    candidate B-space starts. These starts guide new searches; they are not certificates
    that the new A-space sample is feasible.

    Parameters
    ----------
    base_evaluator : MappingEvaluator
        Full-design evaluator wrapping the benchmark function and its limits.
    entry : BenchmarkDefinition
        Record in the stored benchmark list supplying the A/B-space partition and bounds.

    Returns
    -------
    dict[str, CompensationEvaluator]
        ``"ModeA"`` reuses a single closest-evaluated candidate with unbounded optimizations
        (one-candidate reuse). ``"ModeB"`` pools every closest-evaluated candidate, including
        invalid designs, but caps the number of optimizations per sample (reuse with a finite
        optimization limit).
    """

    mask = np.asarray(entry.compensation_is_a_space, dtype=bool)
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    return {
        "ModeA": CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            maximum_closest_evaluated=1,
            maximum_optimizations=None,
            include_invalid_in_closest=False,
            append_new_closest=True,
        ),
        "ModeB": CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            maximum_closest_evaluated=None,
            maximum_optimizations=3,
            include_invalid_in_closest=True,
            append_new_closest=True,
        ),
    }


def run_compensation_sweep(
    *,
    benchmark_keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    n_points_per_run: int = 50,
    n_runs: int = 10,
    seed: int = 13,
    progress: Callable[[str, str, int], None] | None = None,
    results_folder: str | Path | None = "RESULTS",
    executor: Executor | None = None,
) -> tuple[CompensationBenchmarkResult, ...]:
    """Print and return the counts of both compensation configurations on each benchmark.

    The function draws one Latin hypercube A-space sample for each repetition and gives it to
    both modes. Repetition ``i``, counted from zero, starts its random generator from the seed
    ``seed + i``. It creates fresh modes for every repetition, so cached candidate state does
    not pass between repetitions.
    Counts describe found satisfying and returned violating compensations for this policy.
    A returned violation does not certify infeasibility of the A-space choice.
    Finite A-space samples also cannot establish region-wide feasibility.
    The two modes change cache selection and optimization limits together.
    The three-attempt policy may use less work and miss a compensation a longer search finds.

    The defaults run the full study, which is long. ``run_compensation_sweep(**FAST_FIRST_RUN)``
    runs a short study with the small settings of :data:`FAST_FIRST_RUN`.
    At the end, the function prints the summary of :func:`print_compensation_summary`.

    Parameters
    ----------
    benchmark_keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list to sweep; each must appear in
        :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    n_points_per_run : int, default=50
        Number of Latin-hypercube A-space samples drawn per Monte Carlo run.
    n_runs : int, default=10
        Number of independent Monte Carlo runs per benchmark. The defaults give 500 samples
        per mode and benchmark. A satisfying fraction ``f`` from ``N`` samples has the standard
        error ``sqrt(f * (1 - f) / N)`` for independent samples, at most about 0.022 for
        ``N = 500``. The samples of one repetition are not independent: a Latin hypercube
        spreads them, and the cache passes candidates between them. Treat this value as a
        rough guide.
    seed : int, default=13
        Base seed; run ``i`` uses ``seed + i``.
    progress : callable, optional
        Receive ``(benchmark_key, mode_name, repetition)`` immediately before each mode's work.
        Repetition is one-based. Omitted reports no progress.
        The callback runs synchronously; its exceptions stop the study. With an ``executor``,
        it runs in this process after the result of a repetition arrives, once per mode, in
        benchmark and repetition order.
    executor : concurrent.futures.Executor, optional
        Runs the repetitions as independent tasks, one per benchmark and repetition. ``None``
        (default) runs them one after another in this process. Each task looks the benchmark
        up by its key, builds its evaluators, and draws its sample from ``seed + i``, so the
        counts do not depend on the executor or on the order of the tasks. The searches are
        many small Python-level calls that hold the interpreter lock, so a
        :class:`~concurrent.futures.ProcessPoolExecutor` is the useful choice. The total work
        does not fall. The workers must not print, because a recorded run keeps only the
        console of this process.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new
        ``<results_folder>/benchmarking_solution_compensation_spaces_run_compensation_sweep/
        <timestamp>`` run folder. A relative path starts at the current folder. The run folder
        receives ``Console Output.txt``, a copy of the console output of the call, with the
        summary. None writes no file.

    Returns
    -------
    tuple of CompensationBenchmarkResult
        One result per requested benchmark, in the given order.

    Raises
    ------
    ValueError
        If n_runs or n_points_per_run is not a positive integer.
    KeyError
        If a requested benchmark key is unavailable.

    Notes
    -----
    A Latin hypercube samples once from each equal coordinate stratum. Monte Carlo
    estimates use random samples.
    The seed sets the random-generator initial state, making the configured repetitions
    reproducible. One repetition is the work of :func:`_repetition_counts`.
    The count and key checks run before the run folder is created, so an invalid request
    writes no file.
    """
    for name, count in (("n_runs", n_runs), ("n_points_per_run", n_points_per_run)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError(f"{name} must be a positive integer.")
    # Look every benchmark up first, so an unknown key raises before the run folder exists and
    # before any work starts.
    for key in benchmark_keys:
        BENCHMARK_REGISTRY[key]
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "benchmarking_solution_compensation_spaces_run_compensation_sweep",
            results_folder=Path(results_folder),
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        results: list[CompensationBenchmarkResult] = []
        pending = None
        if executor is not None:
            pending = [
                [
                    executor.submit(_repetition_counts, key, seed + run_index, n_points_per_run)
                    for run_index in range(n_runs)
                ]
                for key in benchmark_keys
            ]
        for position, key in enumerate(benchmark_keys):
            entry = BENCHMARK_REGISTRY[key]
            counters: dict[str, list[int]] = {}
            for run_index in range(n_runs):
                if pending is None:
                    started = None
                    if progress is not None:
                        started = functools.partial(_report_mode, progress, key, run_index + 1)
                    counts = _repetition_counts(key, seed + run_index, n_points_per_run, started)
                else:
                    counts = pending[position][run_index].result()
                    if progress is not None:
                        for name in counts:
                            progress(key, name, run_index + 1)
                for name, values in counts.items():
                    totals = counters.setdefault(name, [0, 0, 0])
                    for index, value in enumerate(values):
                        totals[index] += value

            mode_results = tuple(
                CompensationModeResult(name, satisfying, violating, total)
                for name, (satisfying, violating, total) in counters.items()
            )
            results.append(CompensationBenchmarkResult(key, entry.display_name, mode_results))
        print_compensation_summary(results)
    return tuple(results)


def _repetition_counts(
    key: str,
    run_seed: int,
    n_points_per_run: int,
    mode_started: Callable[[str], None] | None = None,
) -> dict[str, tuple[int, int, int]]:
    """Run both compensation modes on one Latin hypercube A-space sample (one repetition).

    Parameters
    ----------
    key : str
        Benchmark key in :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    run_seed : int
        Seed of the generator of this repetition's sample.
    n_points_per_run : int
        Positive number of A-space samples.
    mode_started : callable, optional
        Called with the mode name immediately before the work of that mode.

    Returns
    -------
    dict of str to tuple of int
        For each mode, in the order of :func:`_compensation_evaluator_modes`: the number of
        samples with a found satisfying compensation, the number with a returned violating
        one, and the number of samples.

    Raises
    ------
    KeyError
        If ``key`` is not in the stored benchmark list.

    Notes
    -----
    The function builds new evaluators for the repetition, so no cached candidate state passes
    between repetitions. Both modes evaluate the same sample, so their counts form a paired
    comparison. The function is module level and takes only plain values, so an executor can
    run it in another process.
    """
    entry = BENCHMARK_REGISTRY[key]
    base_evaluator = MappingEvaluator(
        entry.function,
        performance_lower=entry.desired_output_lower_limit,
        performance_upper=entry.desired_output_upper_limit,
    )
    mask = np.asarray(entry.compensation_is_a_space, dtype=bool)
    a_space_box = Box(
        lower=entry.design_space_lower_bound[mask],
        upper=entry.design_space_upper_bound[mask],
    )
    modes = _compensation_evaluator_modes(base_evaluator, entry)
    rng = np.random.default_rng(run_seed)
    a_samples = latin_hypercube_sample(a_space_box, n_points_per_run, rng=rng)
    counts: dict[str, tuple[int, int, int]] = {}
    for name, evaluator in modes.items():
        if mode_started is not None:
            mode_started(name)
        evaluation = evaluator.evaluate(a_samples)
        satisfied = np.all(evaluation.performance_deficit <= 0, axis=1)
        if evaluation.physical_feasibility_deficit.shape[1] > 0:
            satisfied &= np.all(evaluation.physical_feasibility_deficit <= 0, axis=1)
        counts[name] = (int(np.sum(satisfied)), int(np.sum(~satisfied)), int(a_samples.shape[0]))
    return counts


def _report_mode(
    progress: Callable[[str, str, int], None], key: str, repetition: int, name: str
) -> None:
    """Forward the start of one mode to the study progress callback.

    Parameters
    ----------
    progress : callable
        Study callback, called as ``progress(key, name, repetition)``.
    key : str
        Benchmark key.
    repetition : int
        One-based repetition number.
    name : str
        Mode name.

    Returns
    -------
    None
        No return value.
    """
    progress(key, name, repetition)


def print_compensation_summary(results: Sequence[CompensationBenchmarkResult]) -> None:
    """Print observed compensation success and returned-violation counts for each policy.

    Parameters
    ----------
    results : sequence of CompensationBenchmarkResult
        Output of :func:`run_compensation_sweep`.

    Returns
    -------
    None
        No return value.
    """

    for result in results:
        print(f"\n{result.display_name} ({result.benchmark_key})")
        for mode in result.mode_results:
            print(
                f"  {mode.mode_name:>6s}: "
                f"{mode.satisfying_count}/{mode.n_samples} found satisfying "
                f"({100.0 * mode.satisfying_fraction:5.1f}%), "
                f"{mode.returned_violating_count} returned violating (not certified infeasible)"
            )


if __name__ == "__main__":

    def print_compensation_progress(key: str, mode: str, repetition: int) -> None:
        """Print the benchmark, compensation mode, and repetition before that run starts.

        Parameters
        ----------
        key : str
            Selected benchmark registry key.
        mode : str
            Compensation policy name: ModeA or ModeB.
        repetition : int
            One-based repetition number reported by the study.

        Returns
        -------
        None
            No return value.
        """
        return print(f"Starting {key}: {mode}, repetition {repetition}", flush=True)

    parser = argparse.ArgumentParser(
        description=(
            "Run the compensation study and record it below RESULTS in the current folder."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the small settings of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    settings: CompensationSweepSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The study prints its summary at the end; a recorded run keeps it in the console log.
    run_compensation_sweep(
        **settings,
        progress=print_compensation_progress,
        results_folder=None if arguments.no_save else "RESULTS",
    )
