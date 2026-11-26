# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 10: repeat a paired SSO batch over independent seeds and summarize the outcomes.

One batch with one seed compares two configurations once. The comparison can reflect the
random draws of that seed instead of the configurations. This lesson repeats the same paired
batch with the seeds ``seed, seed + 1, ...``: independent replicates. For each configuration,
it summarizes the outcomes with their mean, sample standard deviation, and standard error, and
it summarizes the paired differences of the two configurations.

The problem is the sphere of Tutorial 02: a design ``[x1, x2, x3]`` is good when its distance
from the origin is at most 5. The configuration ``larger`` samples 200 designs per iteration;
``smaller`` samples 100 and names ``larger`` as its reference. The outcome of a run is its last
sampled volume before trimming.

The default call runs 10 replicates. :data:`FAST_FIRST_RUN` holds 3 replicates for a first
run::

    from examples.tutorials.tutorial_10_independent_replicates import FAST_FIRST_RUN, run

    run(**FAST_FIRST_RUN)

``python tutorial_10_independent_replicates.py --fast-first-run`` runs them from the command
line. The lesson draws no figure.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BatchCase,
    BatchSsoResult,
    BoxOptimizationResult,
    DescriptiveStatistics,
    MappingEvaluator,
    descriptive_statistics,
    paired_difference_statistics,
)
from designoptpy.sso.batch import batch_sso_stochastic_analysis

if TYPE_CHECKING or __package__:
    from ._lesson_records import box_search_record, statistics_record
else:
    from _lesson_records import box_search_record, statistics_record

#: Radius of the ball of good designs.
SPHERE_RADIUS: Final = 5.0


def distance_from_origin(designs: FloatArray) -> FloatArray:
    """Return the Euclidean distance of each design from the origin.

    Parameters
    ----------
    designs : FloatArray
        Finite real design matrix of shape (n_samples, 3), one design per row.

    Returns
    -------
    FloatArray
        Distances as an (n_samples, 1) raw-performance matrix.

    Notes
    -----
    With the upper limit 5, ``MappingEvaluator`` divides by the limit magnitude, so the
    deficit is ``(distance - 5) / 5``.
    """
    return np.linalg.norm(designs, axis=1, keepdims=True)


class _FastFirstRun(TypedDict, total=False):
    """Keywords of :func:`run` for a fast first run.

    Attributes
    ----------
    replicate_count : int
        Number of independent replicates.
    """

    replicate_count: int


#: Smaller settings for a fast first run: 3 replicates instead of 10. Fewer replicates give a
#: less precise estimate of the variation between seeds.
FAST_FIRST_RUN: Final[_FastFirstRun] = {"replicate_count": 3}


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReplicateLesson(ImmutableArrayRecord):
    """Results of the replicate lesson.

    Attributes
    ----------
    cases : tuple[BatchCase, BatchCase]
        The configurations ``larger`` and ``smaller``, in this order.
    replicate_seeds : tuple[int, ...]
        Seed of each replicate: ``seed, seed + 1, ...``.
    replicates : tuple[BatchSsoResult, ...]
        Full batch result of each replicate, with the search of each configuration.
    outcomes : tuple[tuple[float | None, float | None], ...]
        ``(larger, smaller)`` last sampled volume before trimming of each replicate. ``None``
        marks an unavailable outcome, a run without an iteration.
    summary : tuple[DescriptiveStatistics, DescriptiveStatistics]
        Statistics of the outcomes of ``larger`` and of ``smaller`` over the replicates.
    paired_difference : DescriptiveStatistics
        Statistics of the per-replicate differences ``smaller - larger``: the case minus its
        reference.
    """

    cases: tuple[BatchCase, BatchCase]
    replicate_seeds: tuple[int, ...]
    replicates: tuple[BatchSsoResult, ...]
    outcomes: tuple[tuple[float | None, float | None], ...]
    summary: tuple[DescriptiveStatistics, DescriptiveStatistics]
    paired_difference: DescriptiveStatistics


def run(
    *,
    replicate_count: int = 10,
    maximum_iterations: int = 20,
    number_samples: int = 200,
    seed: int = 4,
    results_folder: str | Path | None = "RESULTS",
) -> ReplicateLesson:
    """Repeat the paired ``larger``/``smaller`` batch over independent seeds and summarize it.

    Each replicate runs one box SSO batch with the two configurations from ``[0, 0, 0]`` in
    ``[-6, 6] ** 3``. Both use the growth rate 0.2 without adaptive growth, the consolidation
    purity 1, no leanness, ``maximum_iterations`` iterations in each phase, and the evaluation
    cap ``2 * maximum_iterations * number_samples``. ``larger`` samples ``number_samples``
    designs per iteration, and ``smaller`` samples ``max(1, number_samples // 2)``.
    Replicate ``i`` (zero-based) uses the seed ``seed + i``. The function prints one timed
    line per replicate with both outcomes, then a summary table with the mean, the sample
    standard deviation, the standard error, and the available count of each configuration,
    and one line with the paired difference ``smaller - larger``. Last, it prints the elapsed
    time and, with a run folder, writes ``Results.json``.

    Parameters
    ----------
    replicate_count : int, default=10
        Positive number of independent replicates.
    maximum_iterations : int, default=20
        Positive iteration limit of each phase, exploration and consolidation.
    number_samples : int, default=200
        Positive number of designs per iteration of ``larger``.
    seed : int, default=4
        Nonnegative seed of the first replicate. It is an integer, not a generator, because
        each replicate records its own integer seed and can be repeated by that seed alone.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_10_independent_replicates/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output, and ``Results.json``, the settings and numbers of the run. None
        writes no file. Source files are never copied.

    Returns
    -------
    ReplicateLesson
        The two cases, the replicate seeds, the batch result of each replicate, the outcomes,
        the statistics of each configuration, and the paired-difference statistics.

    Raises
    ------
    TypeError
        If a count or ``seed`` is not an integer; a Boolean is not an integer.
    ValueError
        If ``replicate_count``, ``maximum_iterations``, or ``number_samples`` is below one,
        or ``seed`` is negative. These checks run before the run folder is created.

    Notes
    -----
    Paired configurations: within one replicate, the batch runner starts both configurations
    from the same generator state. Giving compared configurations the same random stream is
    called common random numbers. One seed shows one difference; the replicates show whether
    that difference exceeds the variation between seeds. NumPy hashes each integer seed
    through ``SeedSequence``, so consecutive seeds give statistically independent streams.

    Statistics: ``descriptive_statistics`` gives the mean and the unbiased sample variance
    (divisor ``n - 1``) of the available outcomes. The sample standard deviation is the square
    root of the variance, and the standard error divides it by the square root of the
    available count. It estimates the uncertainty of the mean. Fewer than two available
    outcomes give unavailable values (``-``), not zero. An unavailable outcome counts as
    missing, never as zero.

    Paired difference: within a replicate both configurations share the start state, so the
    variance of their difference is ``var(a) + var(b) - 2 cov(a, b)``. It is smaller than the
    sum of the two variances only when common random numbers correlate the outcomes
    positively; a shared start state does not guarantee a positive covariance. Compare the
    mean difference with its standard error: a mean difference within about two standard
    errors is consistent with seed variation. This rule uses the normal approximation, which
    is valid for many replicates.

    Stopping reasons: the ``larger`` runs evaluate exactly the scheduled
    ``2 * maximum_iterations * number_samples`` rows, which equals the evaluation cap. Reaching
    the cap is therefore expected, and ``evaluation-limit`` appears among the reasons of the
    ``larger`` runs. When the last consolidation batch does not meet the consolidation purity
    1, it is the only and primary reason. The cap refuses no batch, so it does not change the
    outcome. The ``smaller`` runs use half of the cap.

    Relation to tutorial 07: with the default arguments, replicate 1 (seed 4) repeats the
    comparison of the cases S001 and S002 of tutorial 07. Both lessons run these cases from
    the seed 4 with the same sample counts, iteration limits, growth rate, consolidation
    purity, and leanness rule, so replicate 1 gives the same outcomes. Only the evaluation cap
    of this lesson differs, so the reasons of ``larger`` can add ``evaluation-limit``.

    Limits: a completed run does not certify convergence. A supplied function with its own
    random numbers, such as an evaluator factory or a closure, needs separate control of its
    randomness. Very small budgets can give identical outcomes for both configurations. Each
    run keeps the warning threshold (``logging_level="warning"``), so the replicates print no
    per-iteration records.
    """
    started = time.perf_counter()
    replicate_count = validate_integer(replicate_count, "replicate_count", minimum=1)
    maximum_iterations = validate_integer(maximum_iterations, "maximum_iterations", minimum=1)
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    seed = validate_integer(seed, "seed", minimum=0)
    smaller_samples = max(1, number_samples // 2)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_10_independent_replicates", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        evaluator = MappingEvaluator(distance_from_origin, performance_upper=SPHERE_RADIUS)
        # The two paired configurations: only the sample count differs.
        shared = {"growth_rate": 0.2, "consolidation_purity": 1.0, "apply_leanness": "never"}
        cases = (
            BatchCase("larger", "", {**shared, "number_samples": number_samples}),
            BatchCase("smaller", "larger", {**shared, "number_samples": smaller_samples}),
        )
        # Fixed options of every run. The warning threshold keeps each run silent.
        fixed_options: dict[str, object] = {
            "adaptive_growth": False,
            "maximum_exploration_iterations": maximum_iterations,
            "maximum_consolidation_iterations": maximum_iterations,
            "maximum_function_evaluations": 2 * maximum_iterations * number_samples,
            "logging_level": "warning",
        }
        replicate_seeds = tuple(seed + index for index in range(replicate_count))
        replicates: list[BatchSsoResult] = []
        outcomes: list[tuple[float | None, float | None]] = []
        for index, replicate_seed in enumerate(replicate_seeds):
            replicate_started = time.perf_counter()
            # Both configurations start from copies of the generator of this seed.
            batch = batch_sso_stochastic_analysis(
                cases,
                evaluator,
                np.zeros(3),
                np.full(3, -6.0),
                np.full(3, 6.0),
                fixed_options=fixed_options,
                rng=replicate_seed,
            )
            larger, smaller = (_outcome(metrics.measure_before_trim) for metrics in batch.metrics)
            replicates.append(batch)
            outcomes.append((larger, smaller))
            print(
                f"Replicate {index + 1} of {replicate_count} (seed {replicate_seed}): "
                f"larger {_general(larger)}, smaller {_general(smaller)}, "
                f"{time.perf_counter() - replicate_started:.1f} s",
                flush=True,
            )

        summary = (
            descriptive_statistics(outcome[0] for outcome in outcomes),
            descriptive_statistics(outcome[1] for outcome in outcomes),
        )
        # The case minus its reference: smaller names larger as its reference.
        paired = paired_difference_statistics((outcome[1], outcome[0]) for outcome in outcomes)
        print(flush=True)
        print(f"Last sampled volume before trimming over {replicate_count} replicates", flush=True)
        print(
            f"  {'Case':<10} {'Mean':>10} {'Std. dev.':>10} {'Std. err.':>10} {'Available':>10}",
            flush=True,
        )
        for case, statistics in zip(cases, summary, strict=True):
            deviation = (
                None
                if statistics.sample_variance is None
                else float(np.sqrt(statistics.sample_variance))
            )
            print(
                f"  {case.id:<10} {_general(statistics.mean, '-'):>10} "
                f"{_general(deviation, '-'):>10} {_general(statistics.standard_error, '-'):>10} "
                f"{statistics.count:>10d}",
                flush=True,
            )
        print(
            f"  Paired difference smaller - larger: mean {_general(paired.mean, '-')}, "
            f"standard error {_general(paired.standard_error, '-')}, {paired.count} complete "
            "pairs",
            flush=True,
        )
        print(flush=True)
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            replicate_records: list[RunResultsValue] = []
            for replicate_seed, batch in zip(replicate_seeds, replicates, strict=True):
                searches: dict[str, RunResultsValue] = {}
                for case, result in zip(batch.cases, batch.optimization_results, strict=True):
                    if not isinstance(result, BoxOptimizationResult):
                        raise TypeError("a box batch must return box optimization results")
                    searches[case.id] = box_search_record(result)
                replicate_records.append({"seed": replicate_seed, "searches": searches})
            write_run_results(
                archive.path,
                run_name="tutorial_10_independent_replicates",
                elapsed_seconds=elapsed,
                settings={
                    "seed": seed,
                    "replicate_count": replicate_count,
                    "maximum_iterations": maximum_iterations,
                    "number_samples": number_samples,
                },
                results={
                    "cases": [
                        {"id": "larger", "reference_id": None, "number_samples": number_samples},
                        {
                            "id": "smaller",
                            "reference_id": "larger",
                            "number_samples": smaller_samples,
                        },
                    ],
                    "replicate_seeds": list(replicate_seeds),
                    "outcomes": [list(outcome) for outcome in outcomes],
                    "summary": {
                        "larger": statistics_record(summary[0]),
                        "smaller": statistics_record(summary[1]),
                    },
                    "paired_difference": statistics_record(paired),
                    "replicates": replicate_records,
                },
            )
    return ReplicateLesson(
        cases=cases,
        replicate_seeds=replicate_seeds,
        replicates=tuple(replicates),
        outcomes=tuple(outcomes),
        summary=summary,
        paired_difference=paired,
    )


def _outcome(measure_before_trim: FloatArray) -> float | None:
    """Return the last sampled volume before trimming, or ``None`` without iterations.

    Parameters
    ----------
    measure_before_trim : FloatArray
        Measure before trimming of each iteration of one run.

    Returns
    -------
    float or None
        The last entry, or ``None`` (unavailable) for an empty series.
    """
    return float(measure_before_trim[-1]) if measure_before_trim.size else None


def _general(value: float | None, unavailable: str = "unavailable") -> str:
    """Return a number with four significant digits (``%.4g``), or a placeholder.

    Parameters
    ----------
    value : float or None
        Number to format.
    unavailable : str, default="unavailable"
        Text for ``None``.

    Returns
    -------
    str
        The formatted number, or ``unavailable`` for ``None``.
    """
    return unavailable if value is None else f"{value:.4g}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Tutorial 10 and record it below RESULTS in the current folder."
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder; only print the results"
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the smaller settings of FAST_FIRST_RUN instead of the full lesson",
    )
    arguments = parser.parse_args()
    settings: _FastFirstRun = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The runs keep the warning threshold, so this script configures no INFO logging.
    run(**settings, results_folder=None if arguments.no_save else "RESULTS")
