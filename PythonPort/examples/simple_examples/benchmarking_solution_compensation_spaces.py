"""Compare two compensation configurations across selected formula-based benchmarks.

Hold A-space variables fixed and optimize B-space variables to satisfy requirements for
each sampled
design.
ModeA reuses one closest evaluated candidate and permits an unlimited number of
optimizations.
ModeB reuses all closest evaluated candidates, includes unsuccessful designs, and
permits three
optimizations per sample.
Each repetition uses fresh evaluator configurations and the same Latin hypercube A-space
samples for
both modes.
Return and print counts of satisfied and violated designs.
It does not validate the results with a million-point B-space sample, and it writes no
figures or archives.

A Latin hypercube divides each coordinate range into equal strata and samples each
stratum once.
This spreads samples across each coordinate range while randomizing their combinations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.sampling import latin_hypercube_sample
from designopt.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition
from designopt.sso import CompensationEvaluator, MappingEvaluator

#: Benchmarks with separate fixed A-space and optimized B-space variables, selected for a
#: short example study with inexpensive model evaluations.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = (
    "Booth",
    "Branin",
    "McCormick",
    "ThreeHumpCamel",
    "StyblinskiTang-2",
    "Trid-2",
)


@dataclass(frozen=True, slots=True, eq=False)
class CompensationModeResult(ImmutableArrayRecord):
    """Store requirement counts for one compensation configuration.

    A-space contains fixed design choices. B-space contains the variables optimized to
    compensate
    for them.
    Divide satisfied-design count by total sample count to estimate this configuration's
    feasible
    fraction.

    Attributes
    ----------
    mode_name : str
        Configuration label (``"ModeA"`` or ``"ModeB"``).
    good_feasible_count : int
        Number of compensated designs that satisfied every requirement.
    bad_infeasible_count : int
        Number of compensated designs that violated at least one requirement.
    n_samples : int
        Total number of A-space samples evaluated across all runs.
    """

    mode_name: str
    good_feasible_count: int
    bad_infeasible_count: int
    n_samples: int

    @property
    def feasible_fraction(self) -> float:
        """Return the fraction of samples that compensated to feasibility.

        Returns
        -------
        float
            ``good_feasible_count / n_samples``, or ``nan`` if no samples ran.
        """

        return self.good_feasible_count / self.n_samples if self.n_samples else float("nan")


@dataclass(frozen=True, slots=True, eq=False)
class CompensationBenchmarkResult(ImmutableArrayRecord):
    """Store each compensation configuration's sampled counts for one benchmark.

    All configurations evaluate the same fixed-variable samples within a repetition,
    which supports
    a paired comparison.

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

    A-space variables remain fixed during each evaluation. The evaluator searches
    B-space values to
    compensate for them.
    ModeA uses one cached candidate and no optimization cap. ModeB uses the full cache
    and caps
    optimization attempts at three.
    The cache stores previously evaluated designs so nearby A-space inputs can reuse
    candidate B-space starts. These starts guide new searches; they are not certificates
    that the new A-space sample is feasible.

    Parameters
    ----------
    base_evaluator : MappingEvaluator
        Full-design evaluator wrapping the benchmark function and its limits.
    entry : BenchmarkDefinition
        Record in the stored benchmark list supplying the A/B-space partition and
        bounds.

    Returns
    -------
    dict[str, CompensationEvaluator]
        ``"ModeA"`` reuses a single closest-evaluated candidate with
        unbounded optimizations (one-candidate reuse); ``"ModeB"``
        pools every closest-evaluated candidate (including bad designs) but
        caps the number of optimizations per sample (reuse with a finite optimization
        limit).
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
            include_bad_in_closest=False,
            append_new_closest=True,
        ),
        "ModeB": CompensationEvaluator(
            base_evaluator=base_evaluator,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            maximum_closest_evaluated=None,
            maximum_optimizations=3,
            include_bad_in_closest=True,
            append_new_closest=True,
        ),
    }


def run_compensation_sweep(
    *,
    benchmark_keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    n_points_per_run: int = 20,
    n_runs: int = 2,
    seed: int = 13,
) -> tuple[CompensationBenchmarkResult, ...]:
    """Return feasibility counts for both compensation configurations on each requested
    benchmark.

    Draw one Latin hypercube A-space sample for each seeded (using a specified
    random-generator initial value) repetition and give it to both modes.
    Create fresh modes for every repetition so cached candidate state does not pass
    between
    repetitions.
    Finite sampled counts describe the configured runs and do not establish region-wide
    feasibility.

    Parameters
    ----------
    benchmark_keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list to sweep; each must appear in
        :data:`~designopt.point.benchmarks.BENCHMARK_REGISTRY`.
    n_points_per_run : int, default=20
        Number of Latin-hypercube A-space samples drawn per Monte Carlo run.
    n_runs : int, default=2
        Number of independent Monte Carlo runs per benchmark.
    seed : int, default=13
        Base seed; run ``i`` uses ``seed + i``.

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
    reproducible.
    """

    for name, count in (("n_runs", n_runs), ("n_points_per_run", n_points_per_run)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError(f"{name} must be a positive integer.")
    results: list[CompensationBenchmarkResult] = []
    for key in benchmark_keys:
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

        counters: dict[str, list[int]] = {}
        for run_index in range(n_runs):
            modes = _compensation_evaluator_modes(base_evaluator, entry)
            rng = np.random.default_rng(seed + run_index)
            a_samples = latin_hypercube_sample(a_space_box, n_points_per_run, rng=rng)
            for name, evaluator in modes.items():
                counters.setdefault(name, [0, 0, 0])
                evaluation = evaluator.evaluate(a_samples)
                feasible = np.all(evaluation.performance_deficit <= 0, axis=1)
                if evaluation.physical_feasibility_deficit.shape[1] > 0:
                    feasible &= np.all(evaluation.physical_feasibility_deficit <= 0, axis=1)
                counters[name][0] += int(np.sum(feasible))
                counters[name][1] += int(np.sum(~feasible))
                counters[name][2] += int(a_samples.shape[0])

        mode_results = tuple(
            CompensationModeResult(name, good, bad, total)
            for name, (good, bad, total) in counters.items()
        )
        results.append(CompensationBenchmarkResult(key, entry.display_name, mode_results))
    return tuple(results)


def print_compensation_summary(results: Sequence[CompensationBenchmarkResult]) -> None:
    """Print a per-benchmark, per-mode summary table.

    Parameters
    ----------
    results : sequence of CompensationBenchmarkResult
        Output of :func:`run_compensation_sweep`.
    """

    for result in results:
        print(f"\n{result.display_name} ({result.benchmark_key})")
        for mode in result.mode_results:
            print(
                f"  {mode.mode_name:>6s}: "
                f"{mode.good_feasible_count}/{mode.n_samples} feasible "
                f"({100.0 * mode.feasible_fraction:5.1f}%), "
                f"{mode.bad_infeasible_count} infeasible"
            )


if __name__ == "__main__":
    sweep_results = run_compensation_sweep()
    print_compensation_summary(sweep_results)
