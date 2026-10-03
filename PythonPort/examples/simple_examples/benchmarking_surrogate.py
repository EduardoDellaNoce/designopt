"""Compare random vs. active-learning surrogate convergence across benchmarks.

For a selection of benchmarks from
:data:`designopt.point.benchmarks.BENCHMARK_REGISTRY`, a Gaussian-process
surrogate is trained under two sampling policies -- uniform random sampling
and Gaussian-misclassification active learning
(:func:`designopt.surrogate.active_learning.train_active`) -- and the
misclassification error rate against the benchmark's desired-output limits is
tracked as the training budget grows, estimated against a large Monte Carlo
test set (:func:`designopt.surrogate.metrics` machinery).

This example keeps the comparative convergence sweep of Random GP and Bayesian-style
active learning. It does not run top-down or support vector machine (SVM) active
learning, and it writes no intermediate-model archives or convergence plots.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord, as_float_array
from designopt.point.benchmarks import BENCHMARK_REGISTRY
from designopt.surrogate.active_learning import (
    gaussian_misclassification_acquisition,
    train_active,
)
from designopt.surrogate.models import GaussianProcessSurrogate

#: Cheap, single-output benchmarks chosen so the sweep finishes quickly as a
#: library example.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = ("Booth", "Branin", "McCormick", "ThreeHumpCamel")

#: Cumulative training-set sizes at which the convergence curve is sampled.
DEFAULT_BUDGETS: tuple[int, ...] = (10, 15, 20, 30)


@dataclass(frozen=True, slots=True, eq=False)
class ConvergencePoint(ImmutableArrayRecord):
    """One (budget, error rate) sample of a convergence curve.

    Attributes
    ----------
    n_training_samples : int
        Cumulative number of training designs used to fit the surrogate.
    error_rate : float
        Fraction of Monte Carlo test points misclassified relative to the
        benchmark's desired-output limits.
    """

    n_training_samples: int
    error_rate: float


@dataclass(frozen=True, slots=True, eq=False)
class BenchmarkSurrogateResult(ImmutableArrayRecord):
    """Convergence curves for one benchmark across both sampling policies.

    Attributes
    ----------
    benchmark_key : str
        Registry key, e.g. ``"Booth"``.
    display_name : str
        Human-readable benchmark name.
    random_gp : tuple of ConvergencePoint
        Error rate vs. training-set size for uniform random sampling.
    active_learning : tuple of ConvergencePoint
        Error rate vs. training-set size for Gaussian-misclassification
        active learning.
    """

    benchmark_key: str
    display_name: str
    random_gp: tuple[ConvergencePoint, ...]
    active_learning: tuple[ConvergencePoint, ...]


def _classify(measure: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return a Boolean feasibility label for each row of ``measure``."""

    return np.all((measure >= lower) & (measure <= upper), axis=1)


def _error_rate(
    model: GaussianProcessSurrogate,
    test_points: np.ndarray,
    test_labels: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of ``test_points`` whose predicted mean label disagrees."""

    predicted_mean = model.predict(test_points).mean
    predicted_labels = _classify(predicted_mean, lower, upper)
    return float(np.mean(predicted_labels != test_labels))


def _random_gp_curve(
    *,
    function: Callable[[np.ndarray], np.ndarray],
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    budgets: Sequence[int],
    test_points: np.ndarray,
    test_labels: np.ndarray,
    rng: np.random.Generator,
) -> tuple[ConvergencePoint, ...]:
    """Fit nested prefixes of one random design at the requested budgets."""

    points: list[ConvergencePoint] = []
    all_x = rng.uniform(lower_bounds, upper_bounds, size=(max(budgets), lower_bounds.size))
    all_y = as_float_array(function(all_x), name="benchmark output")
    for budget in budgets:
        x = all_x[:budget]
        y = all_y[:budget]
        if y.ndim == 1:
            y = y[:, None]
        model = GaussianProcessSurrogate().fit(x, y)
        error = _error_rate(model, test_points, test_labels, lower_limits, upper_limits)
        points.append(ConvergencePoint(budget, error))
    return tuple(points)


def _active_learning_curve(
    *,
    function: Callable[[np.ndarray], np.ndarray],
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    budgets: Sequence[int],
    test_points: np.ndarray,
    test_labels: np.ndarray,
    rng: np.random.Generator,
) -> tuple[ConvergencePoint, ...]:
    """Run one active-learning trace and evaluate it at every requested budget."""

    n_initial = min(budgets)
    initial_design = rng.uniform(lower_bounds, upper_bounds, size=(n_initial, lower_bounds.size))
    max_budget = max(budgets)
    result = train_active(
        lambda **_options: GaussianProcessSurrogate(),
        function,
        initial_design,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        iterations=max_budget - n_initial,
        acquisition_function=gaussian_misclassification_acquisition,
        rng=rng,
    )

    points: list[ConvergencePoint] = []
    for budget in budgets:
        x = result.design_samples[:budget]
        y = result.measures[:budget]
        model = GaussianProcessSurrogate().fit(x, y)
        error = _error_rate(model, test_points, test_labels, lower_limits, upper_limits)
        points.append(ConvergencePoint(budget, error))
    return tuple(points)


def run_surrogate_sweep(
    *,
    benchmark_keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    n_test_samples: int = 2_000,
    seed: int = 13,
) -> tuple[BenchmarkSurrogateResult, ...]:
    """Sweep Random-GP vs. active-learning surrogate convergence.

    Parameters
    ----------
    benchmark_keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Registry keys to sweep; each must have a single desired-output limit.
    budgets : sequence of int, default=DEFAULT_BUDGETS
        Increasing cumulative training-set sizes at which to sample the
        convergence curve.
    n_test_samples : int, default=2000
        Monte Carlo test-set size used to estimate the misclassification
        error rate (the small default keeps the example fast).
    seed : int, default=13
        Base random seed.

    Returns
    -------
    tuple of BenchmarkSurrogateResult
        One result per requested benchmark, in the given order.
    """

    if (
        isinstance(n_test_samples, bool)
        or not isinstance(n_test_samples, (int, np.integer))
        or n_test_samples < 1
    ):
        raise ValueError("n_test_samples must be a positive integer.")
    if (
        not budgets
        or any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1
            for value in budgets
        )
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError("budgets must be nonempty distinct positive integers.")
    ordered_budgets = tuple(sorted(budgets))
    results: list[BenchmarkSurrogateResult] = []
    for key in benchmark_keys:
        entry = BENCHMARK_REGISTRY[key]
        lower_bounds = entry.design_space_lower_bound
        upper_bounds = entry.design_space_upper_bound
        lower_limits = entry.desired_output_lower_limit
        upper_limits = entry.desired_output_upper_limit
        if lower_limits.shape != (1,):
            raise ValueError(f"benchmark {key!r} must have exactly one desired-output limit")

        rng = np.random.default_rng(seed)
        test_points = rng.uniform(
            lower_bounds, upper_bounds, size=(n_test_samples, lower_bounds.size)
        )
        test_measure = as_float_array(entry.function(test_points), name="benchmark output")
        if test_measure.ndim == 1:
            test_measure = test_measure[:, None]
        test_labels = _classify(test_measure, lower_limits, upper_limits)

        random_curve = _random_gp_curve(
            function=entry.function,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            lower_limits=lower_limits,
            upper_limits=upper_limits,
            budgets=ordered_budgets,
            test_points=test_points,
            test_labels=test_labels,
            rng=np.random.default_rng(seed + 1),
        )
        active_curve = _active_learning_curve(
            function=entry.function,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            lower_limits=lower_limits,
            upper_limits=upper_limits,
            budgets=ordered_budgets,
            test_points=test_points,
            test_labels=test_labels,
            rng=np.random.default_rng(seed + 1),
        )
        results.append(
            BenchmarkSurrogateResult(key, entry.display_name, random_curve, active_curve)
        )
    return tuple(results)


def print_surrogate_summary(results: Sequence[BenchmarkSurrogateResult]) -> None:
    """Print a per-benchmark convergence table.

    Parameters
    ----------
    results : sequence of BenchmarkSurrogateResult
        Output of :func:`run_surrogate_sweep`.
    """

    for result in results:
        print(f"\n{result.display_name} ({result.benchmark_key})")
        print(f"  {'n samples':>10s}  {'Random GP':>12s}  {'Active AL':>12s}")
        for random_point, active_point in zip(
            result.random_gp, result.active_learning, strict=True
        ):
            assert random_point.n_training_samples == active_point.n_training_samples
            print(
                f"  {random_point.n_training_samples:>10d}"
                f"  {random_point.error_rate:>11.3f}"
                f"  {active_point.error_rate:>12.3f}"
            )


if __name__ == "__main__":
    sweep_results = run_surrogate_sweep()
    print_surrogate_summary(sweep_results)
