"""Compare surrogate classification error under random sampling and active learning.

Fit Gaussian-process (GP) models to selected benchmarks as training sample counts
increase.
Random models use nested prefixes of one sample set. Active learning adds points
selected for
Gaussian misclassification acquisition.
Both policies start from paired seeded (using a specified random-generator initial
value) designs and use the same independent Monte Carlo test set.
Classify predicted means against the benchmark limits and record the disagreement
fraction.
The study compares Random GP and Bayesian-style
active
learning.
It does not cover top-down or support vector machine (SVM) active learning.
This example returns and prints curves without writing intermediate models, archives, or
convergence
plots.

A Gaussian process models unknown responses using covariance between observed and
queried designs.
Acquisition is a score used to select the next expensive evaluation. Monte Carlo
estimates use random samples.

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
    ActiveLearningResult,
    gaussian_misclassification_acquisition,
    train_active,
)
from designopt.surrogate.models import GaussianProcessSurrogate

#: Inexpensive single-output benchmarks selected for a short
#: example study.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = ("Booth", "Branin", "McCormick", "ThreeHumpCamel")

#: Cumulative training-set sizes at which the convergence curve is sampled.
DEFAULT_BUDGETS: tuple[int, ...] = (10, 15, 20, 30)


@dataclass(frozen=True, slots=True, eq=False)
class ConvergencePoint(ImmutableArrayRecord):
    """Store classification error at one cumulative training-sample count.

    The error fraction compares predicted-mean labels with benchmark labels on the
    independent Monte
    Carlo test set.

    Attributes
    ----------
    n_training_samples : int
        Cumulative number of training designs used to fit the surrogate.
    error_rate : float
        Fraction of Monte Carlo test points misclassified relative to the
        benchmark's desired-output limits.
    requested_training_samples : int, optional
        Requested checkpoint count. Absent means the request equals the observed count.
        Early stopping can leave fewer observed designs than requested designs.
    """

    n_training_samples: int
    error_rate: float
    requested_training_samples: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class BenchmarkSurrogateResult(ImmutableArrayRecord):
    """Store classification-error curves for random sampling and active learning on one
    benchmark.

    Both policies use the same independent test set. Requested counts select checkpoints.
    Observed counts show whether each policy reached those checkpoints.

    Attributes
    ----------
    benchmark_key : str
        Key in the stored benchmark list, for example ``"Booth"``.
    display_name : str
        Human-readable benchmark name.
    random_gp : tuple of ConvergencePoint
        Error rate as a function of training-set size for uniform random sampling.
    active_learning : tuple of ConvergencePoint
        Error rate as a function of training-set size for Gaussian-misclassification
        active learning.
    """

    benchmark_key: str
    display_name: str
    random_gp: tuple[ConvergencePoint, ...]
    active_learning: tuple[ConvergencePoint, ...]


def _classify(measure: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return whether every measure in each row lies within its inclusive limits.

    Combine lower and upper comparisons across output columns with logical AND.
    NumPy applies each limit vector to every measure row through broadcasting,
    which expands compatible length-one or missing array axes during arithmetic.
    The comparisons process the complete batch through vectorized array operations.

    Parameters
    ----------
    measure : ndarray of shape (n_samples, n_outputs)
        Sample-major response matrix.
    lower, upper : ndarray of shape (n_outputs,)
        Inclusive response limits shared by all rows.

    Returns
    -------
    ndarray of shape (n_samples,)
        Boolean labels. A row is accepted only when every response lies within its limits.
    """

    return np.all((measure >= lower) & (measure <= upper), axis=1)


def _error_rate(
    model: GaussianProcessSurrogate,
    test_points: np.ndarray,
    test_labels: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Return the fraction of test labels that disagree with the surrogate's predicted-mean
    labels.

    Predict each test measure, classify it against the limits, and average Boolean
    disagreements.

    Parameters
    ----------
    model : GaussianProcessSurrogate
        Fitted response model for the benchmark.
    test_points : ndarray of shape (n_test_samples, n_variables)
        Independent validation designs.
    test_labels : ndarray of shape (n_test_samples,)
        Reference Boolean labels from the benchmark's exact responses.
    lower, upper : ndarray of shape (n_outputs,)
        Inclusive limits used for both reference and predicted-mean classification.

    Returns
    -------
    float
        Fraction of validation rows with different predicted and reference labels.
        This sampled fraction describes this test set, not a region-wide error certificate.
    """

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
    """Return classification errors for nested prefixes of one random training sample set.

    Evaluate the largest requested sample set once. Fit a Gaussian-process (GP) model to
    each
    requested prefix.
    Retaining earlier samples reduces unrelated changes between training counts within
    this run.

    A prefix contains the first requested number of rows from the largest training set.

    Parameters
    ----------
    function : callable
        Exact benchmark mapping accepting one design per row and returning response rows.
    lower_bounds, upper_bounds : ndarray of shape (n_variables,)
        Finite coordinate bounds for uniform training samples.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Inclusive benchmark response limits.
    budgets : sequence of int
        Validated positive cumulative training counts.
    test_points : ndarray of shape (n_test_samples, n_variables)
        Independent validation rows shared across checkpoints and policies.
    test_labels : ndarray of shape (n_test_samples,)
        Exact reference labels for those validation rows.
    rng : numpy.random.Generator
        Generator advanced by the uniform training sample draw.

    Returns
    -------
    tuple of ConvergencePoint
        One predicted-mean misclassification fraction per requested training count.

    Notes
    -----
    All checkpoints use prefixes of one training sample set. Earlier observations stay in
    later fits, while the validation inputs remain fixed. This isolates the effect of adding
    training observations within this run.
    """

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
    training_function: Callable[..., ActiveLearningResult],
) -> tuple[ConvergencePoint, ...]:
    """Return classification errors along one active-learning sample sequence.

    Start with the smallest requested random design and acquire points up to the largest
    budget.
    Fit a Gaussian-process model to each requested prefix and evaluate it on the same
    test set.

    A Gaussian process models unknown responses through covariance between designs.
    The budget is the maximum cumulative number of training designs.

    Parameters
    ----------
    function : callable
        Exact benchmark mapping accepting sample-major design rows.
    lower_bounds, upper_bounds : ndarray of shape (n_variables,)
        Finite coordinate bounds for initial samples and acquired designs.
    lower_limits, upper_limits : ndarray of shape (n_outputs,)
        Inclusive benchmark response limits.
    budgets : sequence of int
        Validated positive cumulative training counts.
    test_points : ndarray of shape (n_test_samples, n_variables)
        Independent validation rows shared by all checkpoints.
    test_labels : ndarray of shape (n_test_samples,)
        Exact reference labels for those rows.
    rng : numpy.random.Generator
        Generator advanced by initialization and passed to the active learner.
    training_function : callable
        Active learner with the train_active interface. Its result retains observed design rows.

    Returns
    -------
    tuple of ConvergencePoint
        Misclassification fractions with observed and requested training counts separately.
        An early stop reuses only observations actually returned by the learner.

    Raises
    ------
    ValueError
        If the learner returns no fitted model or no observations.

    Notes
    -----
    Gaussian misclassification acquisition favors designs with uncertain requirement labels.
    Each checkpoint refits on the available prefix of the same acquired sequence. Requested
    counts cannot replace missing observations after an early stop.
    """

    n_initial = min(budgets)
    initial_design = rng.uniform(lower_bounds, upper_bounds, size=(n_initial, lower_bounds.size))
    max_budget = max(budgets)
    result = training_function(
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
    if result.model is None or len(result.design_samples) == 0:
        raise ValueError(f"active learning model unavailable: {result.stop_reason}")

    points: list[ConvergencePoint] = []
    for budget in budgets:
        observed = min(budget, len(result.design_samples))
        x = result.design_samples[:observed]
        y = result.measures[:observed]
        model = GaussianProcessSurrogate().fit(x, y)
        error = _error_rate(model, test_points, test_labels, lower_limits, upper_limits)
        points.append(ConvergencePoint(observed, error, budget))
    return tuple(points)


def run_surrogate_sweep(
    *,
    benchmark_keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    n_test_samples: int = 2_000,
    seed: int = 13,
    active_learning_function: Callable[..., ActiveLearningResult] = train_active,
) -> tuple[BenchmarkSurrogateResult, ...]:
    """Return random-sampling and active-learning error curves for each benchmark.

    Sort distinct positive training budgets. Use a common independent test set for both
    policies.
    Give both training generators seed+1 so they start from paired designs.
    A single seeded (using a specified random-generator initial value) curve illustrates
    one run. Repeat across seeds to estimate comparison
    uncertainty.

    Parameters
    ----------
    benchmark_keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list to sweep; each must have a single
        desired-output limit.
    budgets : sequence of int, default=DEFAULT_BUDGETS
        Distinct positive cumulative training-set sizes for the error curve.
        The implementation sorts them before evaluation.
    n_test_samples : int, default=2000
        Monte Carlo test-set size used to estimate the misclassification
        error rate (the small default limits example work).
    seed : int, default=13
        Base random seed.
    active_learning_function : callable, default=train_active
        Active learner with the train_active interface. An unavailable model stops the
        study with its termination reason. Early stopping records actual observations
        separately from requested training counts.

    Returns
    -------
    tuple of BenchmarkSurrogateResult
        One result per requested benchmark, in the given order.

    Raises
    ------
    ValueError
        If budgets are not distinct positive integers, the test count is invalid, the benchmark
        has multiple output limits, or active learning returns no model or observations.
    KeyError
        If a requested benchmark key is unavailable.

    Notes
    -----
    A budget is a cumulative training-design count. Monte Carlo error estimates use
    random validation designs.
    A seed sets the initial random-generator state for reproducible design selection.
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
            training_function=active_learning_function,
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
        print(
            f"  {'Requested':>10s}  {'Random rows':>11s}  {'Active rows':>11s}"
            f"  {'Random GP':>12s}  {'Active AL':>12s}"
        )
        for random_point, active_point in zip(
            result.random_gp, result.active_learning, strict=True
        ):
            requested = active_point.requested_training_samples
            if requested is None:
                requested = active_point.n_training_samples
            print(
                f"  {requested:>10d}"
                f"  {random_point.n_training_samples:>11d}"
                f"  {active_point.n_training_samples:>11d}"
                f"  {random_point.error_rate:>11.3f}"
                f"  {active_point.error_rate:>12.3f}"
            )


if __name__ == "__main__":
    sweep_results = run_surrogate_sweep()
    print_surrogate_summary(sweep_results)
