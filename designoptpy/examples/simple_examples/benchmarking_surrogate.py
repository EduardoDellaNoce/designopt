# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare surrogate classification error under random sampling and active learning.

The study fits Gaussian-process (GP) models to selected benchmarks as training sample counts
increase.
Random models use nested prefixes of one sample set.
Active learning adds points selected by the Gaussian straddle heuristic.
Both policies start from the same initial designs and use the same independent Monte Carlo
test set. A seed, the initial value of a random generator, makes these designs repeatable.
The study classifies predicted means against the benchmark limits and records the
disagreement fraction. It covers random GP sampling and Bayesian-style active learning. This
example returns and prints curves. It writes no intermediate models and draws no figure.

A call without options runs the full study: the benchmarks of
:data:`DEFAULT_BENCHMARK_KEYS`, the checkpoints of :data:`DEFAULT_BUDGETS`, 100,000 test
designs, and GP fits that select their kernel and basis. This run is long. A fast first run
with the small settings of :data:`FAST_FIRST_RUN` is short::

    from examples.simple_examples.benchmarking_surrogate import (
        FAST_FIRST_RUN,
        run_surrogate_sweep,
    )

    run_surrogate_sweep(**FAST_FIRST_RUN)

A call, and also direct execution, prints the summary table of :func:`print_surrogate_summary`.
It records this console output in a new
``RESULTS/benchmarking_surrogate_run_surrogate_sweep/<timestamp>`` folder below the current
folder. ``results_folder=None``, or the script option ``--no-save``, writes no file. Direct
execution runs the full study and also prints progress lines.
``python benchmarking_surrogate.py --fast-first-run`` runs the small study.

GP fitting policy and its tradeoff. By default every GP is a default
``GaussianProcessSurrogate``. It compares 20 kernel and basis pairs by five-fold
cross-validation, about 100 extra fits per output in every fit and active-learning update,
and then fits the length scales, signal standard deviation, and noise of the selected pair by
marginal likelihood. ``fast_model_fitting=True`` skips the selection and fits one fixed family,
a squared-exponential kernel with a constant mean basis. That is faster but can be less
accurate, and it can change the acquisition. Both kernels fit one length scale per coordinate.

A Gaussian process models unknown responses using covariance between observed and queried designs.
Acquisition is a score used to select the next expensive evaluation. Monte Carlo
estimates use random samples.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, TypedDict

import numpy as np

from designoptpy.core.arrays import ImmutableArrayRecord, as_float_array
from designoptpy.core.io import RunArchive
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition
from designoptpy.surrogate.active_learning import (
    ActiveLearningIteration,
    ActiveLearningResult,
    gaussian_straddle_acquisition,
    train_active,
)
from designoptpy.surrogate.gaussian_process import GaussianProcessSurrogate

#: Inexpensive two-variable, single-output benchmarks of the study.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = ("Booth", "Branin", "McCormick", "ThreeHumpCamel")

#: Cumulative training-set sizes at which the convergence curve is sampled.
DEFAULT_BUDGETS: tuple[int, ...] = (10, 15, 20, 25, 30)


class SurrogateSweepSettings(TypedDict, total=False):
    """Name the study settings that a fast first run replaces.

    Each key is a keyword of :func:`run_surrogate_sweep`, with the same meaning and type.
    A typed dictionary declares the value type of each key, so ``**settings`` passes
    type-checked keywords.
    """

    benchmark_keys: Sequence[str]
    budgets: Sequence[int]
    n_test_samples: int
    fast_model_fitting: bool


#: Small settings of a fast first run: the four default benchmarks, four checkpoints up to
#: 30 rows, 2,000 test designs, and the fixed GP family. These were the former defaults.
#: Fewer rows and test designs give less precise curves.
FAST_FIRST_RUN: Final[SurrogateSweepSettings] = {
    "benchmark_keys": DEFAULT_BENCHMARK_KEYS,
    "budgets": (10, 15, 20, 30),
    "n_test_samples": 2_000,
    "fast_model_fitting": True,
}


def _study_gaussian_process(fast_model_fitting: bool) -> GaussianProcessSurrogate:
    """Return a new unfitted GP of this study under the selected fitting policy.

    Parameters
    ----------
    fast_model_fitting : bool
        False returns a default ``GaussianProcessSurrogate``, which selects its kernel and
        basis by cross-validation. True returns one fixed family without selection.

    Returns
    -------
    GaussianProcessSurrogate
        Unfitted model. With ``fast_model_fitting=True`` it has a squared-exponential kernel
        and a constant basis. Both policies fit the continuous settings by marginal
        likelihood.

    Notes
    -----
    The module docstring describes the cost and quality tradeoff of the two policies. Both
    fits are deterministic for the same rows: the selection uses modulo folds, and the
    likelihood starts use a fixed seed.
    """
    if not fast_model_fitting:
        return GaussianProcessSurrogate()
    return GaussianProcessSurrogate(
        kernel="squared_exponential",
        basis="constant",
        kernel_candidates=None,
        basis_candidates=None,
    )


@dataclass(frozen=True, slots=True, eq=False)
class ConvergencePoint(ImmutableArrayRecord):
    """Store classification error at one cumulative training-sample count.

    The error fraction compares predicted-mean labels with
    benchmark labels on the independent Monte Carlo test set.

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
    """Store classification-error curves of random sampling and active learning for a benchmark.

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
        Error rate as a function of training-set size for Gaussian-straddle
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
    """Return the fraction of test labels that disagree with the surrogate's labels.

    The surrogate labels come from its predicted means.

    The function predicts each test measure, classifies it against the limits, and averages
    Boolean disagreements.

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


@dataclass(frozen=True, slots=True)
class _CurveOptions:
    """Share one benchmark definition and checkpoint schedule between both sampling policies.

    benchmark owns the exact response, design bounds, and inclusive requirement limits.
    budgets contains validated cumulative training counts in increasing order.
    fast_model_fitting selects the GP fitting policy of :func:`_study_gaussian_process`.
    Sharing this record keeps paired policies on the same scientific problem, schedule, and
    model family.
    """

    benchmark: BenchmarkDefinition
    budgets: tuple[int, ...]
    fast_model_fitting: bool


def _random_gp_curve(
    *,
    options: _CurveOptions,
    test_points: np.ndarray,
    test_labels: np.ndarray,
    rng: np.random.Generator,
    progress: Callable[[str, int], None] | None = None,
) -> tuple[ConvergencePoint, ...]:
    """Return classification errors for nested prefixes of one random training sample set.

    The function evaluates the largest requested sample set once. It fits a Gaussian-process
    (GP) model to each requested prefix. Retaining earlier observations reduces unrelated
    sampling changes.
    A prefix contains the first requested number of rows from the largest training set.

    Parameters
    ----------
    options : _CurveOptions
        Shared benchmark callback, design bounds, response limits, and checkpoint counts.
    test_points : ndarray of shape (n_test_samples, n_variables)
        Independent validation rows shared across checkpoints and policies.
    test_labels : ndarray of shape (n_test_samples,)
        Exact reference labels for those validation rows.
    rng : numpy.random.Generator
        Generator advanced by the uniform training sample draw.
    progress : callable, optional
        Receive ``("random-fit", requested_rows)`` before each fit. Omitted is quiet.

    Returns
    -------
    tuple of ConvergencePoint
        One predicted-mean misclassification fraction per requested training count.

    Notes
    -----
    Earlier observations stay in later fits while validation inputs remain fixed.
    This isolates the effect of adding training observations within this run.
    A Gaussian process models unknown responses through covariance between designs.
    """
    entry = options.benchmark
    points: list[ConvergencePoint] = []
    all_x = rng.uniform(
        entry.design_space_lower_bound,
        entry.design_space_upper_bound,
        size=(max(options.budgets), entry.design_space_lower_bound.size),
    )
    all_y = as_float_array(entry.function(all_x), name="benchmark output")
    for budget in options.budgets:
        if progress is not None:
            progress("random-fit", budget)
        x = all_x[:budget]
        y = all_y[:budget]
        if y.ndim == 1:
            y = y[:, None]
        model = _study_gaussian_process(options.fast_model_fitting).fit(x, y)
        error = _error_rate(
            model,
            test_points,
            test_labels,
            entry.desired_output_lower_limit,
            entry.desired_output_upper_limit,
        )
        points.append(ConvergencePoint(budget, error))
    return tuple(points)


def _active_learning_curve(
    *,
    options: _CurveOptions,
    test_points: np.ndarray,
    test_labels: np.ndarray,
    rng: np.random.Generator,
    training_function: Callable[..., ActiveLearningResult],
    progress: Callable[[str, int], None] | None = None,
) -> tuple[ConvergencePoint, ...]:
    """Return classification errors along one active-learning sample sequence.

    The sequence starts with the smallest requested random design and acquires points up to the
    largest budget. The function fits a Gaussian-process (GP) model to each available prefix
    and evaluates the same test set.
    Acquisition is a score used to choose the next expensive evaluation.

    Parameters
    ----------
    options : _CurveOptions
        Shared benchmark callback, design bounds, response limits, and checkpoint counts.
    test_points : ndarray of shape (n_test_samples, n_variables)
        Independent validation rows shared by all checkpoints.
    test_labels : ndarray of shape (n_test_samples,)
        Exact reference labels for those rows.
    rng : numpy.random.Generator
        Generator advanced by initialization and passed to the active learner.
    training_function : callable
        Active learner with the train_active interface, including its optional trace_sink.
        Its result retains actual observed design rows.
    progress : callable, optional
        Receive ``(stage, count)`` during work. active-learning starts the requested final count;
        active-round reports completed acquisition rounds; active-fit starts a checkpoint (the
        reuse of the learner's model of these rows, or a new fit). Omitted is quiet and adds no
        trace callback to the learner.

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
    A Gaussian process models unknown responses through covariance between designs.
    The acquisition uses the trainer's unchanged zero exploration factor: signed limit margins
    rank predicted means nearest the requirement boundary. It does not maximize deviation alone.
    The learner runs once, without a restart between checkpoints. The learner fits a new model
    of the study factory after each acquired row, and this function keeps those models. Each
    checkpoint uses the kept model whose training designs and measures both equal the available
    prefix of the acquired sequence. It fits a new model only when no kept model matches, for
    example when an injected learner does not use the factory. The fit is deterministic for the
    same rows, so the reused model equals a new fit, and the error rates do not change. This
    reuse is memoization: a stored result replaces a repeated deterministic computation. After
    an early stop, several budgets share one observed count; the function computes the error
    rate of that count once. Requested counts cannot replace missing observations after an early
    stop.
    """
    entry = options.benchmark
    n_initial = min(options.budgets)
    initial_design = rng.uniform(
        entry.design_space_lower_bound,
        entry.design_space_upper_bound,
        size=(n_initial, entry.design_space_lower_bound.size),
    )
    max_budget = max(options.budgets)
    training_options: dict[str, Callable[[ActiveLearningIteration], None]] = {}
    if progress is not None:
        progress("active-learning", max_budget)
        completed_rounds = 0

        def report_round(_record: ActiveLearningIteration) -> None:
            """Count completed acquisition rounds while the learner is still running.

            Parameters
            ----------
            _record : ActiveLearningIteration
                Completed active-learning iteration accepted by the callback contract but otherwise
                unused.

            Returns
            -------
            None
                No return value.
            """
            nonlocal completed_rounds
            completed_rounds += 1
            progress("active-round", completed_rounds)

        training_options["trace_sink"] = report_round

    # Every model that the learner creates; the checkpoints reuse the fitted ones.
    learner_models: list[GaussianProcessSurrogate] = []

    def study_factory(**_options: object) -> GaussianProcessSurrogate:
        """Return a fresh unfitted Gaussian process under the study's fitting policy.

        Parameters
        ----------
        **_options : object
            Unused learner-supplied factory options. The model factory protocol of the
            learner declares them; this adapter ignores them.

        Returns
        -------
        GaussianProcessSurrogate
            A fresh unfitted Gaussian process from :func:`_study_gaussian_process`. It is also
            appended to the kept models of the checkpoints.

        Notes
        -----
        Ignoring factory options preserves this study's explicit model-family policy.
        """
        model = _study_gaussian_process(options.fast_model_fitting)
        learner_models.append(model)
        return model

    result = training_function(
        study_factory,
        entry.function,
        initial_design,
        lower_bounds=entry.design_space_lower_bound,
        upper_bounds=entry.design_space_upper_bound,
        lower_limits=entry.desired_output_lower_limit,
        upper_limits=entry.desired_output_upper_limit,
        iterations=max_budget - n_initial,
        acquisition_function=gaussian_straddle_acquisition,
        rng=rng,
        **training_options,
    )
    if result.model is None or len(result.design_samples) == 0:
        raise ValueError(f"active learning model unavailable: {result.stop_reason}")

    points: list[ConvergencePoint] = []
    errors: dict[int, float] = {}
    for budget in options.budgets:
        if progress is not None:
            progress("active-fit", budget)
        observed = min(budget, len(result.design_samples))
        if observed not in errors:
            x = result.design_samples[:observed]
            y = result.measures[:observed]
            # Reuse the learner's model of exactly these rows; fit one only when none matches.
            model = next(
                (
                    kept
                    for kept in learner_models
                    if kept.design_samples is not None
                    and kept.measures is not None
                    and np.array_equal(kept.design_samples, x)
                    and np.array_equal(kept.measures, y)
                ),
                None,
            )
            if model is None:
                model = _study_gaussian_process(options.fast_model_fitting).fit(x, y)
            errors[observed] = _error_rate(
                model,
                test_points,
                test_labels,
                entry.desired_output_lower_limit,
                entry.desired_output_upper_limit,
            )
        points.append(ConvergencePoint(observed, errors[observed], budget))
    return tuple(points)


def run_surrogate_sweep(
    *,
    benchmark_keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    n_test_samples: int = 100_000,
    fast_model_fitting: bool = False,
    seed: int = 13,
    active_learning_function: Callable[..., ActiveLearningResult] = train_active,
    progress: Callable[[str, str, int], None] | None = None,
    results_folder: str | Path | None = "RESULTS",
    executor: Executor | None = None,
) -> tuple[BenchmarkSurrogateResult, ...]:
    """Print and return random-sampling and active-learning error curves for each benchmark.

    The function sorts distinct positive training budgets. Both policies use a common
    independent test set. Both training generators use the seed ``seed + 1``, so they start from
    paired designs.
    A seed is the initial value of a random generator. One curve shows the run of one seed.
    Repeat across seeds to estimate the uncertainty of the comparison.

    The defaults run the full study, which is long. ``run_surrogate_sweep(**FAST_FIRST_RUN)``
    runs a short study with the small settings of :data:`FAST_FIRST_RUN`.
    At the end, the function prints the summary table of :func:`print_surrogate_summary`.

    Parameters
    ----------
    benchmark_keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list to sweep; each must have a single desired-output limit.
    budgets : sequence of int, default=DEFAULT_BUDGETS
        Distinct positive cumulative training-set sizes for the error curve.
        The implementation sorts them before evaluation.
    n_test_samples : int, default=100000
        Monte Carlo test-set size used to estimate the misclassification error rate. An
        estimated error fraction ``p`` from ``N`` independent test designs has the standard
        error ``sqrt(p * (1 - p) / N)``. Near ``p = 0.05`` this is about 0.0007 for the
        default and about 0.005 for 2,000 designs. The default therefore resolves error
        changes of a few thousandths between checkpoints. Prediction work grows linearly
        with ``N``.
    fast_model_fitting : bool, default=False
        GP fitting policy of every fit in both curves. False selects the kernel and basis of
        each fit by cross-validation. True fits one fixed squared-exponential kernel with a
        constant basis. True is faster but can be less accurate, and it can change the
        designs that active learning selects.
    seed : int, default=13
        Base random seed.
    active_learning_function : callable, default=train_active
        Active learner with the train_active interface. An unavailable model stops the
        study with its termination reason. Early stopping records actual observations
        separately from requested training counts.
    progress : callable, optional
        Receive ``(benchmark_key, stage, count)`` synchronously while work occurs.
        random-fit and active-fit start requested checkpoints; active-learning starts the
        requested acquisition target in rows; active-round reports completed acquisition rounds.
        Omitted reports no progress. Callback exceptions stop the study. With an
        ``executor``, each task records its reports, and this process passes them to the
        callback when the result of the benchmark arrives, in benchmark order.
    executor : concurrent.futures.Executor, optional
        Runs the benchmarks as independent tasks, one per benchmark. ``None`` (default) runs
        them one after another in this process. Each task builds its own test set and
        generators from ``seed``, and the Gaussian process fit is deterministic for equal
        rows, so the curves do not depend on the executor. The fits are many small
        Python-level calls that hold the interpreter lock, so a
        :class:`~concurrent.futures.ProcessPoolExecutor` is the useful choice; it needs a
        picklable ``active_learning_function``, such as the default. The total work does not
        fall. A recorded run keeps only the console of this process.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/benchmarking_surrogate_run_surrogate_sweep/
        <timestamp>`` run folder. A relative path starts at the current folder. The run folder
        receives ``Console Output.txt``, a copy of the console output of the call, with the
        summary table. None writes no file.

    Returns
    -------
    tuple of BenchmarkSurrogateResult
        One result per requested benchmark, in the given order.

    Raises
    ------
    ValueError
        If budgets are not distinct positive integers, or the test count is invalid. Also if
        ``fast_model_fitting`` is not Boolean, the benchmark has multiple output limits, or
        active learning returns no model or observations.
    KeyError
        If a requested benchmark key is unavailable.

    Notes
    -----
    A budget is a cumulative training-design count. Monte Carlo error estimates use
    random validation designs.
    A seed sets the initial random-generator state for reproducible design selection.
    The checks of the request run before the run folder is created, so an invalid request
    writes no file. Only the check of the learner result runs later.
    """
    if (
        isinstance(n_test_samples, bool)
        or not isinstance(n_test_samples, (int, np.integer))
        or n_test_samples < 1
    ):
        raise ValueError("n_test_samples must be a positive integer.")
    if not isinstance(fast_model_fitting, bool):
        raise ValueError("fast_model_fitting must be True or False.")
    if (
        not budgets
        or any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1
            for value in budgets
        )
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError("budgets must be nonempty distinct positive integers.")
    # Check every benchmark first, so an invalid key raises before the run folder exists and
    # before any work starts.
    for key in benchmark_keys:
        _single_limit_benchmark(key)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "benchmarking_surrogate_run_surrogate_sweep", results_folder=Path(results_folder)
        )
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        ordered_budgets = tuple(sorted(budgets))
        settings = (ordered_budgets, n_test_samples, fast_model_fitting, seed)
        results: list[BenchmarkSurrogateResult] = []
        if executor is None:
            for key in benchmark_keys:
                results.append(
                    _benchmark_curves(
                        key,
                        *settings,
                        active_learning_function,
                        None if progress is None else partial(progress, key),
                    )
                )
        else:
            futures = [
                executor.submit(
                    _recorded_benchmark_curves,
                    key,
                    *settings,
                    active_learning_function,
                    progress is not None,
                )
                for key in benchmark_keys
            ]
            for key, future in zip(benchmark_keys, futures, strict=True):
                result, reports = future.result()
                if progress is not None:
                    for stage, count in reports:
                        progress(key, stage, count)
                results.append(result)
        print_surrogate_summary(results)
    return tuple(results)


def _single_limit_benchmark(key: str) -> BenchmarkDefinition:
    """Return a stored benchmark that has exactly one desired-output limit.

    Parameters
    ----------
    key : str
        Benchmark key in :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.

    Returns
    -------
    BenchmarkDefinition
        The stored benchmark.

    Raises
    ------
    KeyError
        If the key is unavailable.
    ValueError
        If the benchmark has more than one desired-output limit.
    """
    entry = BENCHMARK_REGISTRY[key]
    if entry.desired_output_lower_limit.shape != (1,):
        raise ValueError(f"benchmark {key!r} must have exactly one desired-output limit")
    return entry


def _benchmark_curves(
    key: str,
    budgets: tuple[int, ...],
    n_test_samples: int,
    fast_model_fitting: bool,
    seed: int,
    active_learning_function: Callable[..., ActiveLearningResult],
    progress: Callable[[str, int], None] | None,
) -> BenchmarkSurrogateResult:
    """Build the test set of one benchmark and run both curves (one unit of the sweep).

    Parameters
    ----------
    key : str
        Benchmark key with one desired-output limit.
    budgets : tuple of int
        Sorted distinct positive training budgets.
    n_test_samples : int
        Positive test-set size.
    fast_model_fitting : bool
        Gaussian-process fitting policy (see :func:`run_surrogate_sweep`).
    seed : int
        Base seed: the test set draws from ``seed``, and both curves start from ``seed + 1``.
    active_learning_function : callable
        Active learner with the ``train_active`` interface.
    progress : callable, optional
        Receives ``(stage, count)`` while the curves run.

    Returns
    -------
    BenchmarkSurrogateResult
        Random-sampling and active-learning curves of the benchmark.

    Raises
    ------
    KeyError, ValueError
        As in :func:`run_surrogate_sweep`.

    Notes
    -----
    The unit builds all its generators from ``seed``, so no state passes between benchmarks.
    """
    entry = _single_limit_benchmark(key)
    lower_bounds = entry.design_space_lower_bound
    upper_bounds = entry.design_space_upper_bound
    rng = np.random.default_rng(seed)
    test_points = rng.uniform(lower_bounds, upper_bounds, size=(n_test_samples, lower_bounds.size))
    test_measure = as_float_array(entry.function(test_points), name="benchmark output")
    if test_measure.ndim == 1:
        test_measure = test_measure[:, None]
    test_labels = _classify(
        test_measure, entry.desired_output_lower_limit, entry.desired_output_upper_limit
    )
    curve_options = _CurveOptions(entry, budgets, fast_model_fitting)
    random_curve = _random_gp_curve(
        options=curve_options,
        test_points=test_points,
        test_labels=test_labels,
        rng=np.random.default_rng(seed + 1),
        progress=progress,
    )
    active_curve = _active_learning_curve(
        options=curve_options,
        test_points=test_points,
        test_labels=test_labels,
        rng=np.random.default_rng(seed + 1),
        training_function=active_learning_function,
        progress=progress,
    )
    return BenchmarkSurrogateResult(key, entry.display_name, random_curve, active_curve)


def _recorded_benchmark_curves(
    key: str,
    budgets: tuple[int, ...],
    n_test_samples: int,
    fast_model_fitting: bool,
    seed: int,
    active_learning_function: Callable[..., ActiveLearningResult],
    record_progress: bool,
) -> tuple[BenchmarkSurrogateResult, tuple[tuple[str, int], ...]]:
    """Run :func:`_benchmark_curves` in an executor task and keep its progress reports.

    Parameters
    ----------
    key, budgets, n_test_samples, fast_model_fitting, seed, active_learning_function
        As in :func:`_benchmark_curves`.
    record_progress : bool
        Record the ``(stage, count)`` reports. ``False`` passes no progress callback, as a
        serial sweep without ``progress`` does.

    Returns
    -------
    tuple
        The benchmark result and its reports in order.
    """
    reports: list[tuple[str, int]] = []

    def record(stage: str, count: int) -> None:
        """Keep one progress report of this task.

        Parameters
        ----------
        stage : str
            Stage name.
        count : int
            Count of the stage.

        Returns
        -------
        None
            No return value.
        """
        reports.append((stage, count))

    result = _benchmark_curves(
        key,
        budgets,
        n_test_samples,
        fast_model_fitting,
        seed,
        active_learning_function,
        record if record_progress else None,
    )
    return result, tuple(reports)


def print_surrogate_summary(results: Sequence[BenchmarkSurrogateResult]) -> None:
    """Print a per-benchmark convergence table.

    Parameters
    ----------
    results : sequence of BenchmarkSurrogateResult
        Output of :func:`run_surrogate_sweep`.

    Returns
    -------
    None
        No return value.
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

    def print_surrogate_progress(key: str, stage: str, count: int) -> None:
        """Print one surrogate-study progress update immediately.

        Parameters
        ----------
        key : str
            Selected benchmark registry key.
        stage : str
            Progress stage label supplied by the study.
        count : int
            Completed stage count, in the units identified by stage.

        Returns
        -------
        None
            No return value.
        """
        return print(f"{key}: {stage}, count={count}", flush=True)

    parser = argparse.ArgumentParser(
        description="Run the surrogate study and record it below RESULTS in the current folder."
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the small settings of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    settings: SurrogateSweepSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The study prints its summary table at the end; a recorded run keeps it in the console log.
    run_surrogate_sweep(
        **settings,
        progress=print_surrogate_progress,
        results_folder=None if arguments.no_save else "RESULTS",
    )
