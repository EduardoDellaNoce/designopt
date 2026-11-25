# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare four surrogate methods that learn good and bad designs at an equal budget.

The problem. A benchmark maps designs in a box to outputs with inclusive requirement limits.
A design is good when every output lies within its limits, and bad otherwise. A surrogate
model, a cheap approximation of the expensive reference function, can predict the label of a
design without a reference evaluation. This study asks: with the same number of new reference
evaluations, which way of choosing the training designs gives the most accurate labels?

Four methods start from the same initial observations, and each may add at most
``additional_sample_budget`` new reference evaluations:

- ``random``: one Latin hypercube sample of the whole budget, added in row order, with a
  Gaussian process (GP) refitted at each checkpoint. A Latin hypercube sample divides each
  coordinate into equal intervals and places one design in each interval. It is the
  space-filling comparison without model-guided selection.
- ``bayesian``: Bayesian active learning. Each round adds, for each output, the design where
  the GP prediction is most uncertain.
- ``top-down``: top-down active learning. Each round adds designs near the predicted
  requirement limits: each limit separately every ``individual_limit_cadence`` rounds, both
  limits of an output together in the other rounds. Every ``pure_exploration_cadence`` rounds
  it also adds designs between and beyond the limits.
- ``svm``: a support vector machine (SVM) classifier trained on the good and bad labels. Each
  round adds the candidate with the smallest absolute decision score, which lies near the
  fitted decision boundary.

Selecting new designs from a model is active learning. It selects designs where the model is
uncertain, usually near the requirement boundary. Random sampling spreads the designs over the
whole space.

Shared data and errors. For each benchmark and run, all methods start from the same uniform
initial designs and are measured on the same independent holdout set: uniform designs that no
method trains on. A GP predicts outputs; the limits turn the predicted outputs into labels. An
SVM predicts labels directly. A false positive is a bad design that a model accepts; a false
negative is a good design that a model rejects. The error rate is the share of wrong labels on
the holdout set. The false-positive rate divides the false positives by the bad holdout designs,
and the false-negative rate divides the false negatives by the good ones; a rate is NaN when its
class is absent. The standard error of an error rate ``p`` from ``N`` holdout designs is
``sqrt(p * (1 - p) / N)``: at ``p = 0.02`` it is 0.00044 for ``N = 100000`` and 0.00014 for
``N = 1000000``.

Checkpoints. The study keeps a copy of a model, a snapshot, at the checkpoints
``number_initial_samples + {0, checkpoint_stride, 2 * checkpoint_stride, ..., budget}``. Each
active-learning method runs as one trainer call, so the top-down cadences run as scheduled. The
trainer keeps the model before each update; the study keeps, for each checkpoint, the first
snapshot whose training-design count reaches it, or the final model. A retained model can hold
more designs than its checkpoint, because one update can add several designs. The records report
the observed counts, never the requested ones. The trainers never evaluate a design twice, so new
observations equal new reference evaluations.

Random streams. Each benchmark, run, and purpose (``initialization``, ``holdout``, and each
method name) has its own random stream, derived from ``random_seed`` (see
``benchmark_streams.py``). Holdout draws therefore never repeat training draws, and the choice
and order of the other benchmarks never change a benchmark's results.

Fitting policies. By default, each GP fit selects, for each output, one of five kernels and four
mean bases by deterministic five-fold cross-validation, and then fits the selected pair. Each
two-class SVM fit searches the box constraint ``C`` and the kernel scale with 50 random trials.
``fast_model_fitting=True`` fits one squared-exponential kernel with a constant basis (still
fitting its length scales, signal deviation, and noise), and the SVM with ``C = 1`` and the
kernel scale ``sqrt(d)`` without a search. The three GP methods share the GP policy, so the
comparison shows the effect of the sampling, not of the model family. The SVM search is
repeatable at every worker count. With one class in the initial observations, a one-class SVM
(``nu = 0.05``, kernel scale ``sqrt(d)``) starts the training; its boundary encloses about 95
percent of the observed class. Tradeoff: the fast policies are much faster but can be less
accurate, and they change the designs that active learning selects.

The default benchmark. ``MicroActuator3D`` returns the pull-in displacement (micrometers, lower
limit 1) and the pull-in voltage (volts, upper limit 100 V) of a micro-actuator.
``MicroActuator3D-Log10Voltage``, the default, models ``log10`` of the voltage with the limit
``log10(100) = 2``. ``log10`` is strictly increasing, so both benchmarks have the same good and
bad designs and the same boundary; the change of scale (a monotonic output transformation)
changes only what the GP fits. The SVM trains on labels only, so the scale does not change it.
A check with 1,000,000 uniform designs from ``numpy.random.default_rng(13)`` gave voltages
from 0.068 V to 2660 V (median 40.05 V; above 100 V in 17.4 percent and above 1000 V in 0.09
percent), ``log10`` values from -1.17 to 3.42, 56.4 percent good designs, and identical labels
for both benchmarks. A benchmark with the regime ``all-good-shape-only`` has no bad design, so
the study trains no method on it and records the status ``shape-only``.

Limits. One run measures one training path; a ranking of the methods needs several runs
(``number_runs``). The budget is the same for every selected benchmark, and a benchmark with
more variables needs a larger budget. The fitting policies are not claims of optimal tuning or
of equal wall-clock effort. The figures evaluate the benchmark on a plotting grid that the
record does not count. The acquisition searches have an iteration limit
(``acquisition_max_iterations``) but no function-evaluation limit.

A run of :func:`run_surrogate_sweep` prints ``Run folder: <path>``, a progress line for each
benchmark, run, and method as the work occurs, the summary table of
:func:`print_surrogate_summary`, and the elapsed time. It saves, in a new
``RESULTS/benchmarking_surrogate_run_surrogate_sweep/<timestamp>`` folder, the console log, one
``<key>-run-<run>.json`` and ``.npz`` pair per benchmark and run (rewritten after each trained
method), ``study.json``, the comparison and results figures of each record, and one snapshot
figure per method and retained model (saved and closed at once). After the run folder closes,
it shows the comparison and results figures. ``results_folder=None``, or the script option
``--no-save``, writes no file; ``show_figures=False``, or ``--no-show``, shows no window.

The trainers write progress records through their module loggers (``designoptpy.surrogate.*``).
Direct execution shows them with ``logging.basicConfig(level=logging.INFO)``;
``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` silences them.

The defaults are the full study configuration: ``MicroActuator3D-Log10Voltage``, 10 shared
initial designs, at most 42 new designs per method, 100,000 holdout designs, and the thorough
fitting policies. The default run is long (see ``examples/README.md``, "Relative run times").
:data:`FAST_FIRST_RUN` holds a reduced configuration (Booth, 6 initial designs, at most 12 new
designs, 10,000 holdout designs, the fast fitting policies, no snapshot figures).
``python benchmarking_surrogate.py --fast-first-run`` runs it. The interactive path::

    import matplotlib.pyplot as plt
    from examples.simple_examples.benchmarking_surrogate import (
        FAST_FIRST_RUN,
        SurrogateStudyOptions,
        run_surrogate_sweep,
    )
    from examples.simple_examples.benchmarking_surrogate_figures import plot_surrogate_snapshot

    result = run_surrogate_sweep(FAST_FIRST_RUN, results_folder=None, show_figures=False)
    [method.error_rates for method in result.records[0].methods]

    # Inspect one retained model of a stored record without new training. Close the figure
    # after use.
    figure = plot_surrogate_snapshot(result.records[0], "top-down", -1)
    plt.show()

    # Compare volts and log10 volts with the fast policies and without files.
    result = run_surrogate_sweep(
        SurrogateStudyOptions(
            benchmark_keys=("MicroActuator3D", "MicroActuator3D-Log10Voltage"),
            fast_model_fitting=True,
        ),
        results_folder=None,
    )

Change other settings of the reduced configuration with ``dataclasses.replace(FAST_FIRST_RUN,
...)``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.metrics import classification_metrics, confusion_matrix
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition, get_benchmark
from designoptpy.surrogate import (
    BayesianUncertaintyResult,
    ClassificationPredicate,
    GaussianProcessSurrogate,
    LearningStopReason,
    SurrogateModel,
    SvmActiveLearningResult,
    TopDownActiveLearningResult,
    classify_designs,
    train_bayesian_uncertainty,
    train_svm_active,
    train_svm_classifier,
    train_top_down_mapping,
)
from designoptpy.surrogate.classification import ClassificationModel

if TYPE_CHECKING or __package__:
    from .benchmark_streams import RngStreamIdentity, rng_stream_identity
else:
    from benchmark_streams import RngStreamIdentity, rng_stream_identity

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Name of a surrogate method of the study.
type SurrogateMethodName = Literal["random", "bayesian", "top-down", "svm"]

#: Model kind of a method: a Gaussian process predicts outputs; an SVM predicts labels.
type SurrogateModelType = Literal["gaussian-process", "svm"]

#: Status of a benchmark record: every selected method trained (``complete``), a saved record
#: of a unit that is still running or failed after some methods (``partial``), or a benchmark
#: without bad designs, where no method trains (``shape-only``).
type BenchmarkRecordStatus = Literal["complete", "partial", "shape-only"]

#: Value of a training policy entry.
type PolicyValue = str | int | float | bool | None

#: The four methods, in their record order.
SURROGATE_METHODS: Final[tuple[SurrogateMethodName, ...]] = (
    "random",
    "bayesian",
    "top-down",
    "svm",
)

#: Default benchmark selection of the study.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = ("MicroActuator3D-Log10Voltage",)

_MODEL_TYPES: Final[Mapping[SurrogateMethodName, SurrogateModelType]] = {
    "random": "gaussian-process",
    "bayesian": "gaussian-process",
    "top-down": "gaussian-process",
    "svm": "svm",
}

# Figure formats that ``designoptpy.core.plotting.save_figure`` writes.
_FIGURE_FORMATS: Final[frozenset[str]] = frozenset(
    {"png", "pdf", "svg", "eps", "jpg", "jpeg", "tif", "tiff"}
)

# Random trials of the thorough two-class SVM search.
_SVM_TRIALS: Final[int] = 50

# Every resolved stream seed is below this bound (see benchmark_streams.py).
_SEED_BOUND: Final[int] = 2**32

# Arrays of a method record in the NPZ file, saved as ``<method>__<field>``.
_METHOD_ARRAYS: Final[tuple[str, ...]] = (
    "design_samples",
    "measures",
    "sample_counts",
    "number_evaluations",
    "checkpoint_budgets",
    "error_rates",
    "false_positives",
    "false_negatives",
    "false_positive_rates",
    "false_negative_rates",
)


def _check_cadence(name: str, value: int | float | None) -> None:
    """Check one top-down cadence with the rule of the top-down trainers.

    Parameters
    ----------
    name : str
        Option name for the message.
    value : int, float, or None
        A positive whole number, ``math.inf``, or None.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If ``value`` is a Boolean, NaN, not positive, or a finite number that is not whole.
    """
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or math.isnan(value)
        or value <= 0
        or (math.isfinite(value) and int(value) != value)
    ):
        raise ValueError(f"{name} must be positive or None")


def _keys_of(benchmark_keys: tuple[str, ...] | None) -> tuple[str, ...]:
    """Return the benchmark keys that a selection names.

    Parameters
    ----------
    benchmark_keys : tuple of str or None
        Selected keys, or None for every registry key.

    Returns
    -------
    tuple of str
        The given keys in their order, or every registry key in sorted order.
    """
    return tuple(sorted(BENCHMARK_REGISTRY)) if benchmark_keys is None else benchmark_keys


@dataclass(frozen=True, slots=True)
class SurrogateStudyOptions:
    """Store the settings of the surrogate study.

    The defaults are the full study configuration. :data:`FAST_FIRST_RUN` holds a reduced one.

    Attributes
    ----------
    benchmark_keys : tuple of str or None, default=DEFAULT_BENCHMARK_KEYS
        Selected registry keys in record order. None selects every registry key in sorted order.
    methods : tuple of SurrogateMethodName, default=SURROGATE_METHODS
        Methods to train, in record order: ``"random"``, ``"bayesian"``, ``"top-down"``, and
        ``"svm"``.
    number_runs : int, default=1
        Positive number of independent repetitions of each benchmark.
    number_initial_samples : int, default=10
        Positive number of uniform initial observations that every method shares.
    additional_sample_budget : int, default=42
        Positive bound of the new reference evaluations of each method. 42 is the count of the
        original top-down schedule on the micro-actuator: 15 iterations with 2 limit designs
        and 3 exploration rounds with 4 more designs.
    checkpoint_stride : int, default=1
        Positive number of new observations between two checkpoints.
    max_iterations : int or None, default=None
        Positive bound of the rounds of each active-learning trainer, or None for no bound
        beyond the budget. A bound at most the budget can end a run before the budget does;
        the record then reports ``iterations-completed``.
    number_holdout_samples : int, default=100000
        Positive number of uniform holdout designs.
    fast_model_fitting : bool, default=False
        Use the fast fitting policies (module docstring). Tradeoff: faster, can be less
        accurate, and changes the selected designs.
    svm_search_workers : int, default=1
        Positive number of threads of the thorough SVM search. Every worker count gives the same
        SVM. Threads help from about 200 training rows and gave no gain for 40 rows; the default
        study fits at most 52 rows. Fast fitting runs no search and uses one worker.
    candidate_sample_size : int, default=1000
        Positive number of uniform candidate designs that the SVM scores in each round.
    individual_limit_cadence : int, float, or None, default=3
        Top-down rounds between two rounds that sample each limit separately: a positive whole
        number, ``math.inf`` (always both limits together), or None (no limit rounds).
    pure_exploration_cadence : int, float, or None, default=5
        Top-down rounds between two exploration rounds: a positive whole number, or
        ``math.inf`` or None (no exploration).
    number_acquisition_starts : int, default=10
        Positive number of random start designs of each acquisition search (Bayesian and
        top-down).
    acquisition_max_iterations : int or None, default=None
        Positive iteration bound of each acquisition search (``options["maxiter"]`` of SciPy),
        or None for the SciPy default of each optimizer (L-BFGS-B for the Bayesian searches,
        SLSQP for the top-down searches). It bounds surrogate queries, not reference work.
    random_seed : int, default=13
        Seed of the stream identities, in ``[0, 2**32)``.
    output_index : int, default=0
        Zero-based output shown by the figures; it must be an output of every selected
        benchmark. The labels always use every output.
    create_figures : bool, default=True
        Draw the figures of each record. They are drawn only when the run saves, shows, or
        keeps them.
    case_figures : bool, default=True
        With a run folder, also draw one snapshot figure per method and retained model. They are
        saved and closed at once, never shown or kept. Without a run folder, they are not drawn.
    figure_formats : tuple of str, default=("png",)
        Nonempty formats of each saved figure: ``png``, ``pdf``, ``svg``, ``eps``, ``jpg``,
        ``jpeg``, ``tif``, or ``tiff`` (case-insensitive).
    keep_trainer_results : bool, default=False
        Keep each trainer's full result in the method record (a diagnostic; large).
    """

    benchmark_keys: tuple[str, ...] | None = DEFAULT_BENCHMARK_KEYS
    methods: tuple[SurrogateMethodName, ...] = SURROGATE_METHODS
    number_runs: int = 1
    number_initial_samples: int = 10
    additional_sample_budget: int = 42
    checkpoint_stride: int = 1
    max_iterations: int | None = None
    number_holdout_samples: int = 100_000
    fast_model_fitting: bool = False
    svm_search_workers: int = 1
    candidate_sample_size: int = 1_000
    individual_limit_cadence: int | float | None = 3
    pure_exploration_cadence: int | float | None = 5
    number_acquisition_starts: int = 10
    acquisition_max_iterations: int | None = None
    random_seed: int = 13
    output_index: int = 0
    create_figures: bool = True
    case_figures: bool = True
    figure_formats: tuple[str, ...] = ("png",)
    keep_trainer_results: bool = False

    def __post_init__(self) -> None:
        """Check every field before any work and store the sequences as tuples.

        No explicit inputs. The method reads the fields of the new record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``benchmark_keys`` is not None or a sequence of str, a count is not an integer,
            or a Boolean field is not a Boolean.
        KeyError
            If a selected key is not a registry key. The message names the key.
        ValueError
            If ``benchmark_keys`` or ``methods`` is empty or repeats an entry, a method is
            unknown, a count is below its minimum, a cadence breaks the top-down rule,
            ``random_seed`` is at least ``2**32``, ``output_index`` is not an output of every
            selected benchmark (the message names the benchmark), or a figure format is
            unsupported.
        """
        # The annotations do not bind a caller, so check the kinds at run time.
        candidate: object = self.benchmark_keys
        if candidate is not None:
            if (
                isinstance(candidate, str)
                or not isinstance(candidate, Sequence)
                or not all(isinstance(key, str) for key in candidate)
            ):
                raise TypeError("benchmark_keys must be None or a tuple of str")
            keys = tuple(cast(Sequence[str], candidate))
            if not keys:
                raise ValueError("benchmark_keys must not be empty")
            if len(set(keys)) != len(keys):
                raise ValueError("benchmark_keys must not repeat a key")
            for key in keys:
                get_benchmark(key)
            object.__setattr__(self, "benchmark_keys", keys)
        methods = tuple(self.methods)
        if not methods or len(set(methods)) != len(methods):
            raise ValueError("methods must be nonempty and must not repeat a method")
        if any(method not in SURROGATE_METHODS for method in methods):
            raise ValueError(f"methods must be among {SURROGATE_METHODS}; received {methods!r}")
        object.__setattr__(self, "methods", methods)
        for name, minimum in (
            ("number_runs", 1),
            ("number_initial_samples", 1),
            ("additional_sample_budget", 1),
            ("checkpoint_stride", 1),
            ("number_holdout_samples", 1),
            ("svm_search_workers", 1),
            ("candidate_sample_size", 1),
            ("number_acquisition_starts", 1),
            ("random_seed", 0),
            ("output_index", 0),
        ):
            object.__setattr__(
                self, name, validate_integer(getattr(self, name), name, minimum=minimum)
            )
        for name in ("max_iterations", "acquisition_max_iterations"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, validate_integer(value, name, minimum=1))
        if self.random_seed >= _SEED_BOUND:
            raise ValueError(f"random_seed must be below 2**32; received {self.random_seed}")
        _check_cadence("individual_limit_cadence", self.individual_limit_cadence)
        _check_cadence("pure_exploration_cadence", self.pure_exploration_cadence)
        for name in (
            "fast_model_fitting",
            "create_figures",
            "case_figures",
            "keep_trainer_results",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        given_formats: object = self.figure_formats
        formats: tuple[object, ...] = (
            (given_formats,)
            if isinstance(given_formats, str) or not isinstance(given_formats, Sequence)
            else tuple(given_formats)
        )
        if not formats or any(
            not isinstance(name, str) or name.lower() not in _FIGURE_FORMATS for name in formats
        ):
            raise ValueError(
                f"figure_formats must be nonempty formats of {sorted(_FIGURE_FORMATS)}; "
                f"received {formats!r}"
            )
        object.__setattr__(self, "figure_formats", formats)
        for key in _keys_of(self.benchmark_keys):
            outputs = len(BENCHMARK_REGISTRY[key].output_names)
            if self.output_index >= outputs:
                raise ValueError(
                    f"output_index {self.output_index} exceeds the outputs of benchmark "
                    f"{key!r} ({outputs} outputs)"
                )


#: Reduced configuration of a fast first run: Booth (two variables, one output), 6 initial
#: designs, at most 12 new designs per method, 10,000 holdout designs, the fast fitting
#: policies, 3 acquisition starts, and no snapshot figures. It trains every method and draws
#: the comparison and results figures. Fewer designs and the fast policies give less accurate
#: and less precise error rates than the full study.
FAST_FIRST_RUN: Final[SurrogateStudyOptions] = SurrogateStudyOptions(
    benchmark_keys=("Booth",),
    number_initial_samples=6,
    additional_sample_budget=12,
    number_holdout_samples=10_000,
    fast_model_fitting=True,
    number_acquisition_starts=3,
    case_figures=False,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HoldoutErrors(ImmutableArrayRecord):
    """Holdout errors of one model: the error rate, both error masks, and the conditional rates.

    Attributes
    ----------
    error_rate : float
        Share of holdout designs with a wrong label, in ``[0, 1]``.
    false_positives : ndarray of bool, shape (n,)
        Bad holdout designs that the model accepts.
    false_negatives : ndarray of bool, shape (n,)
        Good holdout designs that the model rejects.
    false_positive_rate : float
        False positives over the bad holdout designs, in ``[0, 1]``, or NaN without a bad
        holdout design.
    false_negative_rate : float
        False negatives over the good holdout designs, in ``[0, 1]``, or NaN without a good
        holdout design.
    """

    error_rate: float
    false_positives: BoolArray
    false_negatives: BoolArray
    false_positive_rate: float
    false_negative_rate: float


def holdout_classification_errors(
    model: SurrogateModel | ClassificationModel,
    model_type: SurrogateModelType,
    holdout_samples: FloatArray,
    holdout_labels: BoolArray,
    lower_limits: ArrayLike,
    upper_limits: ArrayLike,
) -> HoldoutErrors:
    """Measure the label errors of one model on a holdout set.

    A Gaussian process (``"gaussian-process"``) predicts the outputs, and the limits turn the
    predicted means into labels: a design is accepted when every predicted output lies within
    its inclusive limits. An SVM (``"svm"``) predicts the labels directly. The function compares
    the predicted labels with the holdout labels.

    Parameters
    ----------
    model : SurrogateModel or ClassificationModel
        Fitted model with ``predict(designs)``: a ``Prediction`` with ``mean`` of shape
        ``(n, m)`` for a GP, a ``ClassificationPrediction`` with ``labels`` for an SVM.
    model_type : {"gaussian-process", "svm"}
        Prediction path of the model.
    holdout_samples : ndarray of shape (n, d)
        Finite holdout designs inside the model's domain.
    holdout_labels : ndarray of bool, shape (n,)
        Reference labels of the holdout designs from every output requirement.
    lower_limits, upper_limits : array_like
        Inclusive output limits that turn the predicted GP means into labels; ``-inf`` or
        ``+inf`` marks an absent limit. The SVM path does not read them.

    Returns
    -------
    HoldoutErrors
        The error rate, the false-positive and false-negative masks, and the conditional rates.

    Raises
    ------
    ValueError
        If ``model_type`` is unknown (before any prediction), ``holdout_labels`` is not one
        Boolean per holdout row, or the prediction has another row count. A non-finite GP mean
        raises from ``Prediction``.

    Notes
    -----
    A false positive is an unacceptable design that the model accepts: inside a solution space
    built from the model, it would be a bad design. A false negative is an acceptable design
    that the model rejects: it removes good designs from that space. Most errors lie near the
    requirement boundary, where a small prediction error changes the label. The rates are
    conditional on the true class: the false-positive rate divides by the bad holdout designs,
    the false-negative rate by the good ones. A rate is NaN when its class is absent, because an
    absent class is no evidence of zero error. The error rate ``p`` of ``n`` independent holdout
    designs has the standard error ``sqrt(p * (1 - p) / n)``.
    """
    if model_type not in ("gaussian-process", "svm"):
        raise ValueError(f"model_type must be 'gaussian-process' or 'svm'; received {model_type!r}")
    samples = as_float_array(holdout_samples, name="holdout_samples")
    labels = np.asarray(holdout_labels)
    if samples.ndim != 2:
        raise ValueError("holdout_samples must be a matrix with one design per row")
    if labels.dtype != np.bool_ or labels.shape != (samples.shape[0],):
        raise ValueError("holdout_labels must contain one Boolean per holdout row")
    if model_type == "gaussian-process":
        mean = cast(SurrogateModel, model).predict(samples).mean
        predicted = classify_designs(mean, lower_limits, upper_limits)
    else:
        predicted = np.asarray(cast(ClassificationModel, model).predict(samples).labels)
    if predicted.shape != labels.shape:
        raise ValueError("the model prediction must have one label per holdout row")
    matrix = confusion_matrix(labels, predicted)
    metrics = classification_metrics(labels, predicted)
    errors = int(np.count_nonzero(matrix.false_positive)) + int(
        np.count_nonzero(matrix.false_negative)
    )
    return HoldoutErrors(
        error_rate=errors / labels.size,
        false_positives=matrix.false_positive,
        false_negatives=matrix.false_negative,
        false_positive_rate=metrics.false_positive_rate,
        false_negative_rate=metrics.false_negative_rate,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SurrogateMethodRecord(ImmutableArrayRecord):
    """Training and holdout record of one method on one benchmark and run.

    Attributes
    ----------
    name : SurrogateMethodName
        Method name.
    model_type : {"gaussian-process", "svm"}
        Model kind of the method.
    stream : RngStreamIdentity
        Random stream of the method (purpose = the method name).
    models : tuple of SurrogateModel or ClassificationModel
        Retained models in count order (opaque, not copied). Empty after
        :func:`load_surrogate_record`.
    sample_counts : ndarray of int64, shape (k,)
        Observed training designs of each retained model, strictly increasing.
    number_evaluations : ndarray of int64, shape (k,)
        New reference evaluations of each retained model, ``sample_counts`` minus the initial
        designs.
    checkpoint_budgets : ndarray of int64
        Requested checkpoint counts of the study.
    training_seconds : float
        Wall-clock training time, including the initial fit.
    validation_seconds : float
        Wall-clock time of the holdout measurement of every retained model.
    stop_reason : LearningStopReason
        Rule that stopped the training. ``random`` always reports ``evaluation-budget``.
    design_samples : ndarray of shape (n_train, d)
        Every training design in observation order, initial rows first. Model ``j`` trained on
        the first ``sample_counts[j]`` rows.
    measures : ndarray of shape (n_train, m)
        Reference outputs of ``design_samples``.
    error_rates : ndarray of shape (k,)
        Holdout error rate of each retained model, in ``[0, 1]``.
    false_positives, false_negatives : ndarray of bool, shape (N, k)
        Holdout error masks, one column per retained model. Each holdout row takes two bytes
        per retained model.
    false_positive_rates, false_negative_rates : ndarray of shape (k,)
        Conditional rates; NaN without a bad (false-positive) or good (false-negative) holdout
        design.
    training_policies : mapping
        Effective training settings that the options can change (see
        :func:`run_surrogate_sweep`, Notes).
    trainer_result : trainer result or None, default=None
        Full trainer result when ``keep_trainer_results`` is True (opaque); None otherwise and
        for ``random``.
    """

    name: SurrogateMethodName
    model_type: SurrogateModelType
    stream: RngStreamIdentity
    models: tuple[SurrogateModel | ClassificationModel, ...] = field(
        metadata={"immutable": "opaque"}
    )
    sample_counts: IntArray
    number_evaluations: IntArray
    checkpoint_budgets: IntArray
    training_seconds: float
    validation_seconds: float
    stop_reason: LearningStopReason
    design_samples: FloatArray
    measures: FloatArray
    error_rates: FloatArray
    false_positives: BoolArray
    false_negatives: BoolArray
    false_positive_rates: FloatArray
    false_negative_rates: FloatArray
    training_policies: Mapping[str, PolicyValue]
    trainer_result: (
        BayesianUncertaintyResult | TopDownActiveLearningResult | SvmActiveLearningResult | None
    ) = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Check that the per-model arrays agree and store read-only copies.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the name or model type is unknown, ``sample_counts`` is empty or not strictly
            increasing, an array of one value per retained model has another length, the masks
            are not Boolean ``(N, k)`` matrices, ``design_samples`` has fewer rows than
            ``sample_counts[-1]`` or another row count than ``measures``, or ``models`` is not
            empty and not one model per count.
        """
        if self.name not in SURROGATE_METHODS:
            raise ValueError(f"name must be a surrogate method; received {self.name!r}")
        if self.model_type not in ("gaussian-process", "svm"):
            raise ValueError(
                f"model_type must be 'gaussian-process' or 'svm'; received {self.model_type!r}"
            )
        counts = np.asarray(self.sample_counts, dtype=np.int64)
        if counts.ndim != 1 or counts.size == 0 or np.any(np.diff(counts) <= 0):
            raise ValueError("sample_counts must be a nonempty strictly increasing vector")
        k = counts.size
        for name in (
            "number_evaluations",
            "error_rates",
            "false_positive_rates",
            "false_negative_rates",
        ):
            if np.shape(getattr(self, name)) != (k,):
                raise ValueError(f"{name} must hold one value per retained model")
        positives = np.asarray(self.false_positives)
        negatives = np.asarray(self.false_negatives)
        if (
            positives.dtype != np.bool_
            or negatives.dtype != np.bool_
            or positives.ndim != 2
            or positives.shape[1] != k
            or negatives.shape != positives.shape
        ):
            raise ValueError("false_positives and false_negatives must be Boolean (N, k) matrices")
        designs = np.asarray(self.design_samples, dtype=np.float64)
        measures = np.asarray(self.measures, dtype=np.float64)
        if designs.ndim != 2 or measures.ndim != 2 or designs.shape[0] != measures.shape[0]:
            raise ValueError("design_samples and measures must be matrices with equal row counts")
        if designs.shape[0] < counts[-1]:
            raise ValueError("design_samples must hold the rows of every retained model")
        if self.models and len(self.models) != k:
            raise ValueError("models must be empty or hold one model per retained model")
        object.__setattr__(self, "sample_counts", counts)
        object.__setattr__(
            self, "number_evaluations", np.asarray(self.number_evaluations, dtype=np.int64)
        )
        object.__setattr__(
            self, "checkpoint_budgets", np.asarray(self.checkpoint_budgets, dtype=np.int64)
        )
        object.__setattr__(self, "stop_reason", LearningStopReason(self.stop_reason))
        object.__setattr__(self, "models", tuple(self.models))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SurrogateBenchmarkRecord(ImmutableArrayRecord):
    """Holdout data and method records of one benchmark and run.

    Attributes
    ----------
    benchmark : BenchmarkDefinition
        The registry entry or a caller fixture (opaque, not copied).
    benchmark_key : str
        Benchmark key.
    run : int
        One-based run number.
    status : {"complete", "partial", "shape-only"}
        Record status.
    initialization_stream, holdout_stream : RngStreamIdentity
        Random streams of the initial designs and of the holdout designs.
    initialization_evaluations : int
        Reference evaluations of the shared initial designs (0 for ``shape-only``).
    holdout_evaluations : int
        Reference evaluations of the holdout designs (0 for ``shape-only``).
    holdout_samples : ndarray of shape (N, d)
        Holdout designs; ``(0, d)`` for ``shape-only``.
    holdout_measures : ndarray of shape (N, m)
        Reference outputs of the holdout designs.
    holdout_labels : ndarray of bool, shape (N,)
        Holdout labels from every output requirement.
    methods : tuple of SurrogateMethodRecord
        One record per trained method, in option order; empty for ``shape-only``.

    Notes
    -----
    The properties :attr:`holdout_good_count`, :attr:`holdout_bad_count`,
    :attr:`false_positive_rate_available`, and :attr:`false_negative_rate_available` describe
    the class support of the holdout set. Rate availability is the same for every method of a
    record, so the record derives it once.
    """

    benchmark: BenchmarkDefinition = field(metadata={"immutable": "opaque"})
    benchmark_key: str
    run: int
    status: BenchmarkRecordStatus
    initialization_stream: RngStreamIdentity
    holdout_stream: RngStreamIdentity
    initialization_evaluations: int
    holdout_evaluations: int
    holdout_samples: FloatArray
    holdout_measures: FloatArray
    holdout_labels: BoolArray
    methods: tuple[SurrogateMethodRecord, ...]

    def __post_init__(self) -> None:
        """Check the holdout shapes and the method masks, and store read-only copies.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the status is unknown, the holdout arrays do not share one row count, the labels
            are not Boolean, a method mask has another row count, or a ``shape-only`` record
            holds a method or a holdout row.
        """
        if self.status not in ("complete", "partial", "shape-only"):
            raise ValueError(
                f"status must be complete, partial, or shape-only; received {self.status!r}"
            )
        samples = np.asarray(self.holdout_samples, dtype=np.float64)
        measures = np.asarray(self.holdout_measures, dtype=np.float64)
        labels = np.asarray(self.holdout_labels)
        if samples.ndim != 2 or measures.ndim != 2 or measures.shape[0] != samples.shape[0]:
            raise ValueError("holdout_samples and holdout_measures must be matrices of N rows")
        if labels.dtype != np.bool_ or labels.shape != (samples.shape[0],):
            raise ValueError("holdout_labels must contain one Boolean per holdout row")
        for method in self.methods:
            if method.false_positives.shape[0] != samples.shape[0]:
                raise ValueError("each method mask must have one row per holdout design")
        if self.status == "shape-only" and (self.methods or samples.shape[0]):
            raise ValueError("a shape-only record holds no method and no holdout design")
        object.__setattr__(self, "holdout_samples", samples)
        object.__setattr__(self, "holdout_measures", measures)
        object.__setattr__(self, "holdout_labels", labels)
        object.__setattr__(self, "methods", tuple(self.methods))
        ImmutableArrayRecord.__post_init__(self)

    @property
    def holdout_good_count(self) -> int | None:
        """Return the good holdout designs, or None for a ``shape-only`` record.

        Returns
        -------
        int or None
            Count of True holdout labels; None when the record has no classification.
        """
        if self.status == "shape-only":
            return None
        return int(np.count_nonzero(self.holdout_labels))

    @property
    def holdout_bad_count(self) -> int | None:
        """Return the bad holdout designs, or None for a ``shape-only`` record.

        Returns
        -------
        int or None
            Count of False holdout labels; None when the record has no classification.
        """
        if self.status == "shape-only":
            return None
        return int(self.holdout_labels.size - np.count_nonzero(self.holdout_labels))

    @property
    def false_positive_rate_available(self) -> bool:
        """Return whether the false-positive rates are numbers.

        Returns
        -------
        bool
            True when the holdout set has a bad design; False otherwise and for ``shape-only``.
        """
        return bool(self.holdout_bad_count)

    @property
    def false_negative_rate_available(self) -> bool:
        """Return whether the false-negative rates are numbers.

        Returns
        -------
        bool
            True when the holdout set has a good design; False otherwise and for ``shape-only``.
        """
        return bool(self.holdout_good_count)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SurrogateStudyResult(ImmutableArrayRecord):
    """Result of one call of :func:`run_surrogate_sweep`.

    Attributes
    ----------
    options : SurrogateStudyOptions
        The settings of the run.
    benchmark_keys : tuple of str
        Resolved benchmark keys in record order.
    records : tuple of SurrogateBenchmarkRecord
        One record per benchmark and run, benchmark-major and run-minor.
    run_folder : pathlib.Path or None
        Run folder, or None without one.
    elapsed_seconds : float
        Wall-clock time of the call before the figures are shown.
    figures : tuple of matplotlib.figure.Figure, default=()
        Kept summary figures (opaque); empty unless ``keep_figures`` is True.
    """

    options: SurrogateStudyOptions
    benchmark_keys: tuple[str, ...]
    records: tuple[SurrogateBenchmarkRecord, ...]
    run_folder: Path | None
    elapsed_seconds: float
    figures: tuple[Figure, ...] = field(default=(), metadata={"immutable": "opaque"})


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


def _train_study_svm(
    design_samples: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
    *,
    hyperparameter_trials: int | None,
    search_workers: int,
) -> ClassificationModel:
    """Fit one SVM of the study; the classifier trainer of ``train_svm_active``.

    Parameters
    ----------
    design_samples : ndarray of shape (n, d)
        Finite training designs.
    labels : ndarray of bool, shape (n,)
        Training labels; one class gives a one-class SVM.
    two_class_options, one_class_options : mapping or None
        Estimator options that ``train_svm_active`` passes on.
    hyperparameter_trials : int or None
        Random trials of the search (50), or None for ``C = 1`` and kernel scale ``sqrt(d)``.
    search_workers : int
        Positive number of search threads.

    Returns
    -------
    ClassificationModel
        The fitted ``SklearnSvmClassifier``.

    Notes
    -----
    A module-level function bound with ``functools.partial`` pickles, so the trainer and the
    models it makes can travel to another process.
    """
    return train_svm_classifier(
        design_samples,
        labels,
        two_class_options=two_class_options,
        one_class_options=one_class_options,
        hyperparameter_trials=hyperparameter_trials,
        search_workers=search_workers,
    )


def _evaluate(entry: BenchmarkDefinition, designs: FloatArray) -> FloatArray:
    """Evaluate a benchmark and return its outputs as a float matrix.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Benchmark to evaluate.
    designs : ndarray of shape (n, d)
        Designs, one per row.

    Returns
    -------
    ndarray of shape (n, m)
        One column per output.

    Raises
    ------
    ValueError
        If the output has another shape or holds NaN.
    """
    outputs = as_float_array(entry.function(designs), name="benchmark output")
    if outputs.ndim == 1:
        outputs = outputs[:, np.newaxis]
    if outputs.shape != (designs.shape[0], len(entry.output_names)):
        raise ValueError("benchmark output must have one declared output row per design")
    if np.any(np.isnan(outputs)):
        raise ValueError("benchmark output must not contain NaN")
    return outputs


class _RecordingReference:
    """Evaluate new designs with the benchmark and keep every evaluated row in call order.

    The trainers call it as their bottom-up mapping: it receives a design matrix and returns
    the bare performance matrix, which the trainers accept.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Benchmark to evaluate.

    Attributes
    ----------
    designs, measures : list of ndarray
        Evaluated designs and their outputs, one entry per call.
    """

    def __init__(self, entry: BenchmarkDefinition) -> None:
        """Start with empty training lists.

        Parameters
        ----------
        entry : BenchmarkDefinition
            Benchmark to evaluate.

        Returns
        -------
        None
            No return value.
        """
        self._entry = entry
        self.designs: list[FloatArray] = []
        self.measures: list[FloatArray] = []

    def __call__(self, designs: FloatArray, /) -> FloatArray:
        """Evaluate designs, keep them and their outputs, and return the outputs.

        Parameters
        ----------
        designs : ndarray of shape (n, d)
            New designs.

        Returns
        -------
        ndarray of shape (n, m)
            Reference outputs.
        """
        rows = as_float_array(designs, name="designs").reshape(
            -1, self._entry.design_space_lower_bound.size
        )
        outputs = _evaluate(self._entry, rows)
        self.designs.append(rows.copy())
        self.measures.append(outputs.copy())
        return outputs


def _update_snapshots(
    rounds: Sequence[tuple[int, SurrogateModel | ClassificationModel | None]],
    final_model: SurrogateModel | ClassificationModel | None,
    number_initial: int,
) -> tuple[list[SurrogateModel | ClassificationModel], IntArray]:
    """Return the initial model and the model after each update, with their training counts.

    Parameters
    ----------
    rounds : sequence of (int, model or None)
        For each trainer round, the number of evaluated designs and the model before the update.
    final_model : model or None
        Final model of the trainer.
    number_initial : int
        Initial training designs.

    Returns
    -------
    snapshots : list of models
        The models before each update (rounds with evaluated designs) and the final model.
    counts : ndarray of int64
        ``number_initial + [0, cumsum(rows of each update)]``, one per snapshot.

    Raises
    ------
    RuntimeError
        If an update round holds no model copy or the trainer returned no final model. The
        full-model snapshot policy guarantees both, so a missing copy is a defect, not data.

    Notes
    -----
    The model before update ``k`` is the model after update ``k - 1``. The pre-update models of
    every update plus the final model therefore give the initial model and the model after each
    update. A round without a novel design evaluates nothing and holds no model; it is skipped.
    """
    updates = [(rows, model) for rows, model in rounds if rows > 0]
    if any(model is None for _, model in updates) or final_model is None:
        raise RuntimeError("an update round kept no model copy under the full-model policy")
    snapshots = [cast(SurrogateModel | ClassificationModel, model) for _, model in updates]
    snapshots.append(final_model)
    counts = number_initial + np.concatenate(([0], np.cumsum([rows for rows, _ in updates])))
    return snapshots, counts.astype(np.int64)


def _retained_snapshots(counts: IntArray, checkpoints: IntArray) -> IntArray:
    """Return the snapshot indices that the checkpoints retain.

    Parameters
    ----------
    counts : ndarray of int64
        Strictly increasing training counts of the snapshots.
    checkpoints : ndarray of int64
        Requested checkpoint counts.

    Returns
    -------
    ndarray of int64
        For each checkpoint, the first index with ``counts >= checkpoint``, or the last index
        when no count reaches it; unique and in count order.
    """
    indices = np.minimum(np.searchsorted(counts, checkpoints, side="left"), counts.size - 1)
    return np.unique(indices).astype(np.int64)


@dataclass(frozen=True, slots=True)
class _TrainedMethod:
    """Hold the outcome of one training call before the holdout measurement.

    Attributes
    ----------
    models : tuple of models
        Retained models in count order.
    sample_counts : ndarray of int64
        Training counts of the retained models.
    stop_reason : LearningStopReason
        Rule that stopped the training.
    design_samples, measures : ndarray
        Every training row in observation order.
    training_seconds : float
        Training time, including the initial fit.
    training_policies : mapping
        Effective training settings.
    trainer_result : trainer result or None
        Full trainer result when kept.
    """

    models: tuple[SurrogateModel | ClassificationModel, ...]
    sample_counts: IntArray
    stop_reason: LearningStopReason
    design_samples: FloatArray
    measures: FloatArray
    training_seconds: float
    training_policies: Mapping[str, PolicyValue]
    trainer_result: (
        BayesianUncertaintyResult | TopDownActiveLearningResult | SvmActiveLearningResult | None
    )


def _train_method(
    method: SurrogateMethodName,
    entry: BenchmarkDefinition,
    initial: FloatArray,
    initial_measures: FloatArray,
    settings: SurrogateStudyOptions,
    checkpoints: IntArray,
    generator: np.random.Generator,
) -> _TrainedMethod:
    """Train one method from the shared initial observations and keep its checkpoint models.

    Parameters
    ----------
    method : SurrogateMethodName
        Method to train.
    entry : BenchmarkDefinition
        Benchmark of the unit.
    initial, initial_measures : ndarray
        Shared initial designs ``(n0, d)`` and their outputs ``(n0, m)``.
    settings : SurrogateStudyOptions
        Study settings.
    checkpoints : ndarray of int64
        Requested checkpoint counts, starting at ``n0``.
    generator : numpy.random.Generator
        Random stream of the method.

    Returns
    -------
    _TrainedMethod
        Retained models, counts, stop reason, training rows, time, and policies.

    Notes
    -----
    Each branch fits its initial model inside the timer. ``iterations = budget + 1`` (or
    ``min(max_iterations, budget + 1)``): each update adds at least one design, so ``budget``
    productive rounds exhaust the budget, and the next round start reports
    ``evaluation-budget``. With only ``budget`` rounds, a trainer that adds one design per round
    would report ``iterations-completed`` although no iteration bound was set. A top-down round
    that neither cadence schedules adds no design but counts as a round, so such a configuration
    can end with ``iterations-completed`` before the budget; the record reports it.
    """
    fast = settings.fast_model_fitting
    budget = settings.additional_sample_budget
    number_initial = initial.shape[0]
    iterations = (
        budget + 1 if settings.max_iterations is None else min(settings.max_iterations, budget + 1)
    )
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    output_count = len(entry.output_names)
    lower_limits = np.broadcast_to(entry.desired_output_lower_limit, (output_count,))
    upper_limits = np.broadcast_to(entry.desired_output_upper_limit, (output_count,))
    optimizer: dict[str, object] = (
        {}
        if settings.acquisition_max_iterations is None
        else {"options": {"maxiter": settings.acquisition_max_iterations}}
    )
    gaussian_process: PolicyValue = (
        "fixed-squared-exponential" if fast else "cross-validated-selection"
    )
    reference = _RecordingReference(entry)
    trainer_result: (
        BayesianUncertaintyResult | TopDownActiveLearningResult | SvmActiveLearningResult | None
    ) = None
    started = time.perf_counter()
    if method == "random":
        # One Latin hypercube sample of the whole budget, added in row order; a new GP at each
        # checkpoint above the initial count.
        model: SurrogateModel = _study_gaussian_process(fast).fit(initial, initial_measures)
        rows = latin_hypercube_sample(Box(lower, upper), budget, rng=generator)
        snapshots: list[SurrogateModel | ClassificationModel] = [model]
        evaluated = 0
        for checkpoint in checkpoints[1:]:
            reference(rows[evaluated : checkpoint - number_initial])
            evaluated = int(checkpoint) - number_initial
            designs = np.vstack([initial, *reference.designs])
            measures = np.vstack([initial_measures, *reference.measures])
            snapshots.append(_study_gaussian_process(fast).fit(designs, measures))
        counts = checkpoints.copy()
        stop_reason = LearningStopReason.EVALUATION_BUDGET
        policies: dict[str, PolicyValue] = {"gaussian_process": gaussian_process}
    elif method == "bayesian":
        model = _study_gaussian_process(fast).fit(initial, initial_measures)
        bayesian = train_bayesian_uncertainty(
            reference,
            Box(lower, upper),
            iterations=iterations,
            initial_model=model,
            batch_size=settings.number_acquisition_starts,
            optimizer_options=optimizer or None,
            rng=generator,
            max_evaluations=budget,
        )
        snapshots, counts = _update_snapshots(
            [
                (len(record.evaluated_designs), record.model_before_update)
                for record in bayesian.iterations
            ],
            bayesian.model,
            number_initial,
        )
        stop_reason = bayesian.stop_reason
        trainer_result = bayesian
        policies = {
            "gaussian_process": gaussian_process,
            "iterations": iterations,
            "batch_size": settings.number_acquisition_starts,
            "acquisition_max_iterations": settings.acquisition_max_iterations,
        }
    elif method == "top-down":
        model = _study_gaussian_process(fast).fit(initial, initial_measures)
        top_down = train_top_down_mapping(
            reference,
            lower,
            upper,
            lower_limits,
            upper_limits,
            initial_model=model,
            iterations=iterations,
            individual_limit_cadence=settings.individual_limit_cadence,
            pure_exploration_cadence=settings.pure_exploration_cadence,
            sampling_common_options={
                "batch_trial_size": settings.number_acquisition_starts,
                **({"optimizer_options": optimizer} if optimizer else {}),
            },
            rng=generator,
            max_evaluations=budget,
        )
        snapshots, counts = _update_snapshots(
            [
                (len(record.selected_designs), record.model_before_update)
                for record in top_down.iterations
            ],
            top_down.model,
            number_initial,
        )
        stop_reason = top_down.stop_reason
        trainer_result = top_down
        policies = {
            "gaussian_process": gaussian_process,
            "iterations": iterations,
            "batch_trial_size": settings.number_acquisition_starts,
            "acquisition_max_iterations": settings.acquisition_max_iterations,
            "individual_limit_cadence": settings.individual_limit_cadence,
            "pure_exploration_cadence": settings.pure_exploration_cadence,
        }
    else:
        trials = None if fast else _SVM_TRIALS
        workers = 1 if fast else settings.svm_search_workers
        trainer = partial(_train_study_svm, hyperparameter_trials=trials, search_workers=workers)
        # SVC ignores random_state without probability estimates, so the fits do not change;
        # an integer random_state lets a search use several threads.
        two_class: dict[str, object] = {"random_state": 0}
        classifier = trainer(
            initial, classify_designs(initial_measures, lower_limits, upper_limits), two_class, None
        )
        svm = train_svm_active(
            reference,
            Box(lower, upper),
            lower_limits,
            upper_limits,
            iterations=iterations,
            initial_model=classifier,
            resume_predicate=ClassificationPredicate("performance", lower_limits, upper_limits),
            classifier_trainer=trainer,
            two_class_options=two_class,
            candidate_count=settings.candidate_sample_size,
            number_new_samples_per_iteration=1,
            rng=generator,
            max_evaluations=budget,
        )
        snapshots, counts = _update_snapshots(
            [
                (len(record.evaluated_designs), record.model_before_update)
                for record in svm.iterations
            ],
            svm.model,
            number_initial,
        )
        stop_reason = svm.stop_reason
        trainer_result = svm
        policies = {
            "hyperparameter_trials": trials,
            "search_workers": workers,
            "candidate_count": settings.candidate_sample_size,
            "iterations": iterations,
        }
    training_seconds = time.perf_counter() - started
    retained = _retained_snapshots(counts, checkpoints)
    return _TrainedMethod(
        models=tuple(snapshots[index] for index in retained),
        sample_counts=counts[retained],
        stop_reason=LearningStopReason(stop_reason),
        design_samples=np.vstack([initial, *reference.designs]),
        measures=np.vstack([initial_measures, *reference.measures]),
        training_seconds=training_seconds,
        training_policies=policies,
        trainer_result=trainer_result if settings.keep_trainer_results else None,
    )


def _stem(key: str) -> str:
    """Return the file stem of a benchmark key.

    Parameters
    ----------
    key : str
        Benchmark key.

    Returns
    -------
    str
        The key with every character outside ``[A-Za-z0-9_-]`` replaced by ``-``. Registry keys
        hold only letters, digits, and ``-``, so their stem equals the key.
    """
    return re.sub(r"[^A-Za-z0-9_-]", "-", key)


def _json_value(value: object) -> object:
    """Return a value as strict JSON data: an infinite float becomes ``"inf"`` or ``"-inf"``.

    Parameters
    ----------
    value : object
        A float, int, str, bool, None, tuple, list, or mapping of these.

    Returns
    -------
    object
        The same data with tuples as lists and infinite floats as strings. ``float()`` reads
        both strings back.
    """
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def _from_json_value(value: object) -> PolicyValue:
    """Return a policy value read from JSON: ``"inf"`` and ``"-inf"`` become floats.

    Parameters
    ----------
    value : object
        A JSON scalar.

    Returns
    -------
    str, int, float, bool, or None
        The value, with the two infinity strings converted back.
    """
    if value in ("inf", "-inf"):
        return float(value)
    return cast(PolicyValue, value)


def _stream_document(stream: RngStreamIdentity) -> dict[str, object]:
    """Return the JSON object of a stream identity.

    Parameters
    ----------
    stream : RngStreamIdentity
        Stream identity.

    Returns
    -------
    dict
        ``benchmark_key``, ``run``, ``purpose``, and ``seed``.
    """
    return {
        "benchmark_key": stream.benchmark_key,
        "run": stream.run,
        "purpose": stream.purpose,
        "seed": stream.seed,
    }


def _write_record_files(folder: Path, record: SurrogateBenchmarkRecord) -> Path:
    """Write the NPZ file and then the JSON file of one benchmark record.

    Parameters
    ----------
    folder : pathlib.Path
        Existing run folder.
    record : SurrogateBenchmarkRecord
        Record to save.

    Returns
    -------
    pathlib.Path
        Path of ``<stem>-run-<run>.json``.

    Notes
    -----
    The NPZ file comes first, so the JSON file always names a complete NPZ file. Models are not
    saved: a pickle file would bind the record to the module path of the run and load arbitrary
    code, and the figures need no model.
    """
    name = f"{_stem(record.benchmark_key)}-run-{record.run}"
    arrays: dict[str, np.ndarray] = {
        "holdout_samples": record.holdout_samples,
        "holdout_measures": record.holdout_measures,
        "holdout_labels": record.holdout_labels,
    }
    for method in record.methods:
        for array_name in _METHOD_ARRAYS:
            arrays[f"{method.name}__{array_name}"] = getattr(method, array_name)
    np.savez_compressed(folder / f"{name}.npz", **arrays)  # type: ignore[arg-type]
    document = {
        "benchmark_key": record.benchmark_key,
        "display_name": record.benchmark.display_name,
        "run": record.run,
        "status": record.status,
        "initialization_stream": _stream_document(record.initialization_stream),
        "holdout_stream": _stream_document(record.holdout_stream),
        "initialization_evaluations": record.initialization_evaluations,
        "holdout_evaluations": record.holdout_evaluations,
        "arrays": f"{name}.npz",
        "methods": [
            {
                "name": method.name,
                "model_type": method.model_type,
                "stream": _stream_document(method.stream),
                "training_seconds": method.training_seconds,
                "validation_seconds": method.validation_seconds,
                "stop_reason": str(method.stop_reason),
                "training_policies": _json_value(dict(method.training_policies)),
            }
            for method in record.methods
        ],
    }
    path = folder / f"{name}.json"
    path.write_text(json.dumps(document, allow_nan=False, indent=2), encoding="utf-8")
    return path


def _stream_of(document: Mapping[str, object]) -> RngStreamIdentity:
    """Return the stream identity of a JSON object.

    Parameters
    ----------
    document : mapping
        ``benchmark_key``, ``run``, ``purpose``, and ``seed``.

    Returns
    -------
    RngStreamIdentity
        The identity record.
    """
    return RngStreamIdentity(
        benchmark_key=str(document["benchmark_key"]),
        run=int(cast(int, document["run"])),
        purpose=str(document["purpose"]),
        seed=int(cast(int, document["seed"])),
    )


def load_surrogate_record(path: str | Path) -> SurrogateBenchmarkRecord:
    """Read one saved benchmark record, ``<stem>-run-<run>.json``, and its NPZ file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path of the JSON file. The NPZ file that it names lies in the same folder.

    Returns
    -------
    SurrogateBenchmarkRecord
        The record with every saved array, bit for bit; ``models=()`` and
        ``trainer_result=None`` in every method record. The benchmark is the registry entry.

    Raises
    ------
    KeyError
        If the saved key is not a registry key.
    OSError
        If a file cannot be read.

    Notes
    -----
    The loaded record serves later inspection and replotting without training, for example
    ``plot_benchmarking_surrogate(load_surrogate_record(path))``.
    """
    json_path = Path(path)
    document = json.loads(json_path.read_text(encoding="utf-8"))
    entry = get_benchmark(document["benchmark_key"])
    with np.load(json_path.parent / document["arrays"]) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    methods = tuple(
        SurrogateMethodRecord(
            name=item["name"],
            model_type=item["model_type"],
            stream=_stream_of(item["stream"]),
            models=(),
            training_seconds=float(item["training_seconds"]),
            validation_seconds=float(item["validation_seconds"]),
            stop_reason=LearningStopReason(item["stop_reason"]),
            training_policies={
                key: _from_json_value(value) for key, value in item["training_policies"].items()
            },
            **{array_name: data[f"{item['name']}__{array_name}"] for array_name in _METHOD_ARRAYS},
        )
        for item in document["methods"]
    )
    return SurrogateBenchmarkRecord(
        benchmark=entry,
        benchmark_key=document["benchmark_key"],
        run=int(document["run"]),
        status=document["status"],
        initialization_stream=_stream_of(document["initialization_stream"]),
        holdout_stream=_stream_of(document["holdout_stream"]),
        initialization_evaluations=int(document["initialization_evaluations"]),
        holdout_evaluations=int(document["holdout_evaluations"]),
        holdout_samples=data["holdout_samples"],
        holdout_measures=data["holdout_measures"],
        holdout_labels=data["holdout_labels"],
        methods=methods,
    )


def _run_benchmark_unit(
    entry: BenchmarkDefinition,
    key: str,
    run: int,
    settings: SurrogateStudyOptions,
    checkpoints: IntArray,
    run_folder: Path | None,
    report: Callable[[str], None],
) -> SurrogateBenchmarkRecord:
    """Run every method on one benchmark and run, and return its record (one unit of the study).

    Parameters
    ----------
    entry : BenchmarkDefinition
        Benchmark of the unit.
    key : str
        Its key.
    run : int
        One-based run number.
    settings : SurrogateStudyOptions
        Study settings.
    checkpoints : ndarray of int64
        Requested checkpoint counts.
    run_folder : pathlib.Path or None
        Folder of the record files, or None to write none.
    report : callable
        Receives each progress line.

    Returns
    -------
    SurrogateBenchmarkRecord
        The ``complete`` or ``shape-only`` record.

    Notes
    -----
    The unit builds every generator from ``random_seed`` and the stream identities, so its
    record does not depend on the other units or on an executor. With a run folder, it writes
    the record files with status ``partial`` after each trained method, so a later failure keeps
    the trained methods, and with the final status at the end.
    """
    report(f"Benchmark {key}, run {run}/{settings.number_runs}:")
    init_rng, init_stream = rng_stream_identity(settings.random_seed, key, run, "initialization")
    holdout_rng, holdout_stream = rng_stream_identity(settings.random_seed, key, run, "holdout")
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    dimension = lower.size
    output_count = len(entry.output_names)
    if entry.regime == "all-good-shape-only":
        # No bad design exists, so a classification has nothing to separate.
        report("  Shape-only benchmark: no classification.")
        record = SurrogateBenchmarkRecord(
            benchmark=entry,
            benchmark_key=key,
            run=run,
            status="shape-only",
            initialization_stream=init_stream,
            holdout_stream=holdout_stream,
            initialization_evaluations=0,
            holdout_evaluations=0,
            holdout_samples=np.empty((0, dimension)),
            holdout_measures=np.empty((0, output_count)),
            holdout_labels=np.empty(0, dtype=np.bool_),
            methods=(),
        )
        if run_folder is not None:
            _write_record_files(run_folder, record)
        return record

    # Shared data: initial observations and an independent holdout set, labeled with every
    # output requirement.
    number_initial = settings.number_initial_samples
    number_holdout = settings.number_holdout_samples
    initial = init_rng.uniform(lower, upper, size=(number_initial, dimension))
    initial_measures = _evaluate(entry, initial)
    holdout = holdout_rng.uniform(lower, upper, size=(number_holdout, dimension))
    holdout_measures = _evaluate(entry, holdout)
    lower_limits = np.broadcast_to(entry.desired_output_lower_limit, (output_count,))
    upper_limits = np.broadcast_to(entry.desired_output_upper_limit, (output_count,))
    labels = classify_designs(holdout_measures, lower_limits, upper_limits)
    good = int(np.count_nonzero(labels))
    report(
        f"  {number_initial} initial observations; holdout of {number_holdout} designs: "
        f"{good} good, {number_holdout - good} bad."
    )
    methods: list[SurrogateMethodRecord] = []

    def record_of(status: BenchmarkRecordStatus) -> SurrogateBenchmarkRecord:
        """Return the record of this unit with the trained methods so far.

        Parameters
        ----------
        status : BenchmarkRecordStatus
            Record status.

        Returns
        -------
        SurrogateBenchmarkRecord
            The record.
        """
        return SurrogateBenchmarkRecord(
            benchmark=entry,
            benchmark_key=key,
            run=run,
            status=status,
            initialization_stream=init_stream,
            holdout_stream=holdout_stream,
            initialization_evaluations=number_initial,
            holdout_evaluations=number_holdout,
            holdout_samples=holdout,
            holdout_measures=holdout_measures,
            holdout_labels=labels,
            methods=tuple(methods),
        )

    for method in settings.methods:
        report(
            f"  Training {method} with at most {settings.additional_sample_budget} new "
            "observations..."
        )
        generator, stream = rng_stream_identity(settings.random_seed, key, run, method)
        trained = _train_method(
            method, entry, initial, initial_measures, settings, checkpoints, generator
        )
        # Measure every retained model on the shared holdout set.
        validation_started = time.perf_counter()
        errors = [
            holdout_classification_errors(
                model, _MODEL_TYPES[method], holdout, labels, lower_limits, upper_limits
            )
            for model in trained.models
        ]
        validation_seconds = time.perf_counter() - validation_started
        method_record = SurrogateMethodRecord(
            name=method,
            model_type=_MODEL_TYPES[method],
            stream=stream,
            models=trained.models,
            sample_counts=trained.sample_counts,
            number_evaluations=trained.sample_counts - number_initial,
            checkpoint_budgets=checkpoints,
            training_seconds=trained.training_seconds,
            validation_seconds=validation_seconds,
            stop_reason=trained.stop_reason,
            design_samples=trained.design_samples,
            measures=trained.measures,
            error_rates=np.array([item.error_rate for item in errors]),
            false_positives=np.column_stack([item.false_positives for item in errors]),
            false_negatives=np.column_stack([item.false_negatives for item in errors]),
            false_positive_rates=np.array([item.false_positive_rate for item in errors]),
            false_negative_rates=np.array([item.false_negative_rate for item in errors]),
            training_policies=trained.training_policies,
            trainer_result=trained.trainer_result,
        )
        methods.append(method_record)
        report(
            f"  {method:<8s} {int(trained.sample_counts[-1])} observations "
            f"({trained.stop_reason}), {len(trained.models)} retained models, final holdout "
            f"error {errors[-1].error_rate:.4f}; trained in {trained.training_seconds:.1f} s, "
            f"validated in {validation_seconds:.1f} s."
        )
        if run_folder is not None:
            _write_record_files(run_folder, record_of("partial"))
    record = record_of("complete")
    if run_folder is not None:
        _write_record_files(run_folder, record)
    return record


def _run_recorded_unit(
    key: str,
    run: int,
    settings: SurrogateStudyOptions,
    checkpoints: IntArray,
    run_folder: Path | None,
) -> tuple[SurrogateBenchmarkRecord, tuple[str, ...]]:
    """Run one unit in an executor task and keep its progress lines.

    Parameters
    ----------
    key, run, settings, checkpoints, run_folder
        As in :func:`_run_benchmark_unit`.

    Returns
    -------
    tuple
        The record and its progress lines in order.
    """
    lines: list[str] = []
    record = _run_benchmark_unit(
        BENCHMARK_REGISTRY[key], key, run, settings, checkpoints, run_folder, lines.append
    )
    return record, tuple(lines)


def _rate_text(rate: float) -> str:
    """Return a rate with four decimals, or ``"n/a"`` for NaN.

    Parameters
    ----------
    rate : float
        A rate in ``[0, 1]`` or NaN.

    Returns
    -------
    str
        The formatted rate.
    """
    return "n/a" if math.isnan(rate) else f"{rate:.4f}"


def print_surrogate_summary(records: Sequence[SurrogateBenchmarkRecord]) -> None:
    """Print the holdout class counts and the final result of each method for each record.

    Parameters
    ----------
    records : sequence of SurrogateBenchmarkRecord
        Records of :func:`run_surrogate_sweep` or of :func:`load_surrogate_record`.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each method row reads the final retained model: its observed training rows, the retained
    model count, the stop reason, the error rate, the false-positive and false-negative rates
    (``n/a`` when the class is absent), and the training time in seconds. A shape-only record
    prints one line instead of the holdout and method lines.
    """
    for record in records:
        print(
            f"\n{record.benchmark.display_name} ({record.benchmark_key}), run {record.run}: "
            f"{record.status}"
        )
        if record.status == "shape-only":
            print("  shape-only: every design is good; no method trained.")
            continue
        print(
            f"  holdout of {record.holdout_evaluations} designs: {record.holdout_good_count} "
            f"good, {record.holdout_bad_count} bad"
        )
        print(
            f"  {'Method':<9s} {'Rows':>5s} {'Models':>7s}  {'Stop reason':<21s} {'Error':>8s} "
            f"{'FP rate':>9s} {'FN rate':>9s} {'Train s':>9s}"
        )
        for method in record.methods:
            print(
                f"  {method.name:<9s} {int(method.sample_counts[-1]):>5d} "
                f"{method.sample_counts.size:>7d}  {method.stop_reason!s:<21s} "
                f"{_rate_text(float(method.error_rates[-1])):>8s} "
                f"{_rate_text(float(method.false_positive_rates[-1])):>9s} "
                f"{_rate_text(float(method.false_negative_rates[-1])):>9s} "
                f"{method.training_seconds:>9.1f}"
            )


def run_surrogate_sweep(
    options: SurrogateStudyOptions | None = None,
    *,
    executor: Executor | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SurrogateStudyResult:
    """Train the selected methods on each benchmark and run, measure them, and draw the figures.

    The function runs one unit per benchmark and run, benchmark-major. Each unit prints its
    progress lines, trains every method from the shared initial observations, and measures
    every retained model on the shared holdout set. After each unit, the function draws the
    figures of its record. At the end, it prints the summary table and the elapsed time,
    writes ``study.json``, and shows the figures after the run folder closes.

    Parameters
    ----------
    options : SurrogateStudyOptions, optional
        Study settings. None uses ``SurrogateStudyOptions()``, the full study configuration;
        :data:`FAST_FIRST_RUN` is a reduced one.
    executor : concurrent.futures.Executor, optional
        Runs the units as independent tasks. None (default) runs them one after another in this
        process, and their progress lines appear as the work occurs. With an executor, each task
        records its lines, and this process prints them when the result of the unit arrives, in
        unit order. Each task builds its generators from ``random_seed`` and the stream
        identities, so the records do not depend on the executor. The records travel by
        pickling. The fits are many small Python-level calls that hold the interpreter lock, so
        a :class:`~concurrent.futures.ProcessPoolExecutor` is the useful choice. A recorded run
        keeps only the console of this process; each task writes its own record files.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/benchmarking_surrogate_run_surrogate_sweep/
        <timestamp>`` run folder. A relative path starts at the current folder. The run folder
        receives ``Console Output.txt``; ``<stem>-run-<run>.json`` and ``.npz`` per record;
        ``study.json``; the figures ``<stem>-run-<run>.<fmt>`` (comparison) and
        ``<stem>-run-<run>-results.<fmt>``; and, with ``case_figures``,
        ``<stem>-run-<run>-<method>-n<count>.<fmt>`` per method and retained model. None writes
        no file.
    show_figures : bool, default=True
        Show the summary figures after the run folder closes. Without ``keep_figures``, the call
        waits until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the summary figures open after the call and return them in ``figures``.

    Returns
    -------
    SurrogateStudyResult
        The options, the resolved keys, the records, the run folder, the elapsed time, and the
        kept figures.

    Raises
    ------
    TypeError
        If ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If a trainer or a benchmark rejects its input during the run.

    Notes
    -----
    The options record checks every key and the output index when it is created, so an invalid
    request fails before this function runs and creates no run folder.

    The method records hold these ``training_policies`` entries: the three GP methods
    ``"gaussian_process"`` (``"cross-validated-selection"`` or ``"fixed-squared-exponential"``)
    and, except ``random``, ``"iterations"`` (the resolved trainer rounds); ``bayesian``
    ``"batch_size"`` and ``"acquisition_max_iterations"``; ``top-down`` ``"batch_trial_size"``,
    ``"acquisition_max_iterations"``, ``"individual_limit_cadence"``, and
    ``"pure_exploration_cadence"``; ``svm`` ``"hyperparameter_trials"`` (50 or None),
    ``"search_workers"`` (the workers that ran: 1 with fast fitting), ``"candidate_count"``, and
    ``"iterations"``.

    Each shown or kept benchmark run keeps two summary figures open, so a large selection (for
    example ``benchmark_keys=None``) passes Matplotlib's open-figure warning limit of 20. The
    snapshot figures are saved and closed at once.
    """
    # 1. Settings, output checks, resolved keys, timer.
    settings = SurrogateStudyOptions() if options is None else options
    for name, value in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool")
    keys = _keys_of(settings.benchmark_keys)
    started = time.perf_counter()
    figures: list[Figure] = []
    records: list[SurrogateBenchmarkRecord] = []
    # 2. Run folder.
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "benchmarking_surrogate_run_surrogate_sweep", results_folder=Path(results_folder)
        )
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        # 3. Checkpoints: the initial count plus every stride up to the budget, and the budget.
        budget = settings.additional_sample_budget
        checkpoints = settings.number_initial_samples + np.unique(
            np.append(np.arange(0, budget + 1, settings.checkpoint_stride), budget)
        ).astype(np.int64)
        units = [(key, run) for key in keys for run in range(1, settings.number_runs + 1)]
        draw = settings.create_figures and (run_folder is not None or show_figures or keep_figures)
        try:
            # 4. Units, benchmark-major; 5. the figures of each record after its unit.
            if executor is None:
                for key, run in units:
                    record = _run_benchmark_unit(
                        BENCHMARK_REGISTRY[key],
                        key,
                        run,
                        settings,
                        checkpoints,
                        run_folder,
                        partial(print, flush=True),
                    )
                    records.append(record)
                    if draw:
                        figures.extend(
                            _draw_record(record, settings, run_folder, show_figures or keep_figures)
                        )
            else:
                futures = [
                    executor.submit(_run_recorded_unit, key, run, settings, checkpoints, run_folder)
                    for key, run in units
                ]
                for future in futures:
                    record, lines = future.result()
                    for line in lines:
                        print(line, flush=True)
                    records.append(record)
                    if draw:
                        figures.extend(
                            _draw_record(record, settings, run_folder, show_figures or keep_figures)
                        )
        except BaseException:
            if figures:
                import matplotlib.pyplot as plt

                for figure in figures:
                    plt.close(figure)
            raise
        # 6. Summary table and elapsed time.
        print_surrogate_summary(records)
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        # 7. Study file.
        if run_folder is not None:
            study = {
                "options": {
                    item.name: _json_value(getattr(settings, item.name))
                    for item in fields(settings)
                },
                "benchmark_keys": list(keys),
                "elapsed_seconds": elapsed,
                "records": [
                    f"{_stem(record.benchmark_key)}-run-{record.run}.json" for record in records
                ],
            }
            (run_folder / "study.json").write_text(
                json.dumps(study, allow_nan=False, indent=2), encoding="utf-8"
            )
    # 8. The run folder is closed, so its console log is complete before any window opens.
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
            figures = []
    return SurrogateStudyResult(
        options=settings,
        benchmark_keys=keys,
        records=tuple(records),
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        figures=tuple(figures),
    )


def _draw_record(
    record: SurrogateBenchmarkRecord,
    settings: SurrogateStudyOptions,
    run_folder: Path | None,
    keep: bool,
) -> tuple[Figure, ...]:
    """Draw the figures of one record with the study settings.

    Parameters
    ----------
    record : SurrogateBenchmarkRecord
        Record of one unit.
    settings : SurrogateStudyOptions
        Study settings (output index, formats, case figures).
    run_folder : pathlib.Path or None
        Folder of the saved figures, or None.
    keep : bool
        Keep the summary figures open (shown or kept by the caller).

    Returns
    -------
    tuple of matplotlib.figure.Figure
        The kept summary figures.
    """
    # Matplotlib loads only when the run draws figures.
    import matplotlib.pyplot as plt

    if TYPE_CHECKING or __package__:
        from .benchmarking_surrogate_figures import plot_benchmarking_surrogate
    else:
        from benchmarking_surrogate_figures import plot_benchmarking_surrogate
    with plt.ioff():
        return plot_benchmarking_surrogate(
            record,
            output_index=settings.output_index,
            save_folder=run_folder,
            figure_formats=settings.figure_formats,
            case_figures=settings.case_figures and run_folder is not None,
            keep_figures=keep,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the surrogate study, record it below RESULTS in the current folder, and show "
            "its comparison and results figures."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the reduced configuration of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="write no file: no run folder, console log, record file, or figure file",
    )
    parser.add_argument(
        "--no-show", action="store_true", help="do not display the figures at the end of the run"
    )
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records of
    # the trainers while they run.
    logging.basicConfig(level=logging.INFO)
    run_surrogate_sweep(
        FAST_FIRST_RUN if arguments.fast_first_run else None,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
