"""Train and query support-vector classifiers for active learning.

Classify designs by inclusive response limits and return labels with signed decision scores.
Candidates near zero decision score lie near the fitted classification boundary.
A one-class model supports initialization when all observed labels are the same.

A support-vector machine fits a boundary using selected training points called support
vectors.
A signed decision score indicates the predicted side of that boundary; its magnitude is
not necessarily geometric distance.
A one-class model learns the region occupied by observations when only one label is
available.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import numpy as np

from designopt.core import BottomUpMapping
from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.validation import is_binary_label_array
from designopt.surrogate.active_learning import (
    uniform_design_box_sampler,
)
from designopt.surrogate.fitting import FitMetadataPolicy, observation_weights
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _chosen_measure,
    _draw_box_sample,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _initial_evaluation_count,
    _initial_novel_sample,
    _is_final_round,
    _learning_run_options,
    _remaining_evaluations,
    _response_limits,
    _stable_unique_rows,
    _use_performance,
    _validated_evaluation_ledger,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _capture_model_snapshot,
    _RoundHistory,
)
from designopt.surrogate.logging_options import ProgressLog
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import _real_numeric_array


def _binary_labels(value: object) -> BoolArray:
    """Convert finite binary labels to a Boolean vector.

    Parameters
    ----------
    value : array_like
        Boolean values or finite numeric 0/1 values of any shape.

    Returns
    -------
    ndarray of bool, shape (n_labels,)
        Flattened labels. A numeric 1 becomes True and a numeric 0 becomes False.

    Raises
    ------
    ValueError
        If any value is missing (NaN), infinite, or not 0/1. A signed encoding such
        as -1/+1 is an error, so a label is never guessed.
    """
    if not is_binary_label_array(value):
        raise ValueError("labels must contain boolean or finite 0/1 values")
    return np.asarray(value, dtype=np.bool_).reshape(-1)


@dataclass(frozen=True, slots=True, eq=False)
class ClassificationPrediction(ImmutableArrayRecord):
    """Predicted Boolean labels and signed decision-boundary distances.

    Parameters
    ----------
    labels : array_like of bool or 0/1, shape (n_sample,)
        Predicted class labels; ``True`` denotes a design satisfying selected
        inclusive measure limits. The record stores a flattened Boolean copy.
    boundary_distance : array_like of float, shape (n_sample,)
        Finite classifier decision scores. Values closest to zero are most
        uncertain; their absolute scale is estimator dependent. The record stores a
        flattened float64 copy.

    Raises
    ------
    ValueError
        If a label is not Boolean or finite 0/1, if a score is not real, NaN, or
        infinite, or if the label and score counts differ.

    Notes
    -----
    The score is a classifier decision value, not necessarily distance in coordinate
    units. Boolean labels contain only True or False. The record prevents field reassignment
    and protects independent array copies against ordinary writes. This result is
    immutable through its public fields.
    """

    labels: BoolArray
    boundary_distance: FloatArray

    def __post_init__(self) -> None:
        """Normalize aligned label/score vectors and reject NaN or infinite scores."""
        labels = _binary_labels(self.labels)
        distance = _real_numeric_array(self.boundary_distance, "boundary_distance").reshape(-1)
        if distance.shape != labels.shape or np.any(~np.isfinite(distance)):
            raise ValueError("classification labels and distances must be finite and aligned")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "boundary_distance", distance)
        ImmutableArrayRecord.__post_init__(self)


def validate_classification_batch(
    prediction: ClassificationPrediction, expected_rows: int
) -> ClassificationPrediction:
    """Validate one classifier label and distance for each requested design.

    Parameters
    ----------
    prediction : ClassificationPrediction
        Classifier response. Its fields are immutable (cannot be changed).
    expected_rows : int
        Nonnegative number of requested query rows. Zero is valid.

    Returns
    -------
    ClassificationPrediction
        The same prediction object, unchanged.

    Raises
    ------
    ValueError
        If ``prediction`` is not a :class:`ClassificationPrediction` or does not hold
        ``expected_rows`` labels.
    """
    if not isinstance(prediction, ClassificationPrediction) or prediction.labels.shape != (
        expected_rows,
    ):
        raise ValueError("classification_batch must match query rows")
    return prediction


class ClassificationModel(Protocol):
    """Classifier protocol retaining sample-major training data and signed predictions.

    Sample-major data contains one row per design. A Python Protocol specifies required
    attributes and methods without requiring inheritance. Matching these members is
    called structural typing.
    """

    @property
    def design_samples(self) -> FloatArray:
        """Return fitted finite designs with shape ``(n_sample, n_design)``.

        Returns
        -------
        numpy.ndarray
            Sample-major (one row per sample) design matrix retained by the fitted classifier.
        """
        ...

    @property
    def labels(self) -> BoolArray:
        """Return one stored Boolean class label per training design.

        Returns
        -------
        numpy.ndarray
            Boolean vector with shape ``(n_sample,)`` aligned with :attr:`design_samples`.
        """
        ...

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Classify sample-major designs and return labels plus signed scores.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite design matrix with shape ``(n_query, n_design)``.

        Returns
        -------
        ClassificationPrediction
            Boolean labels and finite signed decision scores for every query row.

        Notes
        -----
        Sample-major means one row per design. Decision scores indicate the predicted
        side of the fitted boundary.
        """
        ...


class ClassificationTrainer(Protocol):
    """Train a classifier while retaining one- and two-class options.

    The trainer is a function or callable object supplied to fit the model.
    A Python Protocol specifies its call interface without requiring inheritance.
    Matching that interface by available methods is structural typing.
    """

    def __call__(
        self,
        design_samples: FloatArray,
        labels: BoolArray,
        two_class_options: Mapping[str, object] | None,
        one_class_options: Mapping[str, object] | None,
    ) -> ClassificationModel:
        """Fit and return a classifier using optional two-/one-class estimator options.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite training designs, one row per sample, with ``n_samples >= 1``.
        labels : ndarray of bool, shape (n_samples,)
            Training labels. All labels can be equal; a trainer then fits a one-class
            model.
        two_class_options, one_class_options : mapping or None
            Estimator options passed unchanged from the workflow.

        Returns
        -------
        ClassificationModel
            Fitted classifier that retains ``design_samples`` and ``labels``.
        """
        ...


@dataclass(slots=True)
class SklearnSvmClassifier:
    """Typed adapter around a locally imported sklearn ``SVC`` or ``OneClassSVM``.

    Parameters
    ----------
    estimator : sklearn-compatible estimator
        Fitted estimator providing ``decision_function`` and, for two classes,
        ``predict``.
    design_samples : ndarray, shape (n_sample, n_design)
        Finite real training designs with at least one row. The adapter stores a
        float64 copy.
    labels : array_like of bool or 0/1, shape (n_sample,)
        Training labels, one per design row. The adapter stores a Boolean copy.
    one_class_label : bool, optional
        Class represented by a one-class estimator; ``None`` selects normal
        two-class prediction semantics.

    Raises
    ------
    ValueError
        If ``design_samples`` is not a finite real matrix with at least one row, if a
        label is not Boolean or finite 0/1, if the label count differs from the row
        count, or if ``one_class_label`` differs from a stored training label.

    Notes
    -----
    An adapter presents a common interface around another estimator. SVC means
    support-vector classification. OneClassSVM fits the region occupied by one observed
    class. Support vectors are training points that define its fitted boundary.
    """

    estimator: object
    design_samples: FloatArray
    labels: BoolArray
    one_class_label: bool | None = None

    def __post_init__(self) -> None:
        """Validate/copy aligned training data and one-class label consistency."""
        samples = _real_numeric_array(self.design_samples, "design_samples")
        labels = _binary_labels(self.labels)
        if (
            samples.ndim != 2
            or samples.shape[0] == 0
            or labels.shape != (samples.shape[0],)
            or np.any(~np.isfinite(samples))
        ):
            raise ValueError("classifier training data must be finite and sample-major")
        if self.one_class_label is not None and not np.all(labels == self.one_class_label):
            raise ValueError("one_class_label must match every stored training label")
        self.design_samples = samples.copy()
        self.labels = labels.copy()

    @property
    def is_one_class(self) -> bool:
        """Whether this adapter uses a one-class decision-function convention.

        Returns
        -------
        bool
            ``True`` when :attr:`one_class_label` identifies the sole class
            represented during fitting.

        Notes
        -----
        A one-class estimator learns the region occupied by observations of the sole
        available class.
        """
        return self.one_class_label is not None

    def decision_function(self, designs: FloatArray) -> FloatArray:
        """Return positive-for-True signed scores for public boundary plotting.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the training width.

        Returns
        -------
        ndarray of shape (n_samples,)
            Finite decision scores. A positive score predicts True and a negative score
            predicts False, for two-class and one-class fits alike.

        Raises
        ------
        ValueError
            If ``designs`` is not a finite matrix with the training width.

        Notes
        -----
        A one-class estimator scores its own class as positive. When the sole class is
        False, the method negates the score, so the sign always points toward True. A
        plot of the zero level then separates the predicted labels.

        A decision score indicates the predicted boundary side. Its magnitude is not
        necessarily geometric distance.
        """
        prediction = self.predict(designs)
        score = prediction.boundary_distance
        return -score if self.one_class_label is False else score

    @property
    def support_vectors_(self) -> FloatArray:
        """Return support vectors in original training-design coordinates.

        Returns
        -------
        ndarray of shape (n_support, n_dimensions)
            Finite copies of the training rows that the estimator reports in
            ``support_``. An estimator that reports no ``support_`` indices gives an
            empty ``(0, n_dimensions)`` matrix.

        Notes
        -----
        Support vectors are the selected training points that define the fitted
        support-vector machine boundary.
        """
        estimator = cast(Any, self.estimator)
        indices = getattr(estimator, "support_", None)
        if indices is None and hasattr(estimator, "steps"):
            indices = getattr(estimator.steps[-1][1], "support_", None)
        if indices is None:
            return np.empty((0, self.design_samples.shape[1]))
        return self.design_samples[np.asarray(indices, dtype=np.int64)].copy()

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Classify finite sample-major designs using estimator decision scores.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite query matrix, one row per design (sample-major), with the same
            number of columns as the retained training designs. Zero rows are valid.

        Returns
        -------
        ClassificationPrediction
            One Boolean label and finite decision score per query row. For a
            one-class fit, nonnegative scores select ``one_class_label``.

        Raises
        ------
        ValueError
            If ``designs`` is not a finite matrix with the training width, or the
            estimator returns non-finite scores or non-binary labels.

        Notes
        -----
        For one-class fits, a nonnegative score maps to ``one_class_label``;
        otherwise sklearn's two-class prediction is converted to Boolean.
        """
        samples = _real_numeric_array(designs, "designs")
        if samples.ndim != 2 or samples.shape[1] != self.design_samples.shape[1]:
            raise ValueError("designs must match the classifier training dimension")
        if np.any(~np.isfinite(samples)):
            raise ValueError("designs must be finite")
        if samples.shape[0] == 0:
            return ClassificationPrediction(np.empty(0, dtype=bool), np.empty(0))
        decision_function = cast(Any, self.estimator).decision_function
        distance = _real_numeric_array(decision_function(samples), "boundary_distance").reshape(-1)
        if self.one_class_label is not None:
            predicted = np.where(distance >= 0, self.one_class_label, not self.one_class_label)
        else:
            predicted = _binary_labels(cast(Any, self.estimator).predict(samples))
        return validate_classification_batch(
            ClassificationPrediction(predicted, distance), samples.shape[0]
        )


def train_svm_classifier(
    design_samples: FloatArray,
    labels: BoolArray,
    *,
    two_class_options: Mapping[str, object] | None = None,
    one_class_options: Mapping[str, object] | None = None,
    sample_weight: FloatArray | None = None,
    fit_metadata: FitMetadataPolicy | None = None,
) -> SklearnSvmClassifier:
    """Train a scikit-learn support-vector machine (SVM), including a one-class bootstrap case.

    Parameters
    ----------
    design_samples : ndarray, shape (n_sample, n_design)
        Finite training designs.
    labels : array-like of bool, shape (n_sample,)
        Desired inclusive-limit classification labels.
    two_class_options, one_class_options : mapping, optional
        Estimator keyword overrides for ``SVC`` and ``OneClassSVM``.
        Both default to ``kernel="rbf"`` and ``gamma="scale"``. Two-class fitting
        supplies ``class_weight="balanced"``; one-class fitting supplies ``nu=0.05``.
    sample_weight : ndarray of shape (n_sample,), optional
        Nonnegative aligned observation weights.
    fit_metadata : FitMetadataPolicy, optional
        Scoped estimator fit keywords, separate from constructor controls.

    Returns
    -------
    SklearnSvmClassifier
        Fitted adapter retaining copies of input data. A uniform label vector
        uses ``OneClassSVM`` and remembers which Boolean class it represents.

    Raises
    ------
    ValueError
        If designs and labels are not finite, aligned sample-major data (one row per
        sample), or the labels are not binary.

    Notes
    -----
    If both labels occur, fit a support-vector classification estimator. If only one
    label occurs, fit a one-class estimator and retain the represented Boolean label.

    A support-vector machine fits a separating boundary using selected observations
    called support vectors.
    The one-class initialization fits the region occupied by available observations
    before both Boolean labels have been seen. Balanced class weights scale class penalties
    inversely with training-label frequency, giving rarer labels greater per-row influence.
    With default unit observation weights and ideal optimization, nu sets two fraction bounds.
    It bounds the training-error fraction above and the support-vector fraction below.
    These fitting bounds do not certify unseen-design accuracy.
    The radial basis function (RBF) kernel decreases similarity with squared coordinate distance.
    The scale setting chooses its coefficient from training-coordinate variance and input width.
    Option mappings store parameter names as keys and their settings as values.
    """

    from sklearn.svm import SVC, OneClassSVM

    samples = _real_numeric_array(design_samples, "design_samples")
    target = _binary_labels(labels)
    if (
        samples.ndim != 2
        or samples.shape[0] == 0
        or target.shape != (samples.shape[0],)
        or np.any(~np.isfinite(samples))
    ):
        raise ValueError("classification training data must be finite and sample-major")
    weights = observation_weights(sample_weight, samples.shape[0])
    metadata = (fit_metadata or FitMetadataPolicy()).subset(
        np.arange(samples.shape[0]), samples.shape[0]
    )
    unique = np.unique(target)
    if unique.size == 1:
        options: dict[str, Any] = {"kernel": "rbf", "gamma": "scale", "nu": 0.05}
        if one_class_options is not None:
            options.update(cast(dict[str, Any], dict(one_class_options)))
        estimator = OneClassSVM(**options)
        estimator.fit(samples, **metadata.keywords(estimator, weights))
        return SklearnSvmClassifier(estimator, samples, target, bool(unique[0]))
    options = {"kernel": "rbf", "gamma": "scale", "class_weight": "balanced"}
    if two_class_options is not None:
        options.update(cast(dict[str, Any], dict(two_class_options)))
    estimator = SVC(**options)
    estimator.fit(samples, target, **metadata.keywords(estimator, weights))
    return SklearnSvmClassifier(estimator, samples, target)


def _default_classifier_trainer(
    design_samples: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> ClassificationModel:
    """Delegate to the built-in sklearn trainer while satisfying the protocol.

    Parameters
    ----------
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Finite training designs.
    labels : ndarray of bool, shape (n_samples,)
        Training labels.
    two_class_options, one_class_options : mapping or None
        Estimator keyword overrides for :func:`train_svm_classifier`.

    Returns
    -------
    ClassificationModel
        The fitted :class:`SklearnSvmClassifier`.

    Notes
    -----
    The function forwards the same arguments to :func:`train_svm_classifier`, with
    unit observation weights and no fit metadata. The protocol is the required calling
    interface, independent of a particular trainer class.
    """
    return train_svm_classifier(
        design_samples,
        labels,
        two_class_options=two_class_options,
        one_class_options=one_class_options,
    )


@dataclass(frozen=True, slots=True)
class SvmActiveLearningOptions:
    """Validated immutable support-vector machine (SVM) active-learning configuration.

    Integer controls set initial/batch sampling and duplicate retry budgets;
    ``measure_choice`` selects performance or physical output columns, while
    ``initial_region_growth`` expands a supplied initial sampling box.

    Parameters
    ----------
    iterations : int, default=30
        Nonnegative number of active-learning rounds.
    number_initial_evaluations : int, default=10
        Positive number of initial designs requested without an initial model.
    measure_choice : str or int, default="performance"
        Response group that determines labels: ``"performance"`` (or ``1``) or
        ``"physical-feasibility"`` (or ``2``).
    initial_region_growth : float, default=0.1
        Nonnegative finite fraction used to grow a supplied initial region.
    candidate_count : int, default=1000
        Positive candidate-pool size of each round.
    number_new_samples_per_iteration : int, default=1
        Positive maximum number of designs evaluated in each round.
    duplicate_retry_multiplier : int, default=10
        Positive factor that sets the retry-pool size
        ``candidate_count * duplicate_retry_multiplier``.

    Raises
    ------
    ValueError
        If an integer control has the wrong type or sign, ``initial_region_growth`` is
        negative or not finite, or ``measure_choice`` names no response group.

    Notes
    -----
    Immutable means the saved settings cannot be reassigned. A retry budget limits
    additional candidate sampling after duplicate proposals.
    """

    iterations: int = 30
    number_initial_evaluations: int = 10
    measure_choice: str | int = "performance"
    initial_region_growth: float = 0.1
    candidate_count: int = 1_000
    number_new_samples_per_iteration: int = 1
    duplicate_retry_multiplier: int = 10

    def __post_init__(self) -> None:
        """Validate integer budgets, finite region growth, and measure selection."""
        for name, value, allow_zero in (
            ("iterations", self.iterations, True),
            ("number_initial_evaluations", self.number_initial_evaluations, False),
            ("candidate_count", self.candidate_count, False),
            (
                "number_new_samples_per_iteration",
                self.number_new_samples_per_iteration,
                False,
            ),
            ("duplicate_retry_multiplier", self.duplicate_retry_multiplier, False),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < int(not allow_zero):
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be a {qualifier} integer")
        if not np.isfinite(self.initial_region_growth) or self.initial_region_growth < 0:
            raise ValueError("initial_region_growth must be nonnegative and finite")
        _use_performance(self.measure_choice)


@dataclass(frozen=True, slots=True, eq=False)
class SvmActiveLearningIteration(ImmutableArrayRecord):
    """One uncertainty-ranked candidate batch and its optional model update.

    Parameters
    ----------
    iteration : int
        One-based round number.
    model_before_update : ClassificationModel or None
        Deep copy of the pre-update classifier when the snapshot policy keeps it.
    candidate_designs : ndarray of shape (n_candidates, n_dimensions)
        Candidate pool scored in this round. After a duplicate retry, this is the
        larger retry pool. Empty when ``retain_candidates`` is false.
    candidate_uncertainty : ndarray of shape (n_candidates,)
        Absolute decision score of each candidate, in pool order. Empty when
        ``retain_candidates`` is false.
    evaluated_designs : ndarray of shape (n_evaluated, n_dimensions)
        Designs evaluated in this round, after novelty filtering and budget
        truncation. Empty when the round found no eligible design.
    performance, physical_feasibility : ndarray or None
        Bottom-up response groups of the evaluated designs. None when the mapping did
        not return the group or the round evaluated nothing.
    labels : ndarray of bool, shape (n_evaluated,)
        Labels of the evaluated designs.
    mapping_metadata : object or None
        Bottom-up mapping metadata of the evaluation.
    used_duplicate_retry : bool
        True when the first pool held no eligible design and the round drew a pool of
        ``candidate_count * duplicate_retry_multiplier`` rows.
    model_parameters_before_update : object or None
        Pre-update parameter snapshot when the snapshot policy keeps it.

    Notes
    -----
    Candidate uncertainty is the absolute signed decision score, so smaller values are
    nearer the current classifier boundary. Empty evaluated designs indicate that no
    distinct replacement candidate was found or that the budget left no evaluation.

    Decision scores indicate the predicted side of the boundary. Their magnitudes need
    not be distances in design coordinates.
    """

    iteration: int
    model_before_update: ClassificationModel | None
    candidate_designs: FloatArray
    candidate_uncertainty: FloatArray
    evaluated_designs: FloatArray
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    labels: BoolArray
    mapping_metadata: object | None
    used_duplicate_retry: bool
    model_parameters_before_update: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SvmActiveLearningResult(ImmutableArrayRecord):
    """Final support-vector machine (SVM) classifier, training data, and round trace.

    Parameters
    ----------
    model : ClassificationModel or None
        Final classifier. None when initialization found no eligible design.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        All training designs: the initial or resumed designs, then the designs of each
        round in evaluation order.
    labels : ndarray of bool, shape (n_samples,)
        Training labels paired with ``design_samples``.
    performance_measures, physical_feasibility_measures : ndarray or None
        Accumulated response groups of every design evaluated in this run. None when
        any evaluation lacked the group, or when the run resumed an ``initial_model``,
        whose responses are unknown.
    lower_limits, upper_limits : ndarray of shape (n_measures,)
        Inclusive limits. After any evaluation, they hold one entry per evaluated
        output.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Designs evaluated by initialization. Empty after a resumed model.
    initial_evaluation : BottomUpEvaluation
        Mapping outputs of the initial designs.
    options : SvmActiveLearningOptions
        Validated sampling and budget options.
    initial_rng_state : mapping
        Random-generator state before the first draw.
    iterations : tuple of SvmActiveLearningIteration
        Retained round records. Empty when ``retain_trace`` is false.
    evaluated_rows : int
        New expensive evaluations in this run, including initialization.
    stop_reason : LearningStopReason
        The rule that stopped the run.
    model_fits : int
        Initial and update fits in this run.
    effective_options : LearningRunOptions or None
        Effective shared stop controls and route options.
    completed_rounds : int
        Rounds that evaluated at least one design and refitted the classifier.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions)
        Distinct known coordinates: the supplied ledger, the training designs, and
        every evaluated design.
    final_checkpoint : SvmActiveLearningIteration or None
        Record of the final round with its pre-update state.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.

    Notes
    -----
    The trace is the sequence of saved training-round records. Generator state records
    the random source before training, so a run can be reproduced. The model is None
    when initialization finds no eligible design. The evaluation ledger retains
    previously evaluated coordinates independently of classifier training data; it
    contains no response measurements. ``final_checkpoint`` holds the record of the
    final round, with its pre-update state, when final state retention is enabled,
    including streamed runs. Metrics-only mode, ``retain_final=False``, or a run without
    learning rounds leaves it None.
    ``completed_rounds`` counts rounds that evaluated at least one design and refitted the
    classifier, also when the trace is not retained. A round that found no novel design
    keeps its record but does not count. ``stop_reason`` names the rule that stopped the
    run. ``elapsed_seconds`` is the wall-clock time of the whole call, including
    initialization; it is None only in a record that a caller built directly.
    """

    model: ClassificationModel | None
    design_samples: FloatArray
    labels: BoolArray
    performance_measures: FloatArray | None
    physical_feasibility_measures: FloatArray | None
    lower_limits: FloatArray
    upper_limits: FloatArray
    initial_designs: FloatArray
    initial_evaluation: BottomUpEvaluation
    options: SvmActiveLearningOptions
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[SvmActiveLearningIteration, ...]
    evaluated_rows: int = 0
    stop_reason: LearningStopReason = LearningStopReason.ITERATIONS_COMPLETED
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    completed_rounds: int = 0
    evaluation_ledger: FloatArray = field(default_factory=lambda: np.empty((0, 0)))
    final_checkpoint: SvmActiveLearningIteration | None = None
    elapsed_seconds: float | None = None


def classify_designs(
    measures: FloatArray,
    lower_limits: object = -np.inf,
    upper_limits: object = np.inf,
) -> BoolArray:
    """Classify rows that lie inclusively within every measure limit.

    Parameters
    ----------
    measures : array-like, shape (n_sample, n_measure)
        Real response values without NaN; a vector is interpreted as one measure.
        Negative infinity can mark an inactive upper-bound response. Positive
        infinity marks a rejected design independently of disabled bounds.
    lower_limits, upper_limits : scalar or array-like
        Broadcastable inclusive limits. ``NaN`` is an unavailable-bound
        marker and becomes ``-inf``/``+inf`` respectively.

    Returns
    -------
    ndarray of bool, shape (n_sample,)
        ``True`` only when all measure values satisfy both limits.

    Raises
    ------
    ValueError
        If the measures are not real, contain NaN, or are not a vector or matrix, a
        limit cannot broadcast to the output width, or a lower limit exceeds its upper
        limit.

    Notes
    -----
    Broadcast lower and upper limits across response rows. Require every output to
    satisfy both inclusive bounds. Negative infinity satisfies an upper-only
    requirement but violates a finite lower bound. Reject any row containing
    positive infinity, including when all bounds are disabled.

    Broadcasting repeats scalar or per-output limits across rows.
    NaN means not a number; here it marks an unavailable bound rather than a failed
    response.
    """

    values = _real_numeric_array(measures, "measures")
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or np.any(np.isnan(values)):
        raise ValueError("measures must be a real sample-major matrix without NaN")
    lower = np.broadcast_to(
        _real_numeric_array(lower_limits, "lower_limits"), (values.shape[1],)
    ).copy()
    upper = np.broadcast_to(
        _real_numeric_array(upper_limits, "upper_limits"), (values.shape[1],)
    ).copy()
    lower[np.isnan(lower)] = -np.inf
    upper[np.isnan(upper)] = np.inf
    if np.any(lower > upper):
        raise ValueError("lower_limits must not exceed upper_limits")
    return np.asarray(
        np.all((values >= lower) & (values <= upper) & ~np.isposinf(values), axis=1),
        dtype=bool,
    )


def _append_optional(
    current: FloatArray | None,
    new: FloatArray | None,
) -> FloatArray | None:
    """Append optional sample-major measures only when both histories exist.

    Parameters
    ----------
    current : ndarray of shape (n_current, n_outputs) or None
        Accumulated response history, one row per sample.
    new : ndarray of shape (n_new, n_outputs) or None
        Responses of the current round.

    Returns
    -------
    ndarray of shape (n_current + n_new, n_outputs) or None
        The stacked history. None when either input is None, so a group that one
        evaluation lacked stays unavailable instead of becoming a partial history.
    """
    if current is None or new is None:
        return None
    return np.vstack((current, new))


def _limits_for_width(
    lower: FloatArray, upper: FloatArray, width: int
) -> tuple[FloatArray, FloatArray]:
    """Broadcast the classification limits to the width of the evaluated measures.

    Parameters
    ----------
    lower, upper : ndarray
        Current limit vectors, of length one or ``width``.
    width : int
        Number of evaluated output columns.

    Returns
    -------
    tuple of ndarray
        New lower and upper limit vectors of length ``width``.

    Raises
    ------
    ValueError
        If a limit vector has neither one entry nor one entry per evaluated output.
    """
    try:
        return np.broadcast_to(lower, width).copy(), np.broadcast_to(upper, width).copy()
    except ValueError as error:
        raise ValueError("evaluated measure count does not match the supplied limits") from error


def _nearest_boundary_rows(
    model: ClassificationModel,
    candidates: FloatArray,
    known: FloatArray,
    allow_repeats: bool,
    count: int,
) -> tuple[FloatArray, FloatArray]:
    """Rank candidates by absolute decision score and keep the nearest eligible rows.

    Parameters
    ----------
    model : ClassificationModel
        Current classifier.
    candidates : ndarray of shape (n_candidates, n_dimensions)
        Validated candidate pool.
    known : ndarray of shape (n_known, n_dimensions)
        Evaluation ledger.
    allow_repeats : bool
        Keep known and repeated candidates when true.
    count : int
        Maximum number of selected rows.

    Returns
    -------
    uncertainty : ndarray of shape (n_candidates,)
        Absolute decision score of each candidate, in pool order.
    selected : ndarray of shape (n_selected, n_dimensions)
        Up to ``count`` eligible rows in increasing absolute score. Ties keep pool order.

    Raises
    ------
    ValueError
        If ``model.predict`` does not return a :class:`ClassificationPrediction` with
        one row per candidate.

    Notes
    -----
    A small absolute decision score means the classifier is uncertain about the label.
    Removing known rows after ranking keeps a known nearest row from hiding a novel row.
    """
    prediction = validate_classification_batch(model.predict(candidates), candidates.shape[0])
    uncertainty = np.abs(prediction.boundary_distance)
    ranked = candidates[np.argsort(uncertainty, kind="stable")]
    return uncertainty, _eligible_evaluation_rows(ranked, known, allow_repeats)[:count]


def train_svm_active(
    bottom_up_mapping: BottomUpMapping | Callable[[FloatArray], object],
    design_space: Box,
    lower_limits: object = -np.inf,
    upper_limits: object = 0.0,
    *,
    iterations: int = 30,
    number_initial_evaluations: int = 10,
    measure_choice: str | int = "performance",
    initial_model: ClassificationModel | None = None,
    classifier_trainer: ClassificationTrainer = _default_classifier_trainer,
    two_class_options: Mapping[str, object] | None = None,
    one_class_options: Mapping[str, object] | None = None,
    initial_region: Box | None = None,
    initial_region_growth: float = 0.1,
    candidate_count: int = 1_000,
    number_new_samples_per_iteration: int = 1,
    initial_sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    initial_sampling_options: Mapping[str, object] | None = None,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    duplicate_retry_multiplier: int = 10,
    logging_level: int | str | None = "info",
    logger: logging.Logger | None = None,
    rng: np.random.Generator | int | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    retain_candidates: bool = True,
    trace_sink: Callable[[SvmActiveLearningIteration], None] | None = None,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    maximum_no_progress_rounds: int = 1,
    retain_trace: bool = True,
) -> SvmActiveLearningResult:
    """Train a classifier by repeatedly sampling nearest its decision boundary.

    The default trainer uses the required scikit-learn dependency. Supplying a
    ``classifier_trainer`` keeps the complete workflow independent of the training implementation.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluates selected designs to performance/physical measure matrices.
    design_space : Box
        Inclusive candidate domain.
    lower_limits, upper_limits : scalar or array-like
        Inclusive selected-measure limits; defaults classify ``<= 0`` designs.
    iterations : int, default=30
        Nonnegative number of active-learning rounds.
    number_initial_evaluations : int, default=10
        Positive number of initial designs requested when no initial model is
        supplied.
    candidate_count : int, default=1000
        Positive number of candidates scored in each standard round.
    measure_choice : str or int, default="performance"
        Select performance/solution measures (``1``) or physical-feasibility
        measures (``2``) for classification. Preserve both available response
        groups and metadata. Only the selected group determines fitted labels.
    initial_model : ClassificationModel, optional
        Existing classifier/data; skips initial mapping evaluation.
    classifier_trainer : ClassificationTrainer
        Injectable two-/one-class training route.
    two_class_options, one_class_options : mapping, optional
        Option data passed unchanged to ``classifier_trainer`` for every
        two-class or one-class fit.
    initial_region : Box, optional
        Equal-dimensional region used for initial sampling after growth and
        clipping within ``design_space``.
    initial_region_growth : float, default=0.1
        Nonnegative fraction used to grow ``initial_region``.
    number_new_samples_per_iteration : int, default=1
        Positive maximum number of distinct candidates selected in each round. The candidates
        with the smallest absolute boundary distance, which are the most uncertain, come first.
    initial_sampling_function, sampling_function : BoxSamplingFunction, optional
        Initial-design and per-round candidate generators, respectively.
    initial_sampling_options, sampling_options : mapping, optional
        Keyword arguments forwarded to the corresponding sampling function.
    duplicate_retry_multiplier : int, default=10
        Positive factor multiplying ``candidate_count`` when the first selected
        batch contains no eligible design. The retry pool has
        ``candidate_count * duplicate_retry_multiplier`` rows.
    logging_level : int, str, or None, default="info"
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger; defaults to a module-level logger.
    rng : numpy.random.Generator | int | None
        Random source whose initial state is saved in the result. An integer seed creates a
        new generator through ``numpy.random.default_rng``; None draws fresh operating-system
        entropy.
    allow_repeated_evaluations : bool, default=False
        Exclude already observed designs, including duplicate initial rows.
        Set True to retain repeated observations, including duplicates within a batch.
    initial_evaluation_ledger : ndarray, shape (n_known, n_design), optional
        Finite coordinates of earlier evaluations, including exterior history. Exclude these
        designs unless repeats are enabled. Coordinates do not supply training labels.
    max_evaluations : int, optional
        Limit new expensive evaluations, including initialization rows. Do not count
        resumed observations. Truncate the final batch to the remaining budget.
    maximum_model_fits : int, optional
        Cap initial and update fits. None permits all configured iterations.
    maximum_no_progress_rounds : int, default=1
        Consecutive rounds without a novel design, after the duplicate retry, that
        stop the run with ``no_novel_designs``.
    retain_trace : bool, default=True
        Store every completed SvmActiveLearningIteration in the result.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Controls full, checkpoint, parameter-only, or absent model snapshots.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of
        each mode.
    retain_candidates : bool, default=True
        Retain candidate designs and scores in each iteration record. A retained
        trace then stores about ``8 * candidate_count * (n_dimensions + 1)`` bytes per
        round, and a retry round stores ``duplicate_retry_multiplier`` times more.
    trace_sink : callable, optional
        Receive each completed trace record as it completes. Set
        ``retain_trace=False`` to stream records without storing them.

    Returns
    -------
    SvmActiveLearningResult
        Final classifier, all designs/labels/measures, and one trace record per
        round. ``completed_rounds`` counts the rounds that refitted the classifier, and
        ``elapsed_seconds`` holds the wall-clock time of the call.
        The selection policy prefers smallest absolute decision score.
        If three initial proposal batches contain no eligible rows, return model
        None, empty training data, and stop_reason="no_novel_designs". Return the
        coordinate ledger even when initialization cannot produce a model.

    Raises
    ------
    ValueError
        If configuration, sampling/classifier batches or mapping outputs are invalid.

    Notes
    -----
    Rank candidate designs by the absolute decision score and select eligible rows
    nearest zero. Evaluate actual measures, classify them against inclusive limits, and
    refit. If every proposal is known, use the configured retry budget before
    no-progress stopping. Filter initialization before physical evaluation; an eligible
    partial batch is sufficient. Skipped coordinates consume no evaluation budget.

    Exact coordinates identify known designs. Nearby coordinates remain distinct.
    A coordinate ledger records past evaluations without inventing missing labels.

    Physical truth can contain signed-infinity requirement signals, but cannot
    contain NaN. Negative infinity is neutral for an upper-only requirement.
    Positive infinity in selected measures rejects that design even without bounds.
    The classifier fits Boolean labels rather than infinite numerical responses.

    The trainer is a function supplied by the caller. A mapping stores option names and
    their values.
    A decision score indicates the predicted boundary side; its magnitude need not be a
    coordinate distance.
    Current bounds constrain new proposals. Historical model and ledger rows can cover
    a broader domain, because narrowing proposals does not invalidate prior observations.
    A snapshot is a saved independent copy of model state. A checkpoint saves that state
    at selected rounds.
    The trace stores completed-round records; a trace sink receives each record as it
    completes.
    """

    started = time.perf_counter()
    options = SvmActiveLearningOptions(
        iterations,
        number_initial_evaluations,
        measure_choice,
        initial_region_growth,
        candidate_count,
        number_new_samples_per_iteration,
        duplicate_retry_multiplier,
    )
    policy = snapshot_policy or ActiveLearningSnapshotPolicy()
    retry_count = candidate_count * duplicate_retry_multiplier
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    effective = _learning_run_options(
        iterations,
        candidate_count,
        max_evaluations=max_evaluations,
        maximum_model_fits=maximum_model_fits,
        allow_repeated_evaluations=allow_repeated_evaluations,
        maximum_no_progress_rounds=maximum_no_progress_rounds,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "two_class_options": dict(two_class_options or {}),
            "one_class_options": dict(one_class_options or {}),
            "snapshot_policy": policy,
            "retain_candidates": retain_candidates,
            "duplicate_retry_multiplier": duplicate_retry_multiplier,
            "retry_candidate_count": retry_count,
        },
    )
    progress = ProgressLog(
        logging.getLogger(__name__) if logger is None else logger, _logging_level(logging_level)
    )
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
    use_performance = _use_performance(measure_choice)

    # Omitted limits classify designs with responses <= 0. The limits take the supplied
    # width now and broadcast to the evaluated output width later.
    lower, upper = _response_limits(lower_limits, upper_limits)

    # Initialize: fit labels of novel initial samples, or resume a fitted classifier.
    initial_designs = np.empty((0, design_space.dimension), dtype=float)
    initial_evaluation = BottomUpEvaluation(None, None)
    all_performance: FloatArray | None = None
    all_physical: FloatArray | None = None
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        initial_count = _initial_evaluation_count(effective, number_initial_evaluations)
        progress.report("Performing initial random sampling...")
        region = (
            design_space
            if initial_region is None
            else initial_region.grown(design_space, initial_region_growth)
        )
        initial_designs = _initial_novel_sample(
            initial_sampling_function,
            region,
            initial_count,
            generator,
            initial_sampling_options,
            known,
            allow_repeated_evaluations,
        )
        if not initial_designs.shape[0]:
            return SvmActiveLearningResult(
                None,
                initial_designs,
                np.empty(0, dtype=bool),
                None,
                None,
                lower,
                upper,
                initial_designs,
                initial_evaluation,
                options,
                initial_rng_state,
                (),
                stop_reason=LearningStopReason.NO_NOVEL_DESIGNS,
                effective_options=effective,
                evaluation_ledger=known,
                elapsed_seconds=time.perf_counter() - started,
            )
        initial_evaluation = _evaluate_bottom_up(
            bottom_up_mapping, initial_designs, allow_infinite=True
        )
        selected_measures = _chosen_measure(initial_evaluation, use_performance)
        lower, upper = _limits_for_width(lower, upper, selected_measures.shape[1])
        labels = classify_designs(selected_measures, lower, upper)
        designs = initial_designs.copy()
        model = classifier_trainer(designs, labels, two_class_options, one_class_options)
        all_performance = initial_evaluation.performance
        all_physical = initial_evaluation.physical_feasibility
        evaluated_rows, fits = initial_designs.shape[0], 1
    else:
        model = initial_model
        designs = _real_numeric_array(model.design_samples, "design_samples")
        labels = _binary_labels(model.labels)
        if (
            designs.ndim != 2
            or designs.shape[0] == 0
            or designs.shape[1] != design_space.dimension
            or labels.shape != (designs.shape[0],)
            or np.any(~np.isfinite(designs))
        ):
            raise ValueError("initial_model must contain valid aligned training data")
    known = _stable_unique_rows(np.vstack((known, designs)))

    history = _RoundHistory[SvmActiveLearningIteration](
        retain_trace, trace_sink, policy.retain_final
    )
    no_progress = 0
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows, fits)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        progress.report("Starting iteration %d...", iteration)

        # Select the novel candidates nearest the decision boundary. If the pool has none,
        # retry once with a larger pool.
        candidates = _draw_box_sample(
            sampling_function, design_space, candidate_count, generator, sampling_options
        )
        uncertainty, selected = _nearest_boundary_rows(
            model, candidates, known, allow_repeated_evaluations, number_new_samples_per_iteration
        )
        used_retry = selected.shape[0] == 0
        if used_retry:
            progress.report(
                "  No new unique samples to evaluate. Trying with larger candidate pool..."
            )
            candidates = _draw_box_sample(
                sampling_function, design_space, retry_count, generator, sampling_options
            )
            uncertainty, selected = _nearest_boundary_rows(
                model,
                candidates,
                known,
                allow_repeated_evaluations,
                number_new_samples_per_iteration,
            )
            if selected.shape[0] == 0:
                progress.warning("No distinct replacement candidate in iteration %d", iteration)

        # Evaluate the selection within the budget; decide finality before the refit.
        selected = selected[: _remaining_evaluations(effective, evaluated_rows)]
        no_progress = no_progress + 1 if selected.shape[0] == 0 else 0
        is_final = _is_final_round(
            effective, iteration, no_progress, evaluated_rows, fits, selected.shape[0]
        )
        parameters_before, model_before = _capture_model_snapshot(
            policy, model, iteration, iterations, actual_final=is_final
        )
        evaluation = BottomUpEvaluation(None, None)
        new_labels = np.empty(0, dtype=bool)
        if selected.shape[0]:
            evaluation = _evaluate_bottom_up(bottom_up_mapping, selected, allow_infinite=True)
            selected_measures = _chosen_measure(evaluation, use_performance)
            lower, upper = _limits_for_width(lower, upper, selected_measures.shape[1])
            new_labels = classify_designs(selected_measures, lower, upper)
            designs = np.vstack((designs, selected))
            labels = np.concatenate((labels, new_labels))
            all_performance = _append_optional(all_performance, evaluation.performance)
            all_physical = _append_optional(all_physical, evaluation.physical_feasibility)
            known = _stable_unique_rows(np.vstack((known, selected)))
            model = classifier_trainer(designs, labels, two_class_options, one_class_options)
            evaluated_rows += selected.shape[0]
            fits += 1
        history.add(
            SvmActiveLearningIteration(
                iteration,
                model_before,
                candidates if retain_candidates else np.empty((0, design_space.dimension)),
                uncertainty if retain_candidates else np.empty(0),
                selected,
                evaluation.performance,
                evaluation.physical_feasibility,
                new_labels,
                evaluation.metadata,
                used_retry,
                parameters_before,
            ),
            evaluated=bool(selected.shape[0]),
            has_snapshot=model_before is not None or parameters_before is not None,
        )
        progress.report("Done with iteration %d!", iteration)
        if no_progress >= maximum_no_progress_rounds:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break

    progress.report("Completed %d rounds; %s", history.completed_rounds, stop_reason)
    return SvmActiveLearningResult(
        model,
        designs,
        labels,
        all_performance,
        all_physical,
        lower,
        upper,
        initial_designs,
        initial_evaluation,
        options,
        initial_rng_state,
        tuple(history.records),
        evaluated_rows,
        stop_reason,
        fits,
        effective,
        history.completed_rounds,
        known,
        final_checkpoint=history.final_checkpoint,
        elapsed_seconds=time.perf_counter() - started,
    )
