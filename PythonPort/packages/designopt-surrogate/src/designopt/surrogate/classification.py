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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, cast

import numpy as np

from designopt.core import BottomUpMapping
from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.core.validation import is_binary_label_array
from designopt.surrogate.active_learning import (
    uniform_design_box_sampler,
)
from designopt.surrogate.fitting import FitMetadataPolicy, observation_weights
from designopt.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    _chosen_measure,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _evaluation_limit,
    _initial_novel_sample,
    _stable_unique_rows,
    _use_performance,
    _validate_box_sample,
    _validated_evaluation_ledger,
)
from designopt.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    SnapshotMode,
    _capture_model_snapshot,
)
from designopt.surrogate.learning_work import (
    LearningBudgetExceededError,
    LearningLedger,
    LearningRunOptions,
    LearningWorkEvidence,
    LearningWorkPolicy,
    effective_work_policy,
)
from designopt.surrogate.logging_options import logging_level as _logging_level
from designopt.surrogate.model_protocols import _real_numeric_array


def _binary_labels(value: object) -> BoolArray:
    """Normalize only finite binary labels; missing or signed encodings are errors."""
    if not is_binary_label_array(value):
        raise ValueError("labels must contain boolean or finite 0/1 values")
    return np.asarray(value, dtype=np.bool_).reshape(-1)


@dataclass(frozen=True, slots=True, eq=False)
class ClassificationPrediction(ImmutableArrayRecord):
    """Predicted Boolean labels and signed decision-boundary distances.

    Attributes
    ----------
    labels : ndarray of bool, shape (n_sample,)
        Predicted class labels; ``True`` denotes a design satisfying selected
        inclusive measure limits.
    boundary_distance : ndarray of float, shape (n_sample,)
        Finite classifier decision scores.  Values closest to zero are most
        uncertain; their absolute scale is estimator dependent.

    The score is a classifier decision value, not necessarily distance in coordinate
    units.
    Boolean labels contain only True or False. The record prevents field reassignment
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
        object.__setattr__(self, "labels", labels.copy())
        object.__setattr__(self, "boundary_distance", distance.copy())
        ImmutableArrayRecord.__post_init__(self)


def validate_classification_batch(
    prediction: ClassificationPrediction, expected_rows: int
) -> ClassificationPrediction:
    """Validate one classifier label and distance for each requested design.

    Parameters
    ----------
    prediction : ClassificationPrediction
        Immutable (cannot be changed) classifier response.
    expected_rows : int
        Number of requested query rows, including zero.

    Returns
    -------
    ClassificationPrediction
        Accepted batch.

    Raises
    ------
    ValueError
        If the classifier did not return the requested batch size.
    """
    if not isinstance(prediction, ClassificationPrediction) or prediction.labels.shape != (
        expected_rows,
    ):
        raise ValueError("classification_batch must match query rows")
    return prediction


class ClassificationModel(Protocol):
    """Classifier protocol retaining sample-major (one row per sample) data and signed predictions.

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
            Boolean vector with shape ``(n_sample,)`` aligned with
            :attr:`design_samples`.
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
            Boolean labels and finite signed decision scores for every query
            row.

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
        """Fit and return a classifier using optional two-/one-class estimator options."""
        ...


@dataclass(slots=True)
class SklearnSvmClassifier:
    """Typed adapter around a locally imported sklearn ``SVC`` or ``OneClassSVM``.

    Attributes
    ----------
    estimator : sklearn-compatible estimator
        Fitted estimator providing ``decision_function`` and, for two classes,
        ``predict``.
    design_samples : ndarray, shape (n_sample, n_design)
        Copied finite training designs.
    labels : ndarray of bool, shape (n_sample,)
        Copied training labels.
    one_class_label : bool, optional
        Class represented by a one-class estimator; ``None`` selects normal
        two-class prediction semantics.

    An adapter presents a common interface around another estimator. SVC means support-
    vector classification.
    OneClassSVM fits the region occupied by one observed class. Support vectors are
    training points that define its fitted boundary.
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

        A decision score indicates the predicted boundary side. Its magnitude is not
        necessarily geometric distance.
        """
        prediction = self.predict(designs)
        score = prediction.boundary_distance
        return -score if self.one_class_label is False else score

    @property
    def support_vectors_(self) -> FloatArray:
        """Return support vectors in original training-design coordinates.

        Support vectors are the selected training points that define the fitted support-
        vector machine boundary.
        """
        estimator = cast(Any, self.estimator)
        indices = getattr(estimator, "support_", None)
        if indices is None and hasattr(estimator, "steps"):
            indices = getattr(estimator.steps[-1][1], "support_", None)
        if indices is None:
            return np.empty((0, self.design_samples.shape[1]))
        return self.design_samples[np.asarray(indices, dtype=np.int64)].copy()

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Classify finite sample-major (one row per sample) designs using estimator decision
        scores.

        Parameters
        ----------
        designs : numpy.ndarray
            Query matrix with the same number of columns as the retained
            training designs.

        Returns
        -------
        ClassificationPrediction
            One Boolean label and finite decision score per query row. For a
            one-class fit, nonnegative scores select ``one_class_label``.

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
        Fitted adapter retaining copies of input data.  A uniform label vector
        uses ``OneClassSVM`` and remembers which Boolean class it represents.

    Raises
    ------
    ImportError
        If the required scikit-learn dependency is missing from a broken base
        installation.
    ValueError
        If designs/labels are not finite aligned sample-major (one row per sample) data.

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

    try:
        from sklearn.svm import SVC, OneClassSVM
    except ImportError as error:  # pragma: no cover - incomplete dependency installation
        raise ImportError("install scikit-learn to train SVM classifiers") from error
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
        return SklearnSvmClassifier(estimator, samples.copy(), target.copy(), bool(unique[0]))
    options = {"kernel": "rbf", "gamma": "scale", "class_weight": "balanced"}
    if two_class_options is not None:
        options.update(cast(dict[str, Any], dict(two_class_options)))
    estimator = SVC(**options)
    estimator.fit(samples, target, **metadata.keywords(estimator, weights))
    return SklearnSvmClassifier(estimator, samples.copy(), target.copy())


def _default_classifier_trainer(
    design_samples: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> ClassificationModel:
    """Delegate to the built-in sklearn trainer while satisfying the protocol.

    The function forwards the same arguments to the built-in training implementation.
    The protocol is the required calling interface, independent of a particular trainer
    class.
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

    Candidate uncertainty is absolute signed distance, so smaller values are
    nearer the current classifier boundary.  Empty evaluated designs indicate
    that no distinct replacement candidate was found.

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
    """Final support-vector machine (SVM) classifier, accumulated data, reproducibility state, and
    trace.

    The trace is the sequence of saved training-round records. Generator state records
    the random source before training. The model is None when initialization finds
    no eligible design. The evaluation ledger retains previously evaluated coordinates
    independently of classifier training data; it contains no response measurements.
    final_checkpoint holds the actual final pre-update record when final state
    retention is enabled, including streamed runs. Metrics-only mode and
    retain_final=False leave it unavailable. A retry can reveal predictor-budget
    finality after the last live event; that event is not replayed.
    It is also None when no learning round completes.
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
    stop_reason: str = "iterations_completed"
    model_fits: int = 0
    effective_options: LearningRunOptions | None = None
    work: LearningWorkEvidence = field(default_factory=LearningWorkEvidence)
    evaluation_ledger: FloatArray = field(default_factory=lambda: np.empty((0, 0)))
    final_checkpoint: SvmActiveLearningIteration | None = None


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
    """Append optional sample-major (one row per sample) measures only when both histories exist."""
    if current is None or new is None:
        return None
    return np.vstack((current, new))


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
    rng: np.random.Generator | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    retain_candidates: bool = True,
    trace_sink: Callable[[SvmActiveLearningIteration], None] | None = None,
    allow_repeated_evaluations: bool = False,
    initial_evaluation_ledger: FloatArray | None = None,
    max_evaluations: int | None = None,
    maximum_model_fits: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    work_policy: LearningWorkPolicy | None = None,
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
        Positive maximum number of lowest-uncertainty distinct candidates
        selected in each round.
    initial_sampling_function, sampling_function : BoxSamplingFunction, optional
        Initial-design and per-round candidate generators, respectively.
    initial_sampling_options, sampling_options : mapping, optional
        Keyword arguments forwarded to the corresponding sampling function.
    duplicate_retry_multiplier : int, default=10
        Positive factor multiplying ``candidate_count`` when the first selected
        batch contains no eligible design. Clamp the retry count to the row and
        estimated-array byte caps. The initial candidate count remains a strict request.
    logging_level : int, str, or None, default="info"
        Standard logging level, ``"off"``, or ``None``.
    logger : logging.Logger, optional
        Destination logger; defaults to a module-level logger.
    rng : Generator, optional
        Random source whose initial state is saved in the result.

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
    resource_policy : ResourceBudgetPolicy, optional
        Limit known candidate counts and estimated arrays. If explicitly supplied,
        also limit expensive evaluations. Exclude custom implementation workspace.
    work_policy : LearningWorkPolicy, optional
        Operation-wide predictor/round/training/trace limits and no-progress
        stopping. Both standard and retry predictions charge the same row cap.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Controls full, checkpoint, parameter-only, or absent model snapshots.
    retain_candidates : bool, default=True
        Retain candidate designs and scores in each iteration record.
    trace_sink : callable, optional
        Receive each completed trace record for external streaming. Set
        retain_trace=False in work_policy to omit retained iteration records.
        Finality discovered by a later retry does not replay the live event.
        Retrieve the actual final pre-update state from result.final_checkpoint.

    Returns
    -------
    SvmActiveLearningResult
        Final classifier, all designs/labels/measures, and one trace record per
        round. The selection policy prefers smallest absolute decision score.
        If three initial proposal batches contain no eligible rows, return model
        None, empty training data, and stop_reason="no_novel_designs". Return the
        coordinate ledger even when initialization cannot produce a model.

    Raises
    ------
    ValueError
        If configuration, sampling/classifier batches or mapping outputs are invalid.
    OverflowError
        If allocation, retained-training or trace-array caps are exceeded.

    Notes
    -----
    Rank candidate designs by the absolute decision score and select eligible rows
    nearest zero. Evaluate actual measures, classify them against inclusive limits, and
    refit. If every proposal is known, use the configured retry budget before no-
    progress stopping. Filter initialization before physical evaluation; an eligible
    partial batch is sufficient. Skipped coordinates consume no evaluation budget.

    Exact coordinates identify known designs. Nearby coordinates remain distinct.
    A coordinate ledger records past evaluations without inventing missing labels.
    Estimated byte limits cover known arrays, not custom sampler or model workspace.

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

    no_progress = 0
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
    resource = resource_policy or ResourceBudgetPolicy()
    ledger = LearningLedger(effective_work_policy(work_policy, resource))
    limit = _evaluation_limit(max_evaluations)
    if resource_policy is not None:
        limit = min(limit, resource.maximum_evaluations)
    fit_limit = _evaluation_limit(maximum_model_fits, name="maximum_model_fits")
    resource.require_at_most(candidate_count, "maximum_samples", "SVM candidate pool")
    resource.estimate_allocation(
        candidate_count, design_space.dimension + 2, copies=3, operation="SVM candidates"
    )
    retry_count = min(
        candidate_count * duplicate_retry_multiplier,
        resource.maximum_samples,
        resource.maximum_memory_estimate_bytes // (8 * 3 * (design_space.dimension + 2)),
    )
    evaluated_rows, fits = 0, 0
    stop_reason = "iterations_completed"
    level = _logging_level(logging_level)
    output_logger = logging.getLogger(__name__) if logger is None else logger
    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    known = _validated_evaluation_ledger(initial_evaluation_ledger, design_space)
    effective = LearningRunOptions(
        iterations,
        candidate_count,
        None if np.isinf(limit) else int(limit),
        None if np.isinf(fit_limit) else int(fit_limit),
        allow_repeated_evaluations,
        resource,
        ledger.policy,
        initial_rng_state,
        {
            "two_class_options": dict(two_class_options or {}),
            "one_class_options": dict(one_class_options or {}),
            "snapshot_policy": policy,
            "retain_candidates": retain_candidates,
            "duplicate_retry_multiplier": duplicate_retry_multiplier,
            "retry_candidate_count": retry_count,
        },
    )
    use_performance = _use_performance(measure_choice)
    lower_limit_value = -np.inf if lower_limits is None else lower_limits
    upper_limit_value = 0.0 if upper_limits is None else upper_limits
    initial_designs = np.empty((0, design_space.dimension), dtype=float)
    initial_evaluation = BottomUpEvaluation(None, None)
    all_performance: FloatArray | None = None
    all_physical: FloatArray | None = None
    requested_columns = max(
        np.asarray(lower_limit_value).size,
        np.asarray(upper_limit_value).size,
        1,
    )
    lower = np.broadcast_to(
        _real_numeric_array(lower_limit_value, "lower_limit_value"), requested_columns
    ).copy()
    upper = np.broadcast_to(
        _real_numeric_array(upper_limit_value, "upper_limit_value"), requested_columns
    ).copy()
    lower[np.isnan(lower)] = -np.inf
    upper[np.isnan(upper)] = np.inf
    if np.any(lower > upper):
        raise ValueError("lower_limits must not exceed upper_limits")

    if initial_model is None:
        initial_count = int(min(number_initial_evaluations, limit))
        resource.require_at_most(initial_count, "maximum_samples", "SVM initialization")
        resource.estimate_allocation(
            initial_count, design_space.dimension, copies=3, operation="SVM initialization"
        )
        ledger.require_training(initial_count)
        if initial_count == 0 or fit_limit == 0:
            raise ValueError("initialization requires an evaluation and model fit")
        if level is not None:
            output_logger.log(level, "Performing initial random sampling...")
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
                stop_reason="no_novel_designs",
                effective_options=effective,
                work=ledger.evidence(),
                evaluation_ledger=known,
            )
        initial_evaluation = _evaluate_bottom_up(
            bottom_up_mapping, initial_designs, allow_infinite=True
        )
        selected_measures = _chosen_measure(initial_evaluation, use_performance)
        lower = np.broadcast_to(
            _real_numeric_array(lower_limit_value, "lower_limit_value"), selected_measures.shape[1]
        )
        upper = np.broadcast_to(
            _real_numeric_array(upper_limit_value, "upper_limit_value"), selected_measures.shape[1]
        )
        lower = np.where(np.isnan(lower), -np.inf, lower).astype(float, copy=True)
        upper = np.where(np.isnan(upper), np.inf, upper).astype(float, copy=True)
        labels = classify_designs(selected_measures, lower, upper)
        designs = initial_designs.copy()
        model = classifier_trainer(
            designs,
            labels,
            two_class_options,
            one_class_options,
        )
        all_performance = initial_evaluation.performance
        all_physical = initial_evaluation.physical_feasibility
        evaluated_rows, fits = initial_designs.shape[0], 1
        ledger.fit_completed(model)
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
    if np.any(lower > upper):
        raise ValueError("lower_limits must not exceed upper_limits")
    known = _stable_unique_rows(np.vstack((known, designs)))

    ledger.require_training(designs.shape[0])
    ledger.preflight_history(
        model,
        iterations,
        retry_count * (design_space.dimension + 1) * 8 if retain_candidates else 0,
        number_new_samples_per_iteration,
        policy,
    )
    records: list[SvmActiveLearningIteration] = []
    pending_checkpoint: SvmActiveLearningIteration | None = None
    pending_charged = False
    pending_final_needed = (
        policy.retain_final
        and policy.mode in {SnapshotMode.PARAMETERS, SnapshotMode.CHECKPOINTS}
        and ledger.policy.maximum_predictor_rows is not None
    )
    for iteration in range(1, iterations + 1):
        if evaluated_rows >= limit:
            stop_reason = "evaluation_budget"
            break
        if fits >= fit_limit:
            stop_reason = "fit_budget"
            break
        if not ledger.begin_round():
            stop_reason = "proposal_round_budget"
            break
        if level is not None:
            output_logger.log(level, "Starting iteration %d...", iteration)
        try:
            candidates = _validate_box_sample(
                sampling_function(
                    design_space,
                    candidate_count,
                    generator,
                    **dict(sampling_options or {}),
                ),
                design_space,
                expected_rows=candidate_count,
            )
            ledger.request_prediction(candidates.shape[0])
            prediction = validate_classification_batch(
                model.predict(candidates), candidates.shape[0]
            )
            ledger.completed_predictor_rows += candidates.shape[0]
            uncertainty = np.abs(prediction.boundary_distance)
            order = np.argsort(uncertainty, kind="stable")
            eligible = _eligible_evaluation_rows(
                candidates[order], known, allow_repeated_evaluations
            )
            selected = eligible[:number_new_samples_per_iteration]
            used_retry = False
            if selected.shape[0] == 0:
                used_retry = True
                if level is not None:
                    output_logger.log(
                        level,
                        "  No new unique samples to evaluate. Trying with larger candidate pool...",
                    )
                resource.require_at_most(retry_count, "maximum_samples", "SVM retry candidates")
                resource.estimate_allocation(
                    retry_count,
                    design_space.dimension + 2,
                    copies=3,
                    operation="SVM retry candidates",
                )
                candidates = _validate_box_sample(
                    sampling_function(
                        design_space,
                        retry_count,
                        generator,
                        **dict(sampling_options or {}),
                    ),
                    design_space,
                    expected_rows=retry_count,
                )
                ledger.request_prediction(candidates.shape[0])
                prediction = validate_classification_batch(
                    model.predict(candidates), candidates.shape[0]
                )
                ledger.completed_predictor_rows += candidates.shape[0]
                uncertainty = np.abs(prediction.boundary_distance)
                eligible = _eligible_evaluation_rows(
                    candidates[np.argsort(uncertainty, kind="stable")],
                    known,
                    allow_repeated_evaluations,
                )
                selected = eligible[:number_new_samples_per_iteration]
                if selected.shape[0] == 0 and level is not None:
                    output_logger.warning(
                        "No distinct replacement candidate in iteration %d", iteration
                    )
        except LearningBudgetExceededError:
            stop_reason = "predictor_row_budget"
            break
        if np.isfinite(limit):
            selected = selected[: int(limit - evaluated_rows)]
        ledger.require_training(designs.shape[0] + selected.shape[0])
        no_progress = no_progress + 1 if selected.shape[0] == 0 else 0
        actual_final = (
            evaluated_rows + selected.shape[0] >= limit
            or fits + int(bool(selected.shape[0])) >= fit_limit
            or no_progress >= ledger.policy.maximum_no_progress_rounds
            or iteration == iterations
            or ledger.proposal_rounds == ledger.policy.maximum_proposal_rounds
            or (
                ledger.policy.maximum_predictor_rows is not None
                and ledger.requested_predictor_rows + candidate_count
                > ledger.policy.maximum_predictor_rows
            )
        )
        model_parameters, model_before = _capture_model_snapshot(
            policy,
            model,
            iteration,
            iterations,
            actual_final=actual_final or pending_final_needed,
        )
        evaluation = BottomUpEvaluation(None, None)
        if np.isfinite(limit):
            selected = selected[: int(limit - evaluated_rows)]
        new_labels = np.empty(0, dtype=bool)
        if selected.shape[0]:
            evaluation = _evaluate_bottom_up(bottom_up_mapping, selected, allow_infinite=True)
            selected_measures = _chosen_measure(evaluation, use_performance)
            try:
                lower = np.broadcast_to(lower, selected_measures.shape[1]).copy()
                upper = np.broadcast_to(upper, selected_measures.shape[1]).copy()
            except ValueError as error:
                raise ValueError(
                    "evaluated measure count does not match the supplied limits"
                ) from error
            new_labels = classify_designs(selected_measures, lower, upper)
            designs = np.vstack((designs, selected))
            labels = np.concatenate((labels, new_labels))
            all_performance = _append_optional(all_performance, evaluation.performance)
            all_physical = _append_optional(all_physical, evaluation.physical_feasibility)
            known = _stable_unique_rows(np.vstack((known, selected)))
            model = classifier_trainer(
                designs,
                labels,
                two_class_options,
                one_class_options,
            )
            evaluated_rows += selected.shape[0]
            fits += 1
            ledger.fit_completed(model)
        record = SvmActiveLearningIteration(
            iteration,
            model_before,
            candidates.copy() if retain_candidates else np.empty((0, design_space.dimension)),
            uncertainty.copy() if retain_candidates else np.empty(0),
            selected.copy(),
            evaluation.performance,
            evaluation.physical_feasibility,
            new_labels.copy(),
            evaluation.metadata,
            used_retry,
            model_parameters,
        )
        emitted = record
        if not policy.retains_iteration(iteration, iterations, actual_final=actual_final) and (
            model_before is not None or model_parameters is not None
        ):
            emitted = replace(record, model_before_update=None, model_parameters_before_update=None)
        if pending_charged:
            ledger.replace_retained(pending_checkpoint, None)
        pending_checkpoint, pending_charged = None, False
        ledger.completed_rounds += 1
        if ledger.policy.retain_trace:
            ledger.retain(emitted)
            records.append(emitted)
        if policy.retain_final and (model_before is not None or model_parameters is not None):
            pending_checkpoint = record
            if not ledger.policy.retain_trace or record is not emitted:
                ledger.retain(record)
                pending_charged = True
        if trace_sink is not None:
            trace_sink(emitted)
        if level is not None:
            output_logger.log(level, "Done with iteration %d!", iteration)
        if no_progress >= ledger.policy.maximum_no_progress_rounds:
            stop_reason = "no_novel_designs"
            break

    if (
        pending_checkpoint is not None
        and ledger.policy.retain_trace
        and records
        and records[-1] is not pending_checkpoint
    ):
        if pending_charged:
            ledger.replace_retained(pending_checkpoint, None)
        ledger.replace_retained(records[-1], pending_checkpoint)
        records[-1] = pending_checkpoint
    if level is not None:
        output_logger.log(level, "Completed %d rounds; %s", ledger.completed_rounds, stop_reason)

    return SvmActiveLearningResult(
        model,
        designs.copy(),
        labels.copy(),
        None if all_performance is None else all_performance.copy(),
        None if all_physical is None else all_physical.copy(),
        lower.copy(),
        upper.copy(),
        initial_designs,
        initial_evaluation,
        options,
        initial_rng_state,
        tuple(records),
        evaluated_rows,
        stop_reason,
        fits,
        effective,
        ledger.evidence(),
        known,
        final_checkpoint=pending_checkpoint,
    )
