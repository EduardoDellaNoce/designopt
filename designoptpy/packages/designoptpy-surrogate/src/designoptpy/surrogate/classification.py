# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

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
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import BottomUpMapping
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.validation import is_binary_label_array, validate_integer
from designoptpy.surrogate.active_learning import (
    uniform_design_box_sampler,
)
from designoptpy.surrogate.fitting import (
    FitMetadataPolicy,
    _weighted_standardization,
    observation_weights,
)
from designoptpy.surrogate.learning_boundaries import (
    BottomUpEvaluation,
    BoxSamplingFunction,
    LearningRunOptions,
    LearningStopReason,
    _budget_stop_reason,
    _canonical_measure_choice,
    _chosen_measure,
    _draw_box_sample,
    _eligible_evaluation_rows,
    _evaluate_bottom_up,
    _initial_evaluation_count,
    _initial_sample,
    _is_final_round,
    _learning_run_options,
    _remaining_evaluations,
    _response_limits,
    _stable_unique_rows,
    _use_performance,
)
from designoptpy.surrogate.learning_snapshots import (
    ActiveLearningSnapshotPolicy,
    _resolve_snapshot_policy,
    _RoundHistory,
)
from designoptpy.surrogate.model_protocols import _real_numeric_array

if TYPE_CHECKING:
    from sklearn.svm import SVC

_LOGGER = logging.getLogger(__name__)


def _binary_labels(value: ArrayLike) -> BoolArray:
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
        If a label is not Boolean or finite 0/1. If a score is not real, NaN, or
        infinite. If the label and score counts differ.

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
        """Normalize aligned label/score vectors and reject NaN or infinite scores.

        No call-time inputs.

        The method reads ``labels`` and ``boundary_distance`` from this result. Binary
        labels and finite real signed distances form aligned one-dimensional vectors.
        The method copies arrays into read-only storage. A finite distance is
        classification evidence; it does not independently certify the accuracy of the
        classifier.

        Returns
        -------
        None
            No return value.
        """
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

        No call-time inputs.

        Returns
        -------
        numpy.ndarray
            Sample-major (one row per sample) design matrix retained by the fitted classifier.
        """
        ...

    @property
    def labels(self) -> BoolArray:
        """Return one stored Boolean class label per training design.

        No call-time inputs.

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
        ``predict``. It works in the standardized coordinates when ``center`` is set.
    design_samples : ndarray, shape (n_sample, n_design)
        Finite real training designs with at least one row, in original coordinates.
        The adapter stores a float64 copy.
    labels : array_like of bool or 0/1, shape (n_sample,)
        Training labels, one per design row. The adapter stores a Boolean copy.
    one_class_label : bool, optional
        Class represented by a one-class estimator; ``None`` selects normal
        two-class prediction semantics.
    center, scale : ndarray of shape (n_design,), optional
        Standardization of the estimator input: ``(x - center) / scale``. ``scale`` is
        positive and finite. None (both) passes original coordinates to the estimator.
    box_constraint : float, optional
        Selected box constraint ``C`` of a two-class fit. None when unknown or for a
        one-class fit.
    kernel_scale : float, optional
        Selected Gaussian kernel scale ``s`` in standardized units; the estimator uses
        ``gamma = 1 / s**2``. None when the estimator has no numeric gamma.
    search_score : float, optional
        Best pooled out-of-fold balanced accuracy of the hyperparameter search. None
        when no search ran.

    Raises
    ------
    ValueError
        If ``design_samples`` is not a finite real matrix with at least one row.
        If a label is not Boolean or finite 0/1.
        If the label count differs from the row count.
        If ``one_class_label`` differs from a stored training label.
        If ``center`` and ``scale`` are not both None or both finite vectors of the
        design width with positive ``scale``.

    Notes
    -----
    An adapter presents a common interface around another estimator. SVC means
    support-vector classification. OneClassSVM fits the region occupied by one observed
    class. Support vectors are training points that define its fitted boundary.
    The adapter applies the stored standardization before every prediction, so callers
    always pass original design coordinates.
    """

    estimator: object
    design_samples: FloatArray
    labels: BoolArray
    one_class_label: bool | None = None
    center: FloatArray | None = None
    scale: FloatArray | None = None
    box_constraint: float | None = None
    kernel_scale: float | None = None
    search_score: float | None = None

    def __post_init__(self) -> None:
        """Validate/copy aligned training data, standardization, and one-class labels.

        No call-time inputs.

        The method reads sample-major training designs, binary labels, an optional
        one-class label, and optional center/scale vectors. Training rows must be
        nonempty and finite. Center and scale are supplied together, have one value per
        design column, and scale is positive finite. The method copies training and
        standardization arrays. A one-class label must match every stored label; no
        separating boundary is fitted here.

        Returns
        -------
        None
            No return value.
        """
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
        if (self.center is None) != (self.scale is None):
            raise ValueError("center and scale must be supplied together")
        if self.center is not None and self.scale is not None:
            center = _real_numeric_array(self.center, "center").reshape(-1)
            scale = _real_numeric_array(self.scale, "scale").reshape(-1)
            if (
                center.shape != (samples.shape[1],)
                or scale.shape != center.shape
                or np.any(~np.isfinite(center))
                or np.any(~np.isfinite(scale))
                or np.any(scale <= 0)
            ):
                raise ValueError("center and scale must be finite design-width vectors")
            self.center = center.copy()
            self.scale = scale.copy()
        self.design_samples = samples.copy()
        self.labels = labels.copy()

    @property
    def is_one_class(self) -> bool:
        """Whether this adapter uses a one-class decision-function convention.

        No call-time inputs.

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
            If ``designs`` is not a finite matrix with the training width, or the estimator
            returns nonfinite scores or not one score per query row. The messages are
            those of :meth:`predict` for the same scores.

        Notes
        -----
        A one-class estimator scores its own class as positive. When the sole class is
        False, the method negates the score, so the sign always points toward True. A
        plot of the zero level then separates the predicted labels.

        A decision score indicates the predicted boundary side. Its magnitude is not
        necessarily geometric distance.

        The method calls only the estimator decision function. It does not call the
        estimator ``predict``, whose labels a score does not need, so a two-class fit
        evaluates its kernel once per query.
        """
        samples, score = self._standardized_scores(designs)
        rows = samples.shape[0]
        # Report malformed scores with the messages of predict. A two-class fit has one
        # estimator label per query, so there a misaligned score fails the label alignment.
        if np.any(~np.isfinite(score)) or (self.one_class_label is None and score.shape != (rows,)):
            raise ValueError("classification labels and distances must be finite and aligned")
        if score.shape != (rows,):
            raise ValueError("classification_batch must match query rows")
        return -score if self.one_class_label is False else score

    def _standardized_scores(self, designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Validate and standardize designs, then return them with the raw estimator scores.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite query matrix, one row per design, with the training width. Zero rows
            are valid.

        Returns
        -------
        samples : ndarray of shape (n_samples, n_dimensions)
            The designs in the standardized coordinates of the estimator.
        distance : ndarray
            Flattened estimator decision scores in the estimator's sign convention. The
            function does not check their finiteness or their count, so each caller
            reports a malformed score vector with its own messages and in its own order.

        Raises
        ------
        ValueError
            If ``designs`` is not a finite matrix with the training width, or the scores
            are not real numbers.
        """
        samples = _real_numeric_array(designs, "designs")
        if samples.ndim != 2 or samples.shape[1] != self.design_samples.shape[1]:
            raise ValueError("designs must match the classifier training dimension")
        if np.any(~np.isfinite(samples)):
            raise ValueError("designs must be finite")
        if samples.shape[0] == 0:
            return samples, np.empty(0)
        if self.center is not None and self.scale is not None:
            samples = (samples - self.center) / self.scale
        decision_function = cast(Any, self.estimator).decision_function
        distance = _real_numeric_array(decision_function(samples), "boundary_distance").reshape(-1)
        return samples, distance

    @property
    def support_vectors_(self) -> FloatArray:
        """Return support vectors in original training-design coordinates.

        No call-time inputs.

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
        The method first standardizes the designs with the stored ``center`` and
        ``scale``, because the estimator was fitted on standardized coordinates. For
        one-class fits, a
        nonnegative score maps to ``one_class_label``; otherwise sklearn's two-class
        prediction is converted to Boolean.
        """
        samples, distance = self._standardized_scores(designs)
        if samples.shape[0] == 0:
            return ClassificationPrediction(np.empty(0, dtype=bool), np.empty(0))
        # The labels come first; the prediction record then checks the scores against them.
        if self.one_class_label is not None:
            predicted = np.where(distance >= 0, self.one_class_label, not self.one_class_label)
        else:
            predicted = _binary_labels(cast(Any, self.estimator).predict(samples))
        return validate_classification_batch(
            ClassificationPrediction(predicted, distance), samples.shape[0]
        )


SVM_HYPERPARAMETER_SEED = 0
"""Seed of the fallback generator of the support-vector hyperparameter search.

:func:`train_svm_classifier` uses it when ``rng`` is omitted, so repeated default fits of
the same data select the same hyperparameters, as :func:`cross_validate` does for its
partition.
"""

_SVM_SEARCH_RANGE = (1e-3, 1e3)
"""Log-uniform search range of the box constraint and of the kernel scale."""


def _validate_repartition(value: object) -> None:
    """Check the ``repartition`` field of a search validation record.

    Parameters
    ----------
    value : object
        Candidate field value.

    Returns
    -------
    None
        The check passes without a change.

    Raises
    ------
    TypeError
        If ``value`` is not a built-in Boolean.
    """
    if not isinstance(value, bool):
        raise TypeError("repartition must be bool")


@dataclass(frozen=True, slots=True)
class SvmKFoldValidation:
    """Stratified k-fold validation of the SVM hyperparameter search (the default).

    The search deals the training rows to ``K = min(fold_count, n_rows)`` stratified folds.
    It fits each trial on the rows outside one fold and predicts the rows of that fold,
    for every fold. So every row gets one out-of-fold prediction, and the trial score
    pools all of them. Cost: ``K * hyperparameter_trials + 1`` SVC fits per two-class
    model, 251 with the defaults and at least five rows.

    Attributes
    ----------
    fold_count : int, default=5
        Requested number of folds, at least 2. Fewer rows than folds give one fold per
        row. More folds train each fit on more rows and cost more fits.
    repartition : bool, default=False
        False deals the rows once and scores every trial on the same folds. True deals
        new folds for every trial.

    Raises
    ------
    TypeError
        If ``fold_count`` is not an integer, or ``repartition`` is not bool.
    ValueError
        If ``fold_count`` is below 2.

    Notes
    -----
    Dealing rule: the search shuffles the rows of each label, places the label groups one
    after the other (False, then True), and deals the whole sequence to the folds in one
    continuous modulo-K order. Each fold then holds about ``n_k / K`` rows of each label
    ``k``.

    Tradeoff of ``repartition=True``: one fixed partition favors the settings that suit
    its particular folds. New folds for every trial average out this partition luck, so
    the selected setting is more robust. But each score then mixes the quality of the
    setting with the luck of its partition, so a reliable choice needs more trials, about
    twice as many. With one trial, both choices draw the same partition.
    """

    fold_count: int = 5
    repartition: bool = False

    def __post_init__(self) -> None:
        """Validate the fold count and the repartition flag.

        No explicit inputs.

        Returns
        -------
        None
            The fold count is stored as a built-in ``int``.

        Raises
        ------
        TypeError
            If ``fold_count`` is not an integer, or ``repartition`` is not bool.
        ValueError
            If ``fold_count`` is below 2.
        """
        object.__setattr__(
            self, "fold_count", validate_integer(self.fold_count, "fold_count", minimum=2)
        )
        _validate_repartition(self.repartition)


@dataclass(frozen=True, slots=True)
class SvmHoldoutValidation:
    """Stratified holdout validation of the SVM hyperparameter search.

    The search keeps a fraction of the rows of each label apart as validation rows and
    trains each trial once on the other rows. The trial score uses only the validation
    rows. Cost: ``hyperparameter_trials + 1`` SVC fits per two-class model, the cheapest
    validation, but each score rests on fewer rows than a k-fold score.

    Attributes
    ----------
    fraction : float
        Share of the rows of each label that validates, in ``(0, 1)``.
    repartition : bool, default=False
        False draws one holdout split for all trials. True draws a new split for every
        trial; see :class:`SvmKFoldValidation` for the tradeoff.

    Raises
    ------
    TypeError
        If ``fraction`` is a Boolean or not a real number, or ``repartition`` is not bool.
    ValueError
        If ``fraction`` is not finite or lies outside ``(0, 1)``.

    Notes
    -----
    Count rule: a label with ``n_k`` rows validates
    ``m_k = min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)`` rows, the rounded share
    kept between 1 and ``n_k - 1``. A search runs only when each label has at least two
    rows, so both labels then occur in the training part and in the validation part.
    The search permutes the rows of each label (False, then True) and takes the first
    ``m_k`` as validation rows. For example, ``fraction=0.25`` with 8 False and 12 True
    rows validates 2 False and 3 True rows.
    """

    fraction: float
    repartition: bool = False

    def __post_init__(self) -> None:
        """Validate the holdout fraction and the repartition flag.

        No explicit inputs.

        Returns
        -------
        None
            The fraction is stored as a built-in ``float``.

        Raises
        ------
        TypeError
            If ``fraction`` is a Boolean or not a real number, or ``repartition`` is not
            bool.
        ValueError
            If ``fraction`` is not finite or lies outside ``(0, 1)``.
        """
        if isinstance(self.fraction, (bool, np.bool_)) or not isinstance(
            self.fraction, (int, float, np.integer, np.floating)
        ):
            raise TypeError("search_validation fraction must be a real number")
        fraction = float(self.fraction)
        if not (np.isfinite(fraction) and 0.0 < fraction < 1.0):
            raise ValueError("search_validation fraction must lie in (0, 1)")
        object.__setattr__(self, "fraction", fraction)
        _validate_repartition(self.repartition)


@dataclass(frozen=True, slots=True, eq=False)
class SvmPartitionValidation(ImmutableArrayRecord):
    """Caller-supplied partition of the SVM hyperparameter search.

    ``folds[i]`` is the zero-based fold of training row ``i``. The search fits each trial
    on the rows outside one fold and predicts the rows of that fold, for every fold, so
    every row validates once. Cost: ``K * hyperparameter_trials + 1`` SVC fits for ``K``
    folds. A supplied partition draws no random numbers.

    Attributes
    ----------
    folds : ndarray of int, shape (n_rows,)
        Zero-based fold of each training row, stored as a read-only ``int64`` copy.

    Raises
    ------
    ValueError
        If ``folds`` is not a one-dimensional array of nonnegative integers, or if a fold
        number exceeds the ``int64`` maximum.

    Notes
    -----
    A supplied partition fits exactly one training set, with one row count. Use it with
    :func:`train_svm_classifier`. :class:`PeriodicSearchSvmTrainer` rejects it, because
    an active-learning run changes the row count at every update.

    When a search runs, it checks the partition before any fit: one fold per training
    row, folds numbered ``0`` to ``K - 1`` with every fold nonempty, at least two folds,
    and both labels in the training part (the rows outside the fold) of every fold. A
    repartition is not possible, because a fixed assignment has nothing to draw again.
    """

    folds: IntArray

    def __post_init__(self) -> None:
        """Validate the fold assignment and store a read-only ``int64`` copy.

        No explicit inputs.

        Returns
        -------
        None
            The assignment is stored as a read-only ``int64`` array.

        Raises
        ------
        ValueError
            If ``folds`` is not a one-dimensional array of nonnegative integers, or if a
            fold number exceeds the ``int64`` maximum.
        """
        folds = np.asarray(self.folds)
        if folds.ndim != 1 or not np.issubdtype(folds.dtype, np.integer) or np.any(folds < 0):
            raise ValueError("search partition folds must be nonnegative integers")
        # An unsigned fold number above the int64 maximum wraps to a negative value in
        # the int64 copy, so reject it before the conversion.
        if np.any(folds > np.iinfo(np.int64).max):
            raise ValueError("search partition folds must not exceed the int64 maximum")
        object.__setattr__(self, "folds", folds.astype(np.int64))
        ImmutableArrayRecord.__post_init__(self)


type SvmSearchValidation = SvmKFoldValidation | SvmHoldoutValidation | SvmPartitionValidation
"""Validation partition of the SVM hyperparameter search: k-fold, holdout, or supplied."""


def _resolve_search_validation(value: SvmSearchValidation | None) -> SvmSearchValidation:
    """Check a ``search_validation`` value and replace None by the default k-fold record.

    Parameters
    ----------
    value : SvmSearchValidation or None
        Caller value. None means ``SvmKFoldValidation()``, five stratified folds.

    Returns
    -------
    SvmSearchValidation
        The supplied record, or the default record.

    Raises
    ------
    TypeError
        If ``value`` is neither one of the three validation records nor None.
    """
    if value is None:
        return SvmKFoldValidation()
    if not isinstance(value, (SvmKFoldValidation, SvmHoldoutValidation, SvmPartitionValidation)):
        raise TypeError(
            "search_validation must be SvmKFoldValidation, SvmHoldoutValidation, "
            "SvmPartitionValidation, or None"
        )
    return value


def _class_prior_weights(target: BoolArray, weights: FloatArray | None) -> FloatArray:
    """Return observation weights normalized to a uniform class prior.

    Parameters
    ----------
    target : ndarray of bool, shape (n_samples,)
        Training labels with one or two classes.
    weights : ndarray of shape (n_samples,) or None
        Nonnegative observation weights. None means unit weights.

    Returns
    -------
    ndarray of shape (n_samples,)
        ``w_j / (K * W_k)`` for an observation j of class k. ``W_k`` is the weight sum of
        class k and K is the number of classes present. The weights of each class sum to
        ``1 / K``, so all weights sum to one.

    Raises
    ------
    ValueError
        If a class present in ``target`` has zero total weight.

    Notes
    -----
    This is a uniform class prior: every class receives the same total weight, whatever its row
    count. With unit weights, ``n`` times these weights equals scikit-learn
    ``class_weight='balanced'``, ``n / (K * n_k)``. A rare requirement-satisfying class keeps the
    same influence on the boundary as the common class.
    """
    base = np.ones(target.shape[0]) if weights is None else weights
    classes = np.unique(target)
    result = np.empty(target.shape[0], dtype=np.float64)
    for label in classes:
        members = target == label
        total = float(np.sum(base[members]))
        if not total > 0:
            raise ValueError("each label class needs a positive total sample weight")
        result[members] = base[members] / (classes.size * total)
    return result


def _svc_standardization(
    samples: FloatArray,
    target: BoolArray,
    weights: FloatArray | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the class-prior weights and the weighted standardization of one SVC fit.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Finite training designs with both labels present.
    target : ndarray of bool, shape (n_samples,)
        Training labels.
    weights : ndarray of shape (n_samples,) or None
        Caller observation weights; None means unit weights.

    Returns
    -------
    prior : ndarray of shape (n_samples,)
        Class-prior weights that sum to one (see ``_class_prior_weights``).
    center, scale : ndarray of shape (n_dimensions,)
        Weighted standardization of the estimator input (see
        ``_weighted_standardization``).

    Raises
    ------
    ValueError
        If a class present in ``target`` has zero total weight.

    Notes
    -----
    The preprocessing depends only on the training rows, not on ``C`` or the kernel
    scale. The hyperparameter search therefore prepares each fold once for all trials.
    """
    prior = _class_prior_weights(target, weights)
    center, scale = _weighted_standardization(samples, prior)
    return prior, center, scale


def _fit_standardized_svc(
    standardized: FloatArray,
    target: BoolArray,
    prior: FloatArray,
    metadata: FitMetadataPolicy,
    options: Mapping[str, object],
    box_constraint: float,
    gamma: object,
) -> SVC:
    """Fit one two-class ``SVC`` on class-prior-standardized designs.

    Parameters
    ----------
    standardized : ndarray of shape (n_samples, n_dimensions)
        Training designs after the standardization of ``_svc_standardization``.
    target : ndarray of bool, shape (n_samples,)
        Training labels with both labels present.
    prior : ndarray of shape (n_samples,)
        Class-prior weights of the same rows, from ``_svc_standardization``.
    metadata : FitMetadataPolicy
        Fit metadata aligned with the rows.
    options : mapping
        Other ``SVC`` constructor options, without ``C`` and ``gamma``.
    box_constraint : float
        Box constraint ``C``.
    gamma : float or str
        Kernel coefficient; ``1 / s**2`` for kernel scale ``s``.

    Returns
    -------
    sklearn.svm.SVC
        Fitted estimator in standardized coordinates.

    Notes
    -----
    The function passes ``n`` times the class-prior weights as ``sample_weight``.
    scikit-learn then uses the per-observation box constraint ``C * n * w_j``.
    """
    from sklearn.svm import SVC

    estimator = SVC(**{**options, "C": box_constraint, "gamma": gamma})
    estimator.fit(
        standardized,
        target,
        **metadata.keywords(estimator, standardized.shape[0] * prior),
    )
    return estimator


def _stratified_folds(
    target: BoolArray, generator: np.random.Generator, fold_count: int = 5
) -> IntArray:
    """Assign each row to one of ``min(fold_count, n_rows)`` stratified cross-validation folds.

    Parameters
    ----------
    target : ndarray of bool, shape (n_rows,)
        Nonempty training labels.
    generator : numpy.random.Generator
        Source of the shuffle within each label.
    fold_count : int, default=5
        Requested number of folds, at least 2.

    Returns
    -------
    ndarray of int, shape (n_rows,)
        Zero-based fold of each row, from 0 to ``min(fold_count, n_rows) - 1``. Every fold
        holds at least one row.

    Notes
    -----
    This is a stratified K-fold rule. The function shuffles the rows of each label, places the label
    groups one after the other (False, then True), and deals the whole sequence to the folds in one
    continuous modulo-K order. The sequence does not restart for each label. Each fold therefore
    holds about ``n_k / K`` rows of each label ``k``. With fewer rows than ``fold_count``, K equals
    the row count.

    When every label has at least two rows, every training part keeps both labels, for
    every fold count. The rows of one label occupy consecutive positions of the dealt
    sequence, and the modulo-K dealing never gives two consecutive positions to one fold
    when ``K >= 2``. So no fold holds every row of a label. Unlike scikit-learn
    ``StratifiedKFold``, this rule accepts labels with fewer rows than folds, for example
    three rows of each label with five folds. Such a label is then absent from some
    validation folds. The pooled score of the search tolerates that, because it scores
    all out-of-fold predictions together.
    """
    order = np.concatenate(
        [generator.permutation(np.flatnonzero(target == label)) for label in (False, True)]
    )
    folds = np.empty(target.shape[0], dtype=np.int64)
    folds[order] = np.arange(target.shape[0]) % min(fold_count, target.shape[0])
    return folds


def _stratified_holdout(
    target: BoolArray, fraction: float, generator: np.random.Generator
) -> BoolArray:
    """Select the validation rows of a stratified holdout split.

    Parameters
    ----------
    target : ndarray of bool, shape (n_rows,)
        Training labels; each label has at least two rows.
    fraction : float
        Share of each label that validates, in ``(0, 1)``.
    generator : numpy.random.Generator
        Source of the shuffle within each label.

    Returns
    -------
    ndarray of bool, shape (n_rows,)
        True for a validation row. A label with ``n_k`` rows has
        ``m_k = min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)`` validation rows.

    Notes
    -----
    For each label in the order False, True, the function permutes the rows of that
    label and takes the first ``m_k``. The bounds keep at least one validation row and at
    least one training row of each label, so both parts hold both labels.
    """
    validation = np.zeros(target.shape[0], dtype=bool)
    for label in (False, True):
        members = generator.permutation(np.flatnonzero(target == label))
        count = min(max(int(np.floor(fraction * members.size + 0.5)), 1), members.size - 1)
        validation[members[:count]] = True
    return validation


def _assignment_partition(folds: IntArray) -> list[tuple[IntArray, IntArray]]:
    """Split a fold assignment into the training rows and validation rows of each fold.

    Parameters
    ----------
    folds : ndarray of int, shape (n_rows,)
        Fold of each row.

    Returns
    -------
    list of (ndarray of int, ndarray of int)
        For each fold in increasing order: the rows outside the fold (training part) and
        the rows of the fold (validation part).
    """
    return [
        (np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)) for fold in np.unique(folds)
    ]


def _supplied_partition(folds: IntArray, target: BoolArray) -> list[tuple[IntArray, IntArray]]:
    """Check a caller fold assignment and split it into training and validation parts.

    Parameters
    ----------
    folds : ndarray of int, shape (n_rows,)
        Nonnegative zero-based fold of each training row, from
        :class:`SvmPartitionValidation`.
    target : ndarray of bool, shape (n_rows,)
        Training labels.

    Returns
    -------
    list of (ndarray of int, ndarray of int)
        The training rows and validation rows of each fold, as
        :func:`_assignment_partition`.

    Raises
    ------
    ValueError
        If the assignment does not hold one fold per training row, if the folds are not
        numbered ``0`` to ``K - 1`` with every fold nonempty, if ``K < 2``, or if the
        training part of a fold lacks a label.
    """
    if folds.shape != target.shape:
        raise ValueError("search partition must hold one fold per training row")
    count = int(folds.max()) + 1
    if np.unique(folds).size != count:
        raise ValueError("search partition folds must be numbered from zero without gaps")
    if count < 2:
        raise ValueError("search partition needs at least two folds")
    partition = _assignment_partition(folds)
    for training, _ in partition:
        if np.all(target[training]) or not np.any(target[training]):
            raise ValueError("search partition must leave both labels in every training part")
    return partition


def _search_partitions(
    validation: SvmSearchValidation,
    target: BoolArray,
    trials: int,
    generator: np.random.Generator,
) -> list[list[tuple[IntArray, IntArray]]]:
    """Draw the validation partitions of one hyperparameter search.

    Parameters
    ----------
    validation : SvmSearchValidation
        Validation choice of the search.
    target : ndarray of bool, shape (n_rows,)
        Training labels; each label has at least two rows.
    trials : int
        Positive number of search trials.
    generator : numpy.random.Generator
        Source of the shuffles. A supplied partition draws nothing.

    Returns
    -------
    list of partitions
        One partition for a static choice, or one per trial in trial order with
        ``repartition=True``. A partition lists the training rows and the validation rows
        of each fold.

    Raises
    ------
    ValueError
        If a supplied partition is invalid (see :func:`_supplied_partition`).

    Notes
    -----
    The default static five-fold choice consumes exactly the draws of one fold
    assignment, so default searches repeat the selections of the fixed five-fold search.
    """
    if isinstance(validation, SvmPartitionValidation):
        return [_supplied_partition(validation.folds, target)]
    count = trials if validation.repartition else 1
    if isinstance(validation, SvmKFoldValidation):
        return [
            _assignment_partition(_stratified_folds(target, generator, validation.fold_count))
            for _ in range(count)
        ]
    partitions = []
    for _ in range(count):
        validated = _stratified_holdout(target, validation.fraction, generator)
        partitions.append([(np.flatnonzero(~validated), np.flatnonzero(validated))])
    return partitions


def _require_label_weights(target: BoolArray, weights: FloatArray, rows: IntArray) -> None:
    """Check that both labels have a positive total weight among some rows.

    Parameters
    ----------
    target : ndarray of bool, shape (n_rows,)
        Training labels.
    weights : ndarray of shape (n_rows,)
        Nonnegative observation weights.
    rows : ndarray of int
        Rows to check, for example the training part of one fold.

    Returns
    -------
    None
        The check passes without a change.

    Raises
    ------
    ValueError
        If the rows of a label have zero total weight, or a label is absent.
    """
    for label in (False, True):
        if not np.sum(weights[rows][target[rows] == label]) > 0:
            raise ValueError("each label class needs a positive total sample weight")


type _PreparedFold = tuple[
    IntArray, FloatArray, BoolArray, FloatArray, FitMetadataPolicy, FloatArray
]
"""One fold ready for trial fits: validation rows, standardized training designs, training
labels, class-prior weights, fit metadata, and standardized validation designs."""


def _search_svc_hyperparameters(
    samples: FloatArray,
    target: BoolArray,
    weights: FloatArray | None,
    metadata: FitMetadataPolicy,
    options: Mapping[str, object],
    trials: int,
    generator: np.random.Generator,
    workers: int,
    validation: SvmSearchValidation,
) -> tuple[float, float, float]:
    """Select the box constraint and kernel scale by cross-validated random search.

    Parameters
    ----------
    samples, target, weights, metadata, options
        Training data and fixed fit settings: designs, labels, optional observation
        weights, aligned fit metadata, and other ``SVC`` options. Both labels occur at
        least twice.
    trials : int
        Positive number of random (C, s) pairs.
    generator : numpy.random.Generator
        Source of the trial pairs and the partition shuffles.
    workers : int
        Positive number of threads that fit the trials. 1 fits them in order on the
        calling thread.
    validation : SvmSearchValidation
        Validation partition of the search; ``SvmKFoldValidation()`` is the default of
        :func:`train_svm_classifier`.

    Returns
    -------
    box_constraint, kernel_scale, score : float
        The pair with the largest pooled balanced accuracy over the validated rows, and
        that accuracy. Ties keep the first trial.

    Raises
    ------
    ValueError
        If a supplied partition is invalid, or if the validated rows or the training part
        of a fold have zero total weight for a label. Both checks run before any fit.

    Notes
    -----
    The function draws ``C`` and ``s`` independently and log-uniformly from
    ``[1e-3, 1e3]``, six orders of magnitude around the unit values that suit
    standardized designs. It then draws the partitions, before any fit: one partition for
    all trials by default, or one per trial in trial order with ``repartition=True``. A
    supplied partition draws nothing. A partition is a list of folds, and each fold has
    training rows and validation rows. K-fold and supplied partitions validate every row
    once; a holdout partition has one fold and validates only its validation rows.

    The function fits every trial on the training part of each fold. Each fold has its
    own class-prior weighting and standardization of its own rows, so no validation row
    influences its preprocessing. This preprocessing does not depend on the trial, so a
    static partition prepares each fold once before the trial loop, and the trials vary
    only ``C`` and the kernel scale. With ``repartition=True`` each trial prepares the
    folds of its own partition. Each validated row then has one out-of-fold prediction,
    from the fit that excluded it.

    The function scores these pooled predictions once by balanced accuracy, the mean of
    the two class recalls, over the validated rows only. Without observation weights,
    each recall is the exact ratio of correct rows to validated class rows, the value of
    scikit-learn's ``balanced_accuracy_score``. Caller observation weights weight each
    recall, so a row counts with its weight; that case uses ``balanced_accuracy_score``.
    This equals one minus the pooled misclassification rate when the weights of each class
    are normalized to a class prior of one half.

    A pooled score gives each row the same weight. It is steadier than a mean of fold
    scores when the folds are small, as early in active learning. There, one fold of
    two rows would count as much as a fold of twenty.

    With several workers, threads fit whole trials at the same time. All random draws
    occur before the trials, the scores are stored by trial index, and the first
    maximum wins, so the result does not depend on the worker count or the schedule.
    The libsvm fit releases the interpreter lock, so threads run fits in parallel.

    Cost: ``F * trials`` SVC fits, where ``F`` is the fold count of a partition (``K``
    for k-fold and supplied partitions, 1 for holdout).
    """
    from scipy.stats import loguniform
    from sklearn.metrics import balanced_accuracy_score

    low, high = _SVM_SEARCH_RANGE
    box_constraints = loguniform(low, high).rvs(size=trials, random_state=generator)
    kernel_scales = loguniform(low, high).rvs(size=trials, random_state=generator)
    # The partitions are drawn after the trial values and before any fit. The default
    # static five-fold choice consumes the draws of one fold assignment.
    partitions = _search_partitions(validation, target, trials, generator)
    rows = samples.shape[0]
    validated_rows = []
    for partition in partitions:
        validated = np.zeros(rows, dtype=bool)
        for training, valid in partition:
            validated[valid] = True
            if weights is not None:
                _require_label_weights(target, weights, training)
        if weights is not None:
            _require_label_weights(target, weights, np.flatnonzero(validated))
        validated_rows.append(validated)

    def prepare(partition: list[tuple[IntArray, IntArray]]) -> list[_PreparedFold]:
        """Standardize and weight the training rows of each fold of one partition.

        Parameters
        ----------
        partition : list of (ndarray of int, ndarray of int)
            Training rows and validation rows of each fold.

        Returns
        -------
        list of _PreparedFold
            For each fold: its validation rows, its standardized training designs, its
            training labels, its class-prior weights, its fit metadata, and its
            standardized validation designs.
        """
        prepared = []
        for train, valid in partition:
            prior, center, scale = _svc_standardization(
                samples[train], target[train], None if weights is None else weights[train]
            )
            prepared.append(
                (
                    valid,
                    (samples[train] - center) / scale,
                    target[train],
                    prior,
                    metadata.subset(train, rows),
                    (samples[valid] - center) / scale,
                )
            )
        return prepared

    # A static partition prepares its folds once, for all trials.
    static = prepare(partitions[0]) if len(partitions) == 1 else None

    def out_of_fold_predictions(trial: int) -> BoolArray:
        """Fit one trial on every fold and predict each validated row by the fit that excluded it.

        Parameters
        ----------
        trial : int
            Zero-based index of the (C, kernel scale) pair.

        Returns
        -------
        ndarray of bool, shape (n_rows,)
            Out-of-fold label of every validated row; False for a training-only row.
        """
        folds = static if static is not None else prepare(partitions[trial])
        predicted = np.zeros(rows, dtype=bool)
        for valid, train_x, train_target, prior, fold_metadata, valid_x in folds:
            estimator = _fit_standardized_svc(
                train_x,
                train_target,
                prior,
                fold_metadata,
                options,
                float(box_constraints[trial]),
                float(kernel_scales[trial]) ** -2.0,
            )
            predicted[valid] = estimator.predict(valid_x)
        return predicted

    if workers == 1:
        predictions = [out_of_fold_predictions(trial) for trial in range(trials)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            predictions = list(pool.map(out_of_fold_predictions, range(trials)))
    scores = np.empty(trials)
    for trial, predicted in enumerate(predictions):
        # Pooled class recalls over the validated rows of the trial's partition.
        validated = validated_rows[trial if len(partitions) > 1 else 0]
        scored_target, scored_prediction = target[validated], predicted[validated]
        if weights is None:
            true_rows = np.count_nonzero(scored_target)
            false_rows = scored_target.shape[0] - true_rows
            false_recall = np.count_nonzero(~scored_prediction & ~scored_target) / false_rows
            true_recall = np.count_nonzero(scored_prediction & scored_target) / true_rows
            scores[trial] = 0.5 * (false_recall + true_recall)
        else:
            scores[trial] = float(
                balanced_accuracy_score(
                    scored_target, scored_prediction, sample_weight=weights[validated]
                )
            )
    best = int(np.argmax(scores))
    return float(box_constraints[best]), float(kernel_scales[best]), float(scores[best])


def _kernel_scale_of(gamma: object) -> float | None:
    """Return the kernel scale ``s = gamma**-0.5`` of a positive numeric gamma, or None.

    Parameters
    ----------
    gamma : object
        Estimator kernel coefficient, numeric or a scikit-learn keyword such as "scale".

    Returns
    -------
    float or None
        The kernel scale, or None when ``gamma`` is not a positive real number.
    """
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.integer, np.floating)):
        return None
    return float(gamma) ** -0.5 if gamma > 0 else None


def train_svm_classifier(
    design_samples: FloatArray,
    labels: BoolArray,
    *,
    two_class_options: Mapping[str, object] | None = None,
    one_class_options: Mapping[str, object] | None = None,
    sample_weight: FloatArray | None = None,
    fit_metadata: FitMetadataPolicy | None = None,
    hyperparameter_trials: int | None = 50,
    rng: np.random.Generator | int | None = None,
    search_workers: int = 1,
    search_validation: SvmSearchValidation | None = None,
) -> SklearnSvmClassifier:
    """Train a scikit-learn support-vector machine (SVM), including a one-class bootstrap case.

    The function standardizes the designs, weights the classes equally, and fits a
    Gaussian-kernel support-vector classifier. With both labels, it tunes the box
    constraint and the kernel scale by cross-validated random search. With one label,
    it fits a one-class model.

    Parameters
    ----------
    design_samples : ndarray, shape (n_sample, n_design)
        Finite training designs.
    labels : array-like of bool, shape (n_sample,)
        Desired inclusive-limit classification labels.
    two_class_options, one_class_options : mapping, optional
        Estimator keyword overrides for ``SVC`` and ``OneClassSVM``. Both default to
        ``kernel="rbf"`` and ``gamma = 1 / d`` (kernel scale ``sqrt(d)`` for ``d`` design
        variables); one-class fitting also supplies ``nu=0.05``. Both estimators see the
        standardized designs, so a ``gamma`` override acts in units of the weighted
        standard deviation of each column, not in design units. ``two_class_options``
        can set ``C`` and ``gamma`` only with ``hyperparameter_trials=None``. A
        ``class_weight`` option multiplies the class-prior weights.
    sample_weight : ndarray of shape (n_sample,), optional
        Nonnegative aligned observation weights. Each class needs positive total weight.
    fit_metadata : FitMetadataPolicy, optional
        Scoped estimator fit keywords, separate from constructor controls.
    hyperparameter_trials : int or None, default=50
        Number of random (C, kernel scale) trials of the two-class search. None fits the
        fixed ``C=1`` and kernel scale ``sqrt(d)``, or the values in ``two_class_options``.
        A two-class fit whose smaller class has fewer than two rows also uses the fixed
        values, because stratified folds cannot then keep both labels in every fold.
    rng : numpy.random.Generator, int, or None, default=None
        Source of the search trials and the shuffle within each label of the fold
        assignment. None uses a generator seeded with :data:`SVM_HYPERPARAMETER_SEED`, so
        repeated default fits select the same hyperparameters. An integer seed creates a
        new generator.
    search_workers : int, default=1
        Positive number of threads that fit the search trials. The default 1 fits them in
        order on the calling thread. More workers give the same selected pair and score,
        because every random draw of the search occurs before the trials and the scores
        are kept by trial index. When a search runs, a value above 1 requires an integer
        ``random_state`` in ``two_class_options``: without it, each ``SVC`` fit draws its
        seed from a shared random state, and the order of these draws would depend on the
        thread schedule.
        Threads help from about 200 training rows (measured 0.88 s -> 0.36 s for one
        search on 200 rows with 4 workers); for 40 rows they gave no gain. The option has
        no effect when no search runs.
    search_validation : SvmKFoldValidation, SvmHoldoutValidation, SvmPartitionValidation, or None
        Validation partition of the search. None (default) means
        ``SvmKFoldValidation()``: five stratified folds, dealt once for all trials.
        :class:`SvmKFoldValidation` sets another fold count, :class:`SvmHoldoutValidation`
        validates a fraction of each label, and :class:`SvmPartitionValidation` supplies
        the fold of each row. ``repartition=True`` draws a new partition for every trial.
        The option has an effect only when a search runs. See Notes, "Search".

    Returns
    -------
    SklearnSvmClassifier
        Fitted adapter retaining copies of input data, the standardization, the selected
        ``box_constraint`` and ``kernel_scale``, and the ``search_score``. A uniform label
        vector uses ``OneClassSVM`` and remembers which Boolean class it represents.

    Raises
    ------
    ValueError
        If designs and labels are not finite, aligned sample-major data (one row per
        sample). If the labels are not binary. If ``hyperparameter_trials`` is not a
        positive integer or None. If ``two_class_options`` sets ``C`` or ``gamma`` while
        the search is enabled. If a class has zero total weight. If ``search_workers`` is
        not positive, or it is above 1 without an integer ``random_state`` in
        ``two_class_options`` while a search runs. If a search runs with a supplied
        partition that does not hold one fold per row, numbers its folds with gaps, has
        fewer than two folds, or leaves a training part with one label. If a search runs
        and the validated rows or the training part of a fold have zero total weight for
        a label. These partition checks run before any fit.
    TypeError
        If ``hyperparameter_trials`` or ``search_workers`` is not an integer, or
        ``hyperparameter_trials`` is not None. If ``search_validation`` is not one of the
        three validation records or None.

    Notes
    -----
    If both labels occur, the function fits a support-vector classification (SVC)
    estimator. If only one label occurs, it fits a one-class estimator and retains the
    represented Boolean label.

    Preprocessing. The function normalizes the observation weights so each class has the
    same total weight. It standardizes each design column with the weighted mean and the
    weighted standard deviation of these weights. A column without spread is only
    centered. An exactly constant column gets its constant as the center and the scale
    1, so the rounding of the weighted mean cannot produce a tiny scale. Each
    cross-validation fold and the final fit apply these rules to their own training
    rows. The same weights set the per-observation box constraints, so a rare
    requirement-satisfying class retains its influence. With unit weights these box
    constraints equal scikit-learn ``class_weight='balanced'``.

    Kernel. The radial basis function (RBF) kernel is ``exp(-gamma * ||u - v||**2)`` with
    ``gamma = 1 / s**2`` for kernel scale ``s``. On standardized data the default
    ``s = sqrt(d)`` keeps typical kernel values of order one as the dimension grows.

    Search. The search runs when ``hyperparameter_trials`` is an integer and each label
    occurs at least twice. It has four steps:

    1. The function draws ``hyperparameter_trials`` pairs of ``C`` and ``s``
       log-uniformly from ``[1e-3, 1e3]``.
    2. It draws the validation partition of ``search_validation``, after the pairs and
       before any fit. The default assigns the rows once to ``K = min(5, n_sample)``
       stratified folds: it shuffles the rows of each label, places the label groups one
       after the other, and deals them to the folds in one continuous modulo-K order.
       ``SvmKFoldValidation(fold_count)`` deals ``K = min(fold_count, n_sample)`` folds
       the same way. ``SvmHoldoutValidation(fraction)`` validates
       ``m_k = min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)`` shuffled rows of each
       label ``k`` with ``n_k`` rows and trains on the others. ``SvmPartitionValidation``
       uses the supplied folds and draws nothing. With ``repartition=True`` the function
       draws one partition per trial, in trial order.
    3. It scores each pair by the balanced accuracy of its out-of-fold predictions of
       all validated rows together (the pooled score). K-fold and supplied partitions
       validate every row once; a holdout validates only its validation rows. With
       ``sample_weight``, the balanced accuracy weights each row.
    4. It refits the best pair on all rows and records it.

    A pooled score gives each row the same weight, so it is steadier than a mean of fold
    scores when the folds are small. Random search needs no model of the score, and for
    a fixed budget it covers each influential parameter better than a grid does.
    ``repartition=True`` averages out the luck of one partition, so its selection is more
    robust, but each score then mixes setting quality with partition luck, so a reliable
    choice needs more trials (about twice as many).

    Without a search, the function fits ``C = 1`` and ``s = sqrt(d)``. Cost: each
    two-class fit makes ``F * hyperparameter_trials + 1`` SVC fits, where ``F`` is the
    fold count of a partition: ``K`` for k-fold and supplied partitions, 1 for holdout.
    The defaults give 251 fits from five rows on. Set ``hyperparameter_trials=None`` for
    one fixed fit when that cost matters. The fixed fit can classify worse.

    One class. The one-class bootstrap fits before both Boolean labels have been seen.
    With default unit observation weights and ideal optimization, ``nu=0.05`` bounds the
    training-error fraction above and the support-vector fraction below. The boundary
    then encloses about 95 percent of the observed class, so candidates with the
    smallest absolute score lie on its envelope, where the other class can appear.
    These fitting bounds do not certify unseen-design accuracy.

    A support-vector machine fits a separating boundary using selected observations
    called support vectors. Option mappings store parameter names as keys and their
    settings as values.
    """

    from sklearn.svm import OneClassSVM

    samples = _real_numeric_array(design_samples, "design_samples")
    target = _binary_labels(labels)
    if (
        samples.ndim != 2
        or samples.shape[0] == 0
        or target.shape != (samples.shape[0],)
        or np.any(~np.isfinite(samples))
    ):
        raise ValueError("classification training data must be finite and sample-major")
    if hyperparameter_trials is not None:
        hyperparameter_trials = validate_integer(
            hyperparameter_trials, "hyperparameter_trials", minimum=1
        )
    search_workers = validate_integer(search_workers, "search_workers", minimum=1)
    validation = _resolve_search_validation(search_validation)
    weights = observation_weights(sample_weight, samples.shape[0])
    metadata = (fit_metadata or FitMetadataPolicy()).subset(
        np.arange(samples.shape[0]), samples.shape[0]
    )
    default_gamma = 1.0 / samples.shape[1]
    unique = np.unique(target)
    if unique.size == 1:
        # One-class bootstrap: standardize, then enclose about 95 percent of the class.
        center, scale = _weighted_standardization(samples, _class_prior_weights(target, weights))
        options: dict[str, Any] = {"kernel": "rbf", "gamma": default_gamma, "nu": 0.05}
        if one_class_options is not None:
            options.update(cast(dict[str, Any], dict(one_class_options)))
        estimator = OneClassSVM(**options)
        estimator.fit((samples - center) / scale, **metadata.keywords(estimator, weights))
        return SklearnSvmClassifier(
            estimator,
            samples,
            target,
            bool(unique[0]),
            center,
            scale,
            kernel_scale=_kernel_scale_of(options["gamma"]),
        )

    options = {"kernel": "rbf"}
    if two_class_options is not None:
        options.update(cast(dict[str, Any], dict(two_class_options)))
    if hyperparameter_trials is not None and {"C", "gamma"} & set(options):
        raise ValueError(
            "two_class_options can set C or gamma only with hyperparameter_trials=None"
        )
    minority = int(min(np.count_nonzero(target), np.count_nonzero(~target)))
    search_score: float | None = None
    if hyperparameter_trials is not None and minority >= 2:
        # Threads need a fixed estimator seed; a fit without a search ignores the workers.
        seed = options.get("random_state")
        if search_workers > 1 and (
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
        ):
            raise ValueError(
                "search_workers above 1 requires an integer random_state in two_class_options"
            )
        # Tune C and the kernel scale by cross-validated random search, then refit.
        generator = np.random.default_rng(SVM_HYPERPARAMETER_SEED if rng is None else rng)
        box_constraint, kernel_scale, search_score = _search_svc_hyperparameters(
            samples,
            target,
            weights,
            metadata,
            options,
            hyperparameter_trials,
            generator,
            search_workers,
            validation,
        )
        gamma: object = kernel_scale**-2.0
    else:
        # Fixed fit: the caller's values, or C = 1 and kernel scale sqrt(d).
        box_constraint = float(options.pop("C", 1.0))
        gamma = options.pop("gamma", default_gamma)
    prior, center, scale = _svc_standardization(samples, target, weights)
    estimator = _fit_standardized_svc(
        (samples - center) / scale, target, prior, metadata, options, box_constraint, gamma
    )
    return SklearnSvmClassifier(
        estimator,
        samples,
        target,
        None,
        center,
        scale,
        box_constraint,
        _kernel_scale_of(gamma),
        search_score,
    )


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
    unit observation weights, no fit metadata, and the default search. The default
    search uses 50 trials with a fixed seed, so every model update of a run is
    reproducible. Each two-class update therefore makes ``min(5, n_rows) * 50 + 1`` SVC
    fits, 251 from five rows on. For
    another search, pass a ``classifier_trainer``
    that calls :func:`train_svm_classifier` with ``hyperparameter_trials``, or a
    :class:`PeriodicSearchSvmTrainer`, which searches only on every k-th two-class fit. The protocol
    is the required calling interface, independent of a particular trainer class.
    """
    return train_svm_classifier(
        design_samples,
        labels,
        two_class_options=two_class_options,
        one_class_options=one_class_options,
    )


@dataclass(slots=True)
class PeriodicSearchSvmTrainer:
    """Train SVM classifiers and repeat the hyperparameter search on every k-th two-class fit.

    Pass an instance as ``classifier_trainer`` of :func:`train_svm_active`. A two-class
    fit with a search calls :func:`train_svm_classifier` with ``hyperparameter_trials``
    and keeps the selected box constraint ``C`` and kernel scale ``s``. The next
    ``search_interval - 1`` two-class fits reuse that pair: they call
    :func:`train_svm_classifier` with ``hyperparameter_trials=None`` and
    ``C`` and ``gamma = s**-2`` in ``two_class_options``. A one-class fit has no search
    and does not count.

    Parameters
    ----------
    search_interval : int, default=5
        Positive number of two-class fits per search. 1 searches at every fit, as the
        default trainer of :func:`train_svm_active` does.
    hyperparameter_trials : int, default=50
        Positive number of random trials of each search.
    rng : numpy.random.Generator, int, or None, default=None
        Search seed forwarded to :func:`train_svm_classifier`. None uses
        ``SVM_HYPERPARAMETER_SEED`` at every search, as the default trainer does.
    search_workers : int, default=1
        Threads of each search, forwarded to :func:`train_svm_classifier`.
    search_validation : SvmKFoldValidation, SvmHoldoutValidation, or None, default=None
        Validation partition of each search, forwarded to :func:`train_svm_classifier`.
        None means five stratified folds. ``search_interval=1`` with this field gives a
        search in every round with another validation than the default trainer.

    Raises
    ------
    ValueError
        If ``search_interval`` or ``hyperparameter_trials`` is below one. If
        ``search_validation`` is an :class:`SvmPartitionValidation`.
    TypeError
        If ``search_interval`` or ``hyperparameter_trials`` is not an integer. If
        ``search_validation`` is not a validation record or None.

    Notes
    -----
    A default search makes ``min(5, n_rows) * 50 + 1`` SVC fits, 251 from five rows on,
    and the default trainer searches in every round. A fit that reuses the pair makes one
    SVC fit. With ``search_interval=k``, about ``(k - 1) / k`` of the search fits of a run
    disappear. Tradeoff: a reused pair was selected for fewer rows, so the classifier can
    be worse on the new rows than a fresh search would make it. This trades solution
    quality for speed, so the default trainer of :func:`train_svm_active` keeps a search
    in every round. A fit that reuses the pair reports ``search_score=None``, because no
    search scored it. If a search cannot run, for example because the smaller class has
    fewer than two rows, the trainer keeps no pair and searches again at the next
    two-class fit. The reused ``gamma`` comes from the recorded kernel scale and can
    differ from the searched ``gamma`` in its last bits.

    The trainer rejects a supplied partition (:class:`SvmPartitionValidation`) at
    construction. It refits after every learning round, and each round changes the row
    count, so a fixed fold assignment would fail at a later search, after expensive
    evaluations.

    The object keeps the selected pair between calls, so use one instance per run.
    """

    search_interval: int = 5
    hyperparameter_trials: int = 50
    rng: np.random.Generator | int | None = None
    search_workers: int = 1
    search_validation: SvmSearchValidation | None = None
    _pair: tuple[float, float] | None = field(default=None, init=False, repr=False)
    _two_class_fits: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the search interval, the trial count, and the search validation.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If ``search_interval`` or ``hyperparameter_trials`` is below one, or
            ``search_validation`` is a supplied partition.
        TypeError
            If ``search_interval`` or ``hyperparameter_trials`` is not an integer, or
            ``search_validation`` is not a validation record or None.
        """
        validate_integer(self.search_interval, "search_interval", minimum=1)
        validate_integer(self.hyperparameter_trials, "hyperparameter_trials", minimum=1)
        if isinstance(_resolve_search_validation(self.search_validation), SvmPartitionValidation):
            raise ValueError(
                "PeriodicSearchSvmTrainer needs k-fold or holdout validation; "
                "a supplied partition fits one training set"
            )

    def __call__(
        self,
        design_samples: FloatArray,
        labels: BoolArray,
        two_class_options: Mapping[str, object] | None,
        one_class_options: Mapping[str, object] | None,
    ) -> ClassificationModel:
        """Fit one classifier, with a search when the interval calls for one.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite training designs.
        labels : ndarray of bool, shape (n_samples,)
            Training labels.
        two_class_options, one_class_options : mapping or None
            Estimator keyword overrides for :func:`train_svm_classifier`. They must not set
            ``C`` or ``gamma``, which the search selects.

        Returns
        -------
        ClassificationModel
            The fitted :class:`SklearnSvmClassifier`.

        Raises
        ------
        ValueError
            As :func:`train_svm_classifier`.
        """
        target = _binary_labels(labels)
        if np.all(target) or not np.any(target):
            return train_svm_classifier(
                design_samples,
                target,
                two_class_options=two_class_options,
                one_class_options=one_class_options,
            )
        search = self._pair is None or self._two_class_fits % self.search_interval == 0
        self._two_class_fits += 1
        if search:
            model = train_svm_classifier(
                design_samples,
                target,
                two_class_options=two_class_options,
                one_class_options=one_class_options,
                hyperparameter_trials=self.hyperparameter_trials,
                rng=self.rng,
                search_workers=self.search_workers,
                search_validation=self.search_validation,
            )
            self._pair = None
            if (
                model.search_score is not None
                and model.box_constraint is not None
                and model.kernel_scale is not None
            ):
                self._pair = (model.box_constraint, model.kernel_scale)
            return model
        assert self._pair is not None
        box_constraint, kernel_scale = self._pair
        return train_svm_classifier(
            design_samples,
            target,
            two_class_options={
                **dict(two_class_options or {}),
                "C": box_constraint,
                "gamma": kernel_scale**-2.0,
            },
            one_class_options=one_class_options,
            hyperparameter_trials=None,
        )


@dataclass(frozen=True, slots=True)
class SvmActiveLearningOptions:
    """Validated immutable support-vector machine (SVM) active-learning configuration.

    Integer controls set the initial and per-round sampling sizes;
    ``measure_choice`` selects performance or physical output columns, while
    ``initial_region_growth`` expands a supplied initial sampling box.

    Parameters
    ----------
    iterations : int, default=30
        Nonnegative number of active-learning rounds.
    number_initial_evaluations : int, default=10
        Positive number of initial designs requested without an initial model.
    measure_choice : str or int, default="performance"
        Measures that determine labels: ``"performance"`` (or ``1``) or
        ``"physical-feasibility"`` (or ``2``).
    initial_region_growth : float, default=0.1
        Nonnegative finite fraction used to grow a supplied initial region.
    candidate_count : int, default=1000
        Positive candidate-pool size of each round.
    number_new_samples_per_iteration : int, default=1
        Positive maximum number of designs evaluated in each round.

    Raises
    ------
    ValueError
        If an integer control has the wrong type or sign, ``initial_region_growth`` is
        negative or not finite, or ``measure_choice`` selects neither performance nor physical
        feasibility measures.

    Notes
    -----
    Immutable means the saved settings cannot be reassigned. A round whose pool holds no
    novel design retries once with a larger pool of fixed size; see
    :func:`train_svm_active`.
    """

    iterations: int = 30
    number_initial_evaluations: int = 10
    measure_choice: str | int = "performance"
    initial_region_growth: float = 0.1
    candidate_count: int = 1_000
    number_new_samples_per_iteration: int = 1

    def __post_init__(self) -> None:
        """Validate integer budgets, finite region growth, and measure selection.

        No call-time inputs.

        The method reads the iteration, initial-evaluation, candidate, and new-sample
        counts, the region growth, and the selection of performance or physical
        feasibility measures. Iterations may be zero; the other counts are positive
        non-Boolean integers. Growth is nonnegative finite. The method stores the canonical
        ``measure_choice``. The checks establish a valid sampling configuration without
        training a classifier.

        Returns
        -------
        None
            No return value.
        """
        for name, value, allow_zero in (
            ("iterations", self.iterations, True),
            ("number_initial_evaluations", self.number_initial_evaluations, False),
            ("candidate_count", self.candidate_count, False),
            (
                "number_new_samples_per_iteration",
                self.number_new_samples_per_iteration,
                False,
            ),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < int(not allow_zero):
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be a {qualifier} integer")
        if not np.isfinite(self.initial_region_growth) or self.initial_region_growth < 0:
            raise ValueError("initial_region_growth must be nonnegative and finite")
        object.__setattr__(self, "measure_choice", _canonical_measure_choice(self.measure_choice))


@dataclass(frozen=True, slots=True, eq=False)
class SvmActiveLearningIteration(ImmutableArrayRecord):
    """One uncertainty-ranked candidate batch and its optional model update.

    Parameters
    ----------
    iteration : int
        One-based round number.
    model_before_update : ClassificationModel or None
        Deep copy of the pre-update classifier when the snapshot policy keeps the refit
        of this round. None in a round without a refit.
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
        Bottom-up performance and physical feasibility measures of the evaluated
        designs. None when the mapping did not return the group or the round evaluated
        nothing.
    labels : ndarray of bool, shape (n_evaluated,)
        Labels of the evaluated designs.
    response_metadata : object or None
        Response metadata of the evaluation.
    used_duplicate_retry : bool
        True when the first pool held no eligible design and the round drew the larger
        retry pool (see :func:`train_svm_active`).
    model_parameters_before_update : object or None
        Pre-update parameter snapshot when the snapshot policy keeps the refit of this
        round. None in a round without a refit.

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
    response_metadata: object | None
    used_duplicate_retry: bool
    model_parameters_before_update: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ClassificationPredicate(ImmutableArrayRecord):
    """Record the feasibility rule that produced a set of classifier labels.

    A label is True when every selected response satisfies its inclusive limits. The
    predicate names the selected measures and the limits of that rule, so a resumed run
    can prove that its new labels answer the same question as the earlier labels.

    Parameters
    ----------
    measure_choice : str or int
        Selected measures: ``"performance"`` (or ``1``) or ``"physical-feasibility"`` (or
        ``2``), as for :func:`train_svm_active`.
    lower_limits, upper_limits : scalar or array_like
        Inclusive limits, one value or one value per output. NaN marks an absent limit
        and becomes negative or positive infinity. The record stores one-dimensional
        float64 copies.

    Raises
    ------
    ValueError
        If ``measure_choice`` names neither performance nor physical feasibility
        measures. If a limit is not real. If the limits cannot broadcast to a common
        width. If a lower limit exceeds its upper limit.

    Notes
    -----
    Two predicates agree when they select the same measures and their limits are equal
    after the NaN-to-infinity normalization and broadcasting to a common width. A scalar
    limit therefore agrees with a vector of equal values.
    """

    measure_choice: str | int
    lower_limits: FloatArray
    upper_limits: FloatArray

    def __post_init__(self) -> None:
        """Validate the selected measures and store normalized one-dimensional limit vectors.

        No call-time inputs.

        The method reads ``measure_choice``, ``lower_limits``, and ``upper_limits``. It
        normalizes limit arrays to vectors and requires broadcast-compatible nonempty
        widths. It replaces NaN lower limits by negative infinity and NaN upper limits by
        positive infinity. Ordered inclusive limits define the admissible response
        interval; missing limits leave the corresponding side unbounded. The method
        stores the canonical ``measure_choice`` and independent read-only arrays.

        Returns
        -------
        None
            No return value.
        """
        object.__setattr__(self, "measure_choice", _canonical_measure_choice(self.measure_choice))
        lower = _real_numeric_array(self.lower_limits, "lower_limits").reshape(-1).copy()
        upper = _real_numeric_array(self.upper_limits, "upper_limits").reshape(-1).copy()
        lower[np.isnan(lower)] = -np.inf
        upper[np.isnan(upper)] = np.inf
        try:
            ordered = np.all(np.broadcast_to(lower, max(lower.size, upper.size)) <= upper)
        except ValueError as error:
            raise ValueError("predicate limits must broadcast to a common width") from error
        if lower.size == 0 or upper.size == 0 or not ordered:
            raise ValueError("predicate lower limits must not exceed upper limits")
        object.__setattr__(self, "lower_limits", lower)
        object.__setattr__(self, "upper_limits", upper)
        ImmutableArrayRecord.__post_init__(self)

    def matches(self, other: ClassificationPredicate) -> bool:
        """Return whether another predicate defines the same labels.

        Parameters
        ----------
        other : ClassificationPredicate
            Predicate to compare.

        Returns
        -------
        bool
            True when both select the same measures and their normalized limits are equal
            after broadcasting to a common width. Limits that cannot broadcast differ.
        """
        if _use_performance(self.measure_choice) != _use_performance(other.measure_choice):
            return False
        width = max(
            self.lower_limits.size,
            self.upper_limits.size,
            other.lower_limits.size,
            other.upper_limits.size,
        )
        try:
            limits = [
                np.broadcast_to(values, width)
                for values in (
                    self.lower_limits,
                    other.lower_limits,
                    self.upper_limits,
                    other.upper_limits,
                )
            ]
        except ValueError:
            return False
        return bool(np.array_equal(limits[0], limits[1]) and np.array_equal(limits[2], limits[3]))


@dataclass(frozen=True, slots=True, eq=False)
class SvmActiveLearningResult(ImmutableArrayRecord):
    """Final support-vector machine (SVM) classifier, training data, and round trace.

    Parameters
    ----------
    model : ClassificationModel or None
        Final classifier. :func:`train_svm_active` always returns one; None only in a
        record that a caller built directly.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        All training designs: the initial or resumed designs, then the designs of each
        round in evaluation order.
    labels : ndarray of bool, shape (n_samples,)
        Training labels paired with ``design_samples``.
    performance_measures, physical_feasibility_measures : ndarray or None
        Accumulated performance and physical feasibility measures of every design
        evaluated in this run. None when any evaluation lacked the group, or when the
        run resumed an ``initial_model``, whose responses are unknown.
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
    proposal_rounds : int, default=0
        Rounds that requested proposals: each drew a candidate pool, and the retry pool of a
        round belongs to that round.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions)
        Distinct known coordinates: the training designs and every design evaluated in
        this run.
    final_checkpoint : SvmActiveLearningIteration or None
        Record of the final refit with its pre-update state.
    elapsed_seconds : float or None
        Wall-clock time of the whole call.
    predicate : ClassificationPredicate or None
        Selected measures and normalized limits that labeled the evaluated designs.
        Pass it as ``resume_predicate`` to resume from ``model``. None only in a record
        that a caller built directly.

    Notes
    -----
    The trace is the sequence of saved training-round records. Generator state records
    the random source before training, so a run can be reproduced. The evaluation
    ledger retains evaluated coordinates independently of classifier training data; it
    contains no response measurements.

    ``final_checkpoint`` holds the record of the final refit, with its pre-update state,
    when final state retention is enabled, as in the default full-model policy,
    including streamed runs. Metrics-only mode, ``retain_final=False``, or a run
    without refits leaves it None. A round without a novel design can follow the final
    refit. A sparse policy then keeps the pending pre-update state of that refit, and
    ``final_checkpoint`` is a copy of its record with that state. The record in
    ``iterations`` and the streamed event keep the cadence decision.

    ``completed_rounds`` counts rounds that evaluated at least one design and refitted
    the classifier, also when the trace is not retained. A round that found no novel
    design keeps its record without a snapshot, does not count, and stops the run.
    ``proposal_rounds`` counts the rounds that requested proposals, also a final round
    without a novel design and also when the trace is not retained; with
    ``retain_trace=True`` it equals ``len(iterations)``. A round that the evaluation budget
    prevents draws no pool and does not count, and a retry pool does not add a round.
    ``stop_reason`` names the rule that stopped the run. ``elapsed_seconds`` is the
    wall-clock time of the whole call, including initialization. It is None only in a
    record that a caller built directly.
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
    proposal_rounds: int = 0
    evaluation_ledger: FloatArray = field(default_factory=lambda: np.empty((0, 0)))
    final_checkpoint: SvmActiveLearningIteration | None = None
    elapsed_seconds: float | None = None
    predicate: ClassificationPredicate | None = None


def classify_designs(
    measures: FloatArray,
    lower_limits: ArrayLike = -np.inf,
    upper_limits: ArrayLike = np.inf,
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
        If the measures are not real, contain NaN, or are not a vector or matrix. If a
        limit cannot broadcast to the output width. If a lower limit exceeds its upper
        limit.

    Notes
    -----
    The function broadcasts lower and upper limits across response rows. Every output
    must satisfy both inclusive bounds. Negative infinity satisfies an upper-only
    requirement but violates a finite lower bound. The function rejects any row
    containing positive infinity, including when all bounds are disabled.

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
    lower_limits: ArrayLike | None,
    upper_limits: ArrayLike | None,
    *,
    iterations: int = 30,
    number_initial_evaluations: int = 10,
    measure_choice: str | int = "performance",
    initial_model: ClassificationModel | None = None,
    resume_predicate: ClassificationPredicate | None = None,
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
    rng: np.random.Generator | int | None = None,
    snapshot_policy: ActiveLearningSnapshotPolicy | None = None,
    retain_candidates: bool = True,
    trace_sink: Callable[[SvmActiveLearningIteration], None] | None = None,
    allow_repeated_evaluations: bool = False,
    max_evaluations: int | None = None,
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
    lower_limits, upper_limits : scalar, array-like, or None
        Required inclusive selected-measure limits. None or NaN leaves that side
        unrestricted. For example, ``(None, 0.0)`` labels designs with responses
        ``<= 0`` as meeting the selected requirements.
    iterations : int, default=30
        Nonnegative number of active-learning rounds.
    number_initial_evaluations : int, default=10
        Positive number of initial designs requested when no initial model is
        supplied.
    candidate_count : int, default=1000
        Positive number of candidates scored in each standard round.
    measure_choice : str or int, default="performance"
        ``1`` selects performance/solution measures and ``2`` selects physical
        feasibility measures for classification. The run preserves both available
        response groups and metadata. Only the selected group determines fitted labels.
    initial_model : ClassificationModel, optional
        Existing classifier/data; skips initial mapping evaluation. Requires
        ``resume_predicate``.
    resume_predicate : ClassificationPredicate, optional
        Rule that labeled the training data of ``initial_model``, usually the
        ``predicate`` of the earlier result. Required with ``initial_model`` and rejected
        without it. It must select the same measures as ``measure_choice`` and hold the
        same limits after NaN-to-infinity normalization and broadcasting; otherwise
        the run raises before any sampling or evaluation.
    classifier_trainer : ClassificationTrainer
        Injectable two-/one-class training route. The default calls
        :func:`train_svm_classifier`: standardized designs, equal class weights, and a
        50-trial cross-validated search of ``C`` and the kernel scale per two-class fit,
        on five stratified folds. For another search validation in every round, pass
        ``PeriodicSearchSvmTrainer(search_interval=1, search_validation=...)`` with an
        :class:`SvmKFoldValidation` or :class:`SvmHoldoutValidation` record.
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
    rng : numpy.random.Generator | int | None
        Random source whose initial state is saved in the result. An integer seed creates a
        new generator through ``numpy.random.default_rng``; None draws fresh operating-system
        entropy.
    allow_repeated_evaluations : bool, default=False
        By default the run excludes already observed designs, including duplicate
        initial rows. Set True to retain repeated observations, including duplicates
        within a batch. The run keeps a ledger of the training designs and every
        evaluated design. A resumed run starts the ledger from the model's training rows
        only.
    max_evaluations : int, optional
        Limit on new expensive evaluations, including initialization rows. Resumed
        observations do not count. The run truncates the final batch to the remaining
        budget.
    retain_trace : bool, default=True
        True stores every completed SvmActiveLearningIteration in the result.
    snapshot_policy : ActiveLearningSnapshotPolicy, optional
        Controls full, checkpoint, parameter-only, or absent model snapshots. The default
        keeps every pre-update classifier. The cadence counts completed refits, and a
        round without a refit keeps no snapshot.
        :class:`ActiveLearningSnapshotPolicy` states the memory and run-time cost of
        each mode.
    retain_candidates : bool, default=True
        Retain candidate designs and scores in each iteration record, so the record
        shows why each design was selected. A retained trace then stores about
        ``8 * candidate_count * (n_dimensions + 1)`` bytes per round. A retry round
        stores the retry pool instead, usually ten times more.
    trace_sink : callable, optional
        The run passes each completed trace record to this callable as the record
        completes. Set ``retain_trace=False`` to stream records without storing them.

    Returns
    -------
    SvmActiveLearningResult
        Final classifier, all designs/labels/measures, one trace record per round, and
        the labeling ``predicate``. ``completed_rounds`` counts the rounds that refitted
        the classifier, and ``elapsed_seconds`` holds the wall-clock time of the call.
        The selection policy prefers smallest absolute decision score.

    Raises
    ------
    ValueError
        If configuration, sampling/classifier batches or mapping outputs are invalid.
        If ``initial_model`` is given without ``resume_predicate`` (or the reverse).
        If ``resume_predicate`` does not match ``measure_choice`` and the limits.

    Notes
    -----
    Each round ranks candidate designs by the absolute decision score and selects
    eligible rows nearest zero. It evaluates actual measures, classifies them against
    inclusive limits, and refits.

    If every candidate of the pool is known, the round draws one retry pool of
    ``max(C, min(10 * C, 2_000_000, floor(67_108_864 / (3 * d + 8))))`` rows. Here
    ``C = candidate_count`` and ``d`` is the number of design variables. The rule keeps
    the retry pool within an estimated 512 MiB (``67_108_864`` doubles at ``3 * d + 8``
    doubles per row) and never below the first pool. If the retry pool also holds no
    novel design, the round keeps its record and the run stops with
    ``no-novel-designs``. The run drops duplicate initial rows before physical
    evaluation. Dropped coordinates consume no evaluation budget.

    Progress records. The run writes live records to the logger
    ``designoptpy.surrogate.classification`` while it works:

    - INFO ``Performing initial sampling...`` before it draws the initial designs, and
      INFO ``Initial model fitted: new evaluations N; evaluation T s, fitting T s`` after
      the initial fit. A resumed ``initial_model`` writes neither record.
    - INFO ``Starting iteration N...`` when a round starts.
    - INFO ``No new unique samples to evaluate in iteration N. Trying a candidate pool of
      R rows...`` before the retry pool, where ``R`` is the retry pool size.
    - WARNING ``No new points to evaluate found in iteration N. Stopping.`` when the retry
      pool also holds no novel design.
    - INFO ``Done with iteration N: new evaluations N; proposal T s, evaluation T s,
      fitting T s`` at the end of each round, also of the empty last round.
    - INFO ``Completed N rounds; <stop reason>`` once at the end.

    Each ``T`` is a stage time in wall-clock seconds (:func:`time.perf_counter`). The
    proposal stage covers the candidate pools, the decision scores, the novelty filter,
    the retry, and the budget truncation. The evaluation stage covers the bottom-up
    mapping call and its output checks, and the fitting stage covers the classifier
    training. No stage includes the snapshot copy. A skipped stage reports 0. The
    library adds no log handler, so the application decides what is displayed.
    ``logging.basicConfig(level=logging.INFO)`` displays the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the
    INFO progress. The records change no result, count, or random draw.

    Labels from one feasibility rule mixed with labels from another would make the
    classifier answer neither question. The resume check therefore requires the
    predicate of the earlier labels before it evaluates anything.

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
    )
    policy = _resolve_snapshot_policy(snapshot_policy)
    # Retry pool: ten times larger, at most 2,000,000 rows and an estimated 512 MiB
    # (67,108,864 doubles at 3*d + 8 doubles per row), never smaller than the first pool.
    retry_count = max(
        candidate_count,
        min(10 * candidate_count, 2_000_000, 67_108_864 // (3 * design_space.dimension + 8)),
    )
    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    effective = _learning_run_options(
        iterations,
        candidate_count,
        max_evaluations=max_evaluations,
        allow_repeated_evaluations=allow_repeated_evaluations,
        retain_trace=retain_trace,
        initial_rng_state=initial_rng_state,
        route_options={
            "two_class_options": dict(two_class_options or {}),
            "one_class_options": dict(one_class_options or {}),
            "snapshot_policy": policy,
            "retain_candidates": retain_candidates,
            "retry_candidate_count": retry_count,
        },
    )
    use_performance = _use_performance(measure_choice)

    # Omitted limits leave their side unrestricted. The limits take the supplied width now
    # and broadcast to the evaluated output width later.
    lower, upper = _response_limits(lower_limits, upper_limits)

    # A resumed classifier must come with the rule that labeled its data; check it before
    # any sampling or evaluation, so labels of two rules never mix.
    if initial_model is not None:
        if resume_predicate is None:
            raise ValueError("initial_model requires resume_predicate, the rule of its labels")
        if not resume_predicate.matches(ClassificationPredicate(measure_choice, lower, upper)):
            raise ValueError(
                "resume_predicate does not match measure_choice and the classification limits"
            )
    elif resume_predicate is not None:
        raise ValueError("resume_predicate requires initial_model")

    # Initialize: fit labels of distinct initial samples, or resume a fitted classifier.
    initial_designs = np.empty((0, design_space.dimension), dtype=float)
    initial_evaluation = BottomUpEvaluation(None, None)
    all_performance: FloatArray | None = None
    all_physical: FloatArray | None = None
    evaluated_rows, fits = 0, 0
    if initial_model is None:
        initial_count = _initial_evaluation_count(effective, number_initial_evaluations)
        _LOGGER.info("Performing initial sampling...")
        region = (
            design_space
            if initial_region is None
            else initial_region.grown(design_space, initial_region_growth)
        )
        initial_designs = _initial_sample(
            initial_sampling_function,
            region,
            initial_count,
            generator,
            initial_sampling_options,
            allow_repeated_evaluations,
        )
        evaluation_started = time.perf_counter()
        initial_evaluation = _evaluate_bottom_up(
            bottom_up_mapping, initial_designs, allow_infinite=True
        )
        selected_measures = _chosen_measure(initial_evaluation, use_performance)
        evaluation_seconds = time.perf_counter() - evaluation_started
        lower, upper = _limits_for_width(lower, upper, selected_measures.shape[1])
        labels = classify_designs(selected_measures, lower, upper)
        designs = initial_designs.copy()
        fitting_started = time.perf_counter()
        model = classifier_trainer(designs, labels, two_class_options, one_class_options)
        all_performance = initial_evaluation.performance
        all_physical = initial_evaluation.physical_feasibility
        evaluated_rows, fits = initial_designs.shape[0], 1
        _LOGGER.info(
            "Initial model fitted: new evaluations %d; evaluation %.3g s, fitting %.3g s",
            evaluated_rows,
            evaluation_seconds,
            time.perf_counter() - fitting_started,
        )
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
    # In-run ledger: the training rows and every evaluated row.
    known = _stable_unique_rows(designs)

    history = _RoundHistory[SvmActiveLearningIteration](
        retain_trace, trace_sink, policy.retain_final
    )
    stop_reason = LearningStopReason.ITERATIONS_COMPLETED
    proposal_rounds = 0
    for iteration in range(1, iterations + 1):
        budget_stop = _budget_stop_reason(effective, evaluated_rows)
        if budget_stop is not None:
            stop_reason = budget_stop
            break
        # The round passed the budget check, so it requests proposals and counts once, also
        # with a retry pool and also when it ends without a novel design.
        proposal_rounds += 1
        _LOGGER.info("Starting iteration %d...", iteration)
        proposal_started = time.perf_counter()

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
            _LOGGER.info(
                "No new unique samples to evaluate in iteration %d. "
                "Trying a candidate pool of %d rows...",
                iteration,
                retry_count,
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

        # Evaluate the selection within the budget; decide finality before the refit.
        # A round starts only with budget left, so the truncation keeps at least one row
        # of a nonempty selection: an empty selection means that the retry found nothing.
        selected = selected[: _remaining_evaluations(effective, evaluated_rows)]
        proposal_seconds = time.perf_counter() - proposal_started
        is_final = _is_final_round(
            effective, iteration, evaluated_rows, selected.shape[0], stop_without_progress=True
        )
        evaluation = BottomUpEvaluation(None, None)
        new_labels = np.empty(0, dtype=bool)
        parameters_before: object | None = None
        model_before: ClassificationModel | None = None
        evaluation_seconds = fitting_seconds = 0.0
        if selected.shape[0]:
            # Only a refit keeps a snapshot: the cadence counts completed updates.
            # With retain_final, the history also holds the state of a refit that the
            # cadence skips, in case an empty round ends the run.
            parameters_before, model_before = history.snapshot_before_update(
                policy, model, iterations, actual_final=is_final
            )
            evaluation_started = time.perf_counter()
            evaluation = _evaluate_bottom_up(bottom_up_mapping, selected, allow_infinite=True)
            selected_measures = _chosen_measure(evaluation, use_performance)
            evaluation_seconds = time.perf_counter() - evaluation_started
            lower, upper = _limits_for_width(lower, upper, selected_measures.shape[1])
            new_labels = classify_designs(selected_measures, lower, upper)
            designs = np.vstack((designs, selected))
            labels = np.concatenate((labels, new_labels))
            all_performance = _append_optional(all_performance, evaluation.performance)
            all_physical = _append_optional(all_physical, evaluation.physical_feasibility)
            known = _stable_unique_rows(np.vstack((known, selected)))
            fitting_started = time.perf_counter()
            model = classifier_trainer(designs, labels, two_class_options, one_class_options)
            fitting_seconds = time.perf_counter() - fitting_started
            evaluated_rows += selected.shape[0]
            fits += 1
        else:
            # The round keeps its record, and the run stops after it (see below).
            _LOGGER.warning(
                "No new points to evaluate found in iteration %d. %s.", iteration, "Stopping"
            )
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
        _LOGGER.info(
            "Done with iteration %d: new evaluations %d; proposal %.3g s, evaluation %.3g s, "
            "fitting %.3g s",
            iteration,
            selected.shape[0],
            proposal_seconds,
            evaluation_seconds,
            fitting_seconds,
        )
        # A round without a novel design after the retry stops the run.
        if not selected.shape[0]:
            stop_reason = LearningStopReason.NO_NOVEL_DESIGNS
            break

    _LOGGER.info("Completed %d rounds; %s", history.completed_rounds, stop_reason.value)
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
        completed_rounds=history.completed_rounds,
        proposal_rounds=proposal_rounds,
        evaluation_ledger=known,
        final_checkpoint=history.final_checkpoint,
        elapsed_seconds=time.perf_counter() - started,
        predicate=ClassificationPredicate(measure_choice, lower, upper),
    )
