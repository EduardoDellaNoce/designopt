# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Support-vector classifiers that learn which designs meet response limits.

A design gets the label True when every selected response satisfies its inclusive limits
(:func:`classify_designs`). A classifier fitted to labeled designs predicts the label of a
new design without an expensive evaluation. :func:`train_svm_active` selects the designs
to evaluate by active learning. The classifier fits only the Boolean labels, so infinite
responses are valid evaluation results.

Support-vector machine (SVM). An SVM separates the two labels with a boundary that depends
only on selected training points, the support vectors. For each design it returns a signed
decision score. The sign gives the predicted side of the boundary. The magnitude is not
necessarily a distance in design coordinates, and its scale depends on the estimator. A score
near zero marks a design near the boundary, where the predicted label is least certain.

Kernel. The Gaussian, or radial basis function (RBF), kernel
``exp(-||u - v||**2 / s**2)`` compares two standardized designs ``u`` and ``v``. The kernel
scale ``s`` sets how far the influence of one training point reaches. scikit-learn uses
``gamma = 1 / s**2`` instead. The box constraint ``C`` sets the penalty of a training point
on the wrong side of the boundary. A large ``C`` follows the training labels closely; a
small ``C`` gives a smoother boundary.

Preprocessing. The fit gives each label the same total observation weight: a uniform class
prior. A rare label, often the True label of a demanding requirement, then keeps the same
influence on the boundary as the common label. These weights scale the box constraint of
each row. With unit observation weights, the result equals scikit-learn
``class_weight='balanced'``. The fit also standardizes each design column with the
weighted mean and standard deviation, so the kernel geometry does not depend on the units
of the design variables. A column without spread is only centered.

One-class model. Before both labels are observed, no boundary between them can be fitted.
A one-class SVM then learns a boundary around the observed designs. Designs near that
envelope are where the other label can appear, so active learning can start from one label.

Hyperparameter search. ``C`` and ``s`` change the boundary strongly, and no single pair
suits every problem. The two-class fit can therefore select them by random search with
cross-validation. Random search needs no model of the score, and for a fixed budget it
covers each influential parameter better than a grid does. A validation partition splits
the training rows into folds. The fit without the rows of one fold predicts those rows:
out-of-fold predictions. Each fold standardizes and weights its own training rows, so no
validation row influences the preprocessing of the fit that predicts it. The score of a
pair is the balanced accuracy, the mean of the two class recalls, of all out-of-fold
predictions together: the pooled score. The pooled score gives each class equal weight.
Without observation weights, rows within each class have equal weight. The pooled score is
steadier than a mean of fold scores when the folds are small, as early in active learning.
Stratified folds hold about the same share of each label.

Active learning. Each round draws a pool of candidate designs, ranks it by absolute decision
score, and evaluates the candidates nearest zero (uncertainty sampling). The new labels
refine the boundary where the classifier is least certain. The evaluation ledger records
the coordinates of every training and evaluated design. Exact coordinates identify a known
design; nearby coordinates remain distinct.

Limits. The fitted boundary reproduces the labels of the evaluated designs only
approximately, and it certifies no accuracy at unseen designs. A classifier resumed with
labels of another rule would answer neither question, so a resumed run requires the
:class:`ClassificationPredicate` of the earlier labels.

Examples
--------
>>> import numpy as np
>>> from designoptpy.surrogate import classify_designs, train_svm_classifier
>>> x = np.linspace(0.0, 1.0, 21).reshape(-1, 1)
>>> labels = classify_designs(x, upper_limits=0.5)
>>> model = train_svm_classifier(x, labels)
>>> model.predict(np.array([[0.1], [0.9]])).labels
array([ True, False])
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
        Flattened labels.

    Raises
    ------
    ValueError
        If any value is NaN, infinite, or not 0/1. A signed encoding such as -1/+1 is an
        error, so a label is never guessed.
    """
    if not is_binary_label_array(value):
        raise ValueError("labels must contain boolean or finite 0/1 values")
    return np.asarray(value, dtype=np.bool_).reshape(-1)


@dataclass(frozen=True, slots=True, eq=False)
class ClassificationPrediction(ImmutableArrayRecord):
    """Predicted labels and signed decision scores of a classifier.

    Fields cannot be reassigned, and the arrays are read-only copies.

    Parameters
    ----------
    labels : array_like of bool or 0/1, shape (n_sample,)
        Predicted labels; True means that the design meets the selected limits. Stored
        as a flattened Boolean array.
    decision_score : array_like of float, shape (n_sample,)
        Finite signed decision scores (see the module docstring). A positive score favors
        the label True and a negative score the label False. The score nearest zero is the
        least certain. Stored as a flattened float64 array.

    Raises
    ------
    ValueError
        If a label is not Boolean or finite 0/1, a score is not real or not finite, or
        the label and score counts differ.
    """

    labels: BoolArray
    decision_score: FloatArray

    def __post_init__(self) -> None:
        """Check the labels and scores and store them as flattened read-only copies."""
        labels = _binary_labels(self.labels)
        score = _real_numeric_array(self.decision_score, "decision_score").reshape(-1)
        if score.shape != labels.shape or np.any(~np.isfinite(score)):
            raise ValueError("classification labels and decision scores must be finite and aligned")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "decision_score", score)
        ImmutableArrayRecord.__post_init__(self)


def validate_classification_batch(
    prediction: ClassificationPrediction, expected_rows: int
) -> ClassificationPrediction:
    """Check that a classifier prediction holds one label for each query row.

    Parameters
    ----------
    prediction : ClassificationPrediction
        Classifier output.
    expected_rows : int
        Number of query rows, at least 0.

    Returns
    -------
    ClassificationPrediction
        The same object, unchanged.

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
    """Interface of a fitted classifier that keeps its training data.

    A class matches this protocol by its members, without inheritance (structural typing).
    :func:`train_svm_active` reads the training data to resume a run from the model.
    """

    @property
    def design_samples(self) -> FloatArray:
        """Finite training designs, one row per design, shape ``(n_sample, n_design)``."""
        ...

    @property
    def labels(self) -> BoolArray:
        """Training labels, shape ``(n_sample,)``, aligned with :attr:`design_samples`."""
        ...

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Classify designs and return their labels and signed decision scores.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite designs, one row per design, shape ``(n_query, n_design)``.

        Returns
        -------
        ClassificationPrediction
            One label and one finite score per query row.
        """
        ...


class ClassificationTrainer(Protocol):
    """Interface of a function or callable object that fits a :class:`ClassificationModel`.

    :func:`train_svm_active` calls it with all training data after the initial evaluation
    and after each round. A callable matches by its signature (structural typing).
    """

    def __call__(
        self,
        design_samples: FloatArray,
        labels: BoolArray,
        two_class_options: Mapping[str, object] | None,
        one_class_options: Mapping[str, object] | None,
    ) -> ClassificationModel:
        """Fit a classifier to labeled designs.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite training designs, one row per design, with ``n_samples >= 1``.
        labels : ndarray of bool, shape (n_samples,)
            Training labels. All labels can be equal; the trainer then fits a one-class
            model.
        two_class_options, one_class_options : mapping or None
            Options of :func:`train_svm_active`, passed unchanged.

        Returns
        -------
        ClassificationModel
            Fitted classifier that retains ``design_samples`` and ``labels``.
        """
        ...


@dataclass(slots=True)
class SklearnSvmClassifier:
    """Fitted scikit-learn SVM with its training data and standardization.

    :func:`train_svm_classifier` builds it around an ``SVC`` (two labels) or a
    ``OneClassSVM`` (one label). Callers pass designs in original coordinates; the adapter
    applies the stored standardization before every estimator call.

    Parameters
    ----------
    estimator : sklearn-compatible estimator
        Fitted estimator with ``decision_function`` and, for two labels, ``predict``. It
        works in standardized coordinates when ``center`` is set.
    design_samples : ndarray, shape (n_sample, n_design)
        Finite training designs in original coordinates, at least one row. Stored as a
        float64 copy.
    labels : array_like of bool or 0/1, shape (n_sample,)
        Training labels. Stored as a Boolean copy.
    one_class_label : bool or None, default=None
        The sole label of a one-class fit. None selects two-class prediction.
    center, scale : ndarray of shape (n_design,) or None, default=None
        Standardization ``(x - center) / scale`` of the estimator input, with finite
        ``center`` and positive finite ``scale``. Give both or neither; None passes
        original coordinates. Stored as copies.
    box_constraint : float or None, default=None
        Box constraint ``C`` of a two-class fit. None when unknown or for a one-class fit.
    kernel_scale : float or None, default=None
        Kernel scale ``s`` in standardized units, ``gamma = 1 / s**2``. None when the
        estimator ``gamma`` is not a positive number.
    search_score : float or None, default=None
        Pooled balanced accuracy of the selected pair in the hyperparameter search, in
        ``[0, 1]``. None when no search ran.
    training_score : float or None, default=None
        Balanced accuracy of the estimator on its own training rows, in ``[0, 1]``, with
        the observation weights of the fit. A score below one shows a refit that does not
        reproduce every training label. None for a one-class fit or when not computed.

    Raises
    ------
    ValueError
        If ``design_samples`` is not a finite real matrix with at least one row. If a
        label is not Boolean or finite 0/1, or the label count differs from the row
        count. If ``one_class_label`` differs from a training label. If only one of
        ``center`` and ``scale`` is given, or they are not finite vectors of the design
        width with positive ``scale``.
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
    training_score: float | None = None

    def __post_init__(self) -> None:
        """Check the training data and the standardization, and store copies."""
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
        """Whether the adapter holds a one-class fit (:attr:`one_class_label` is set)."""
        return self.one_class_label is not None

    def decision_function(self, designs: FloatArray) -> FloatArray:
        """Return signed decision scores that are positive for the label True.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Finite designs in original coordinates, with the training width. Zero rows
            are valid.

        Returns
        -------
        ndarray of shape (n_samples,)
            Finite scores. A positive score predicts True and a negative score predicts
            False, for two-class and one-class fits alike.

        Raises
        ------
        ValueError
            If ``designs`` is not a finite matrix with the training width, or the estimator
            returns nonfinite scores or not one score per row.

        Notes
        -----
        A one-class estimator scores its own label as positive. When that label is False,
        the method negates the scores, so the zero level separates the predicted labels in
        a plot. The method does not call the estimator ``predict``, so a two-class fit
        evaluates its kernel once per query.
        """
        samples, score = self._standardized_scores(designs)
        rows = samples.shape[0]
        # Report malformed scores with the messages of predict. A two-class fit has one
        # estimator label per query, so there a misaligned score fails the label alignment.
        if np.any(~np.isfinite(score)) or (self.one_class_label is None and score.shape != (rows,)):
            raise ValueError("classification labels and decision scores must be finite and aligned")
        if score.shape != (rows,):
            raise ValueError("classification_batch must match query rows")
        return -score if self.one_class_label is False else score

    def _standardized_scores(self, designs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Check and standardize designs; return them with the raw estimator scores.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite designs, one row per design, with the training width. Zero rows are
            valid.

        Returns
        -------
        samples : ndarray of shape (n_samples, n_dimensions)
            The designs in the standardized coordinates of the estimator.
        score : ndarray
            Flattened scores in the sign convention of the estimator. Their finiteness and
            count are not checked, so each caller reports a malformed score vector with
            its own messages.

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
        score = _real_numeric_array(decision_function(samples), "decision_score").reshape(-1)
        return samples, score

    @property
    def support_vectors_(self) -> FloatArray:
        """Support vectors in original design coordinates, shape ``(n_support, n_design)``.

        The rows are copies of the training rows that the estimator lists in ``support_``,
        or in the ``support_`` of the last step of a pipeline. An estimator that lists
        none gives an empty ``(0, n_design)`` matrix.
        """
        estimator = cast(Any, self.estimator)
        indices = getattr(estimator, "support_", None)
        if indices is None and hasattr(estimator, "steps"):
            indices = getattr(estimator.steps[-1][1], "support_", None)
        if indices is None:
            return np.empty((0, self.design_samples.shape[1]))
        return self.design_samples[np.asarray(indices, dtype=np.int64)].copy()

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Classify designs given in original coordinates.

        Parameters
        ----------
        designs : numpy.ndarray
            Finite designs, one row per design, with the training width. Zero rows are
            valid.

        Returns
        -------
        ClassificationPrediction
            One label and one finite score per row. A two-class fit takes the labels from
            the estimator ``predict``. A one-class fit gives ``one_class_label`` inside its
            boundary, zero level included. The scores are those of
            :meth:`decision_function`, positive for the label True.

        Raises
        ------
        ValueError
            If ``designs`` is not a finite matrix with the training width, or the
            estimator returns nonfinite scores, nonbinary labels, or not one per row.
        """
        samples, score = self._standardized_scores(designs)
        if samples.shape[0] == 0:
            return ClassificationPrediction(np.empty(0, dtype=bool), np.empty(0))
        # The labels come first; the prediction record then checks the scores against them.
        # A one-class estimator scores its own label as positive.
        if self.one_class_label is not None:
            predicted = np.where(score >= 0, self.one_class_label, not self.one_class_label)
        else:
            predicted = _binary_labels(cast(Any, self.estimator).predict(samples))
        if self.one_class_label is False:
            score = -score
        return validate_classification_batch(
            ClassificationPrediction(predicted, score), samples.shape[0]
        )


SVM_HYPERPARAMETER_SEED = 0
"""Seed of the SVM hyperparameter search when :func:`train_svm_classifier` gets no ``rng``.

A fixed seed makes repeated default fits of the same data select the same hyperparameters.
"""

SVC_RANDOM_STATE = 0
"""Default ``random_state`` of each ``SVC`` that :func:`train_svm_classifier` fits.

Without an explicit ``random_state``, scikit-learn draws the seed of each fit from the
legacy global NumPy stream (``numpy.random``), so every fit would advance the stream of the
caller. The seed does not change a fit without probability estimates.
"""

_SVM_SEARCH_RANGE = (1e-3, 1e3)
"""Log-uniform search range of the box constraint and of the kernel scale."""

_SVM_SCORE_TIE_TOLERANCE = 1e-12
"""Largest difference of two balanced accuracies that the search treats as a tie.

Equal accuracies can differ in the last bits, because different row sets round differently.
"""


def _validate_repartition(value: object) -> None:
    """Raise TypeError unless a ``repartition`` value is a built-in bool."""
    if not isinstance(value, bool):
        raise TypeError("repartition must be bool")


@dataclass(frozen=True, slots=True)
class SvmKFoldValidation:
    """Stratified k-fold validation of the SVM hyperparameter search (the default).

    The search deals the training rows to ``K = min(fold_count, n_rows)`` stratified folds,
    so every row gets one out-of-fold prediction. Cost: ``K * hyperparameter_trials``
    SVC fits per two-class model, plus the refits of the tied best pairs.

    Attributes
    ----------
    fold_count : int, default=5
        Requested number of folds, at least 2. Fewer rows than folds give one fold per
        row. More folds train each fit on more rows and cost more fits.
    repartition : bool, default=False
        False deals the folds once and scores every trial on them. True deals new folds
        for every trial.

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
    ``k``. The rows of one label occupy consecutive positions, and the dealing never gives
    two consecutive positions to one fold. So when each label has at least two rows, every
    training part keeps both labels. This holds also for a label with fewer rows than
    folds, which scikit-learn ``StratifiedKFold`` rejects; that label is then absent from
    some validation folds, which the pooled score tolerates.

    Tradeoff of ``repartition=True``: one fixed partition favors the settings that suit
    its particular folds. New folds for every trial average out this partition luck, so
    the selected setting is more robust. But each score then mixes the quality of the
    setting with the luck of its partition, so a reliable choice needs more trials, about
    twice as many. With one trial, both choices draw the same partition.
    """

    fold_count: int = 5
    repartition: bool = False

    def __post_init__(self) -> None:
        """Check the fields and store ``fold_count`` as a built-in ``int``."""
        object.__setattr__(
            self, "fold_count", validate_integer(self.fold_count, "fold_count", minimum=2)
        )
        _validate_repartition(self.repartition)


@dataclass(frozen=True, slots=True)
class SvmHoldoutValidation:
    """Stratified holdout validation of the SVM hyperparameter search.

    The search keeps a share of the rows of each label apart as validation rows and trains
    each trial once on the other rows. The trial score uses only the validation rows.
    Cost: ``hyperparameter_trials`` SVC fits per two-class model, plus the refits of the
    tied best pairs, the cheapest
    validation. Tradeoff: each score rests on fewer rows than a k-fold score.

    Attributes
    ----------
    fraction : float
        Share of the rows of each label that validates, in ``(0, 1)``. No default.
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
        """Check the fields and store ``fraction`` as a built-in ``float``."""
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
    """Caller-supplied fold assignment of the SVM hyperparameter search.

    ``folds[i]`` is the zero-based fold of training row ``i``. As in k-fold validation,
    every row validates once. Cost: ``K * hyperparameter_trials`` SVC fits for ``K``
    folds, plus the refits of the tied best pairs. A supplied partition draws no random
    numbers and cannot repartition.

    Attributes
    ----------
    folds : ndarray of int, shape (n_rows,)
        Zero-based fold of each training row. No default. Stored as a read-only ``int64``
        copy.

    Raises
    ------
    ValueError
        If ``folds`` is not a one-dimensional array of nonnegative integers, or if a fold
        number exceeds the ``int64`` maximum.

    Notes
    -----
    A supplied partition fits one training set with a fixed row count. Use it with
    :func:`train_svm_classifier`. :class:`PeriodicSearchSvmTrainer` rejects it, because
    an active-learning run adds rows at every update.

    A search checks the partition before any fit. It requires one fold per training row,
    folds numbered ``0`` to ``K - 1`` without gaps, at least two folds, and both labels in
    the training part (the rows outside the fold) of every fold.
    """

    folds: IntArray

    def __post_init__(self) -> None:
        """Check the fold assignment and store a read-only ``int64`` copy."""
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
    """Check a ``search_validation`` value; replace None by ``SvmKFoldValidation()``.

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
    """Return observation weights normalized to a uniform class prior (see the module docstring).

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
        ``1 / K``, so all weights sum to one. With unit weights, ``n`` times these weights
        is the scikit-learn ``class_weight='balanced'`` value ``n / (K * n_k)``.

    Raises
    ------
    ValueError
        If a class present in ``target`` has zero total weight.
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
        Class-prior weights that sum to one (see :func:`_class_prior_weights`).
    center, scale : ndarray of shape (n_dimensions,)
        Weighted standardization of the estimator input.

    Raises
    ------
    ValueError
        If a class present in ``target`` has zero total weight.

    Notes
    -----
    The result depends only on the training rows, not on ``C`` or the kernel scale, so
    the hyperparameter search prepares each fold once for all trials.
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
        Training designs after the standardization of :func:`_svc_standardization`.
    target : ndarray of bool, shape (n_samples,)
        Training labels with both labels present.
    prior : ndarray of shape (n_samples,)
        Class-prior weights of the same rows, from :func:`_svc_standardization`.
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
    The function passes ``n`` times the class-prior weights as ``sample_weight``, so
    scikit-learn uses the box constraint ``C * n * w_j`` for row ``j``. The weights then
    average one, and ``C`` keeps its usual scale.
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
    """Assign each row to one of ``min(fold_count, n_rows)`` stratified folds.

    The dealing rule and its guarantee are in :class:`SvmKFoldValidation`.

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

    The count rule is in :class:`SvmHoldoutValidation`.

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
        True for a validation row. Both the validation and the training rows hold both
        labels.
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
        The training rows and validation rows of each fold, as from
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
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Score random pairs of box constraint and kernel scale by cross-validation.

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
    box_constraints, kernel_scales, scores : ndarray of shape (trials,)
        The pair of each trial and its pooled balanced accuracy over the validated rows,
        in trial order. :func:`train_svm_classifier` selects the pair.

    Raises
    ------
    ValueError
        If a supplied partition is invalid, or if the validated rows or the training part
        of a fold have zero total weight for a label. Both checks run before any fit.

    Notes
    -----
    The steps are listed in :func:`train_svm_classifier`. A static partition prepares the
    class-prior weights and the standardization of each fold once, before the trial loop;
    with ``repartition=True`` each trial prepares the folds of its own partition.

    Without observation weights, each class recall is the exact ratio of correct rows to
    validated rows of the class, the value of scikit-learn ``balanced_accuracy_score``.
    With observation weights, a row counts with its weight. The score equals one minus
    the pooled misclassification rate when the weights of each class are normalized to a
    class prior of one half.

    All random draws occur before the trials and the scores are stored by trial index, so
    the result does not depend on the worker count or the thread schedule. The libsvm fit
    releases the interpreter lock, so threads run fits in parallel. Cost: ``F * trials``
    SVC fits for ``F`` folds per partition.
    """
    from scipy.stats import loguniform

    low, high = _SVM_SEARCH_RANGE
    box_constraints = loguniform(low, high).rvs(size=trials, random_state=generator)
    kernel_scales = loguniform(low, high).rvs(size=trials, random_state=generator)
    # The partitions are drawn after the trial values and before any fit.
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
        """Weight and standardize the training rows of each fold; see ``_PreparedFold``."""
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
        """Fit trial ``trial`` on every fold; return out-of-fold labels, False elsewhere."""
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
        scores[trial] = _balanced_accuracy(
            target[validated],
            predicted[validated],
            None if weights is None else weights[validated],
        )
    return box_constraints, kernel_scales, scores


def _balanced_accuracy(
    target: BoolArray, predicted: BoolArray, weights: FloatArray | None
) -> float:
    """Return the mean of the two class recalls of predicted labels.

    Parameters
    ----------
    target, predicted : ndarray of bool, shape (n_rows,)
        True and predicted labels. Both labels occur in ``target`` with positive weight.
    weights : ndarray of shape (n_rows,) or None
        Nonnegative observation weights; a row counts with its weight. None counts each
        row once, and each recall is then the exact ratio of correct rows to class rows.

    Returns
    -------
    float
        The balanced accuracy in ``[0, 1]``, the value of scikit-learn
        ``balanced_accuracy_score``.
    """
    if weights is None:
        true_rows = np.count_nonzero(target)
        false_rows = target.shape[0] - true_rows
        false_recall = np.count_nonzero(~predicted & ~target) / false_rows
        true_recall = np.count_nonzero(predicted & target) / true_rows
        return float(0.5 * (false_recall + true_recall))
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(target, predicted, sample_weight=weights))


def _refit_tied_trials(
    standardized: FloatArray,
    target: BoolArray,
    prior: FloatArray,
    weights: FloatArray | None,
    metadata: FitMetadataPolicy,
    options: Mapping[str, object],
    box_constraints: FloatArray,
    kernel_scales: FloatArray,
    scores: FloatArray,
) -> tuple[int, SVC, float]:
    """Refit the best search trials on all rows and select one by its training accuracy.

    Parameters
    ----------
    standardized, target, prior, weights, metadata, options
        All training rows prepared as for the final fit: standardized designs, labels,
        class-prior weights, observation weights or None, fit metadata, and other ``SVC``
        options.
    box_constraints, kernel_scales, scores : ndarray of shape (trials,)
        The trial pairs and their search scores, from :func:`_search_svc_hyperparameters`.

    Returns
    -------
    trial : int
        The selected trial.
    estimator : sklearn.svm.SVC
        Its refit on all rows, in standardized coordinates.
    training_score : float
        The balanced accuracy of that refit on the training rows.

    Notes
    -----
    A trial is tied when its score lies within :data:`_SVM_SCORE_TIE_TOLERANCE` of the
    best score. Among the tied trials, the largest training balanced accuracy wins (with
    the same tolerance), then the larger box constraint, then the first trial. Cost: one
    SVC fit per tied trial; the selected refit is the final model.
    """
    tied = np.flatnonzero(scores >= scores.max() - _SVM_SCORE_TIE_TOLERANCE)
    refits = []
    for trial in tied:
        estimator = _fit_standardized_svc(
            standardized,
            target,
            prior,
            metadata,
            options,
            float(box_constraints[trial]),
            float(kernel_scales[trial]) ** -2.0,
        )
        accuracy = _balanced_accuracy(target, estimator.predict(standardized), weights)
        refits.append((int(trial), estimator, accuracy))
    best_accuracy = max(accuracy for _, _, accuracy in refits)
    accurate = [refit for refit in refits if refit[2] >= best_accuracy - _SVM_SCORE_TIE_TOLERANCE]
    # max keeps the first of equal box constraints, so the earliest trial wins a full tie.
    return max(accurate, key=lambda refit: box_constraints[refit[0]])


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
    """Fit a Gaussian-kernel SVM classifier, with a hyperparameter search for two labels.

    With both labels, the function fits an ``SVC`` and, by default, selects the box
    constraint ``C`` and the kernel scale ``s`` by cross-validated random search. With one
    label, it fits a ``OneClassSVM``. Both fits standardize the designs with class-prior
    weights, and the two-class fit also weights its rows by them (see the module docstring).

    Parameters
    ----------
    design_samples : ndarray, shape (n_sample, n_design)
        Finite training designs, at least one row.
    labels : array_like of bool or 0/1, shape (n_sample,)
        Training labels, for example from :func:`classify_designs`.
    two_class_options, one_class_options : mapping or None, default=None
        Keyword overrides of the ``SVC`` and ``OneClassSVM`` constructors. Both
        default to ``kernel="rbf"``. The one-class fit and a two-class fit without a search use
        ``gamma = 1 / d``: the kernel scale ``s = sqrt(d)`` for ``d`` design variables,
        which keeps typical kernel values of order one as ``d`` grows. The one-class fit
        also sets ``nu=0.05``. A ``gamma`` override acts on standardized designs, not in
        design units. ``two_class_options`` can set ``C`` and ``gamma`` only with
        ``hyperparameter_trials=None``. A ``class_weight`` option multiplies the
        class-prior weights. ``two_class_options`` defaults to
        ``random_state=SVC_RANDOM_STATE``, and the one-class fit restores the global NumPy
        stream, so a fit leaves ``numpy.random`` unchanged.
    sample_weight : ndarray of shape (n_sample,) or None, default=None
        Nonnegative observation weights. None means unit weights. Each label needs a
        positive total weight.
    fit_metadata : FitMetadataPolicy or None, default=None
        Keywords of the estimator ``fit`` calls, kept aligned with the rows of each fold.
        None uses ``FitMetadataPolicy()``.
    hyperparameter_trials : int or None, default=50
        Number of random ``(C, s)`` pairs of the two-class search, at least 1. A search
        makes ``F * hyperparameter_trials`` SVC fits, where ``F`` is the fold count of the
        partition (``F = 1`` for a holdout), plus one refit per tied best pair. The
        defaults make at least 251 fits from five rows on. None fits once with ``C = 1``
        and ``s = sqrt(d)``, or with the values in ``two_class_options``. Tradeoff: the
        fixed fit is much faster but can classify worse. A two-class fit whose smaller
        label has fewer than two rows also uses the fixed values, because no partition can
        then keep both labels in every training part.
    rng : numpy.random.Generator, int, or None, default=None
        Source of the trial pairs and of the partition shuffles. None seeds a new
        generator with :data:`SVM_HYPERPARAMETER_SEED`, so repeated default fits select
        the same pair. An integer seeds a new generator. A generator is used and advanced.
    search_workers : int, default=1
        Number of threads that fit the search trials, at least 1. Every value selects the
        same pair and score, because every random draw occurs before the fits and the
        scores are kept by trial index. When a search runs, a value above 1 requires that
        ``random_state`` in ``two_class_options`` stays an integer, as it is by default:
        otherwise each ``SVC`` fit draws its seed from a shared random state in the order
        of the thread schedule.
        Threads help from about 200 training rows (measured 0.88 s to 0.36 s for one
        search on 200 rows with 4 workers); at 40 rows they gave no gain. Without a
        search, the value has no effect.
    search_validation : SvmSearchValidation or None, default=None
        Validation partition of the search: :class:`SvmKFoldValidation`,
        :class:`SvmHoldoutValidation`, or :class:`SvmPartitionValidation`. None selects
        ``SvmKFoldValidation()``: five stratified folds, dealt once for all trials.
        Without a search, the value has no effect.

    Returns
    -------
    SklearnSvmClassifier
        The fitted adapter with copies of the training data, the standardization, the
        selected ``box_constraint`` and ``kernel_scale``, the ``search_score``, and, for
        two labels, the ``training_score``. A single-label input gives a one-class fit
        that records its label.

    Raises
    ------
    ValueError
        If the designs are not a finite matrix with at least one row, or the labels are
        not binary or not one per row. If ``hyperparameter_trials`` or ``search_workers``
        is below 1. If a two-class fit gets ``C`` or ``gamma`` in ``two_class_options``
        while ``hyperparameter_trials`` is not None. If ``sample_weight`` is invalid (see
        :func:`~designoptpy.surrogate.fitting.observation_weights`) or a label has zero
        total weight. If a search runs and ``search_workers`` is above 1 while
        ``two_class_options`` sets ``random_state`` to a value that is not an integer. If a
        search runs and a supplied partition is invalid (see
        :class:`SvmPartitionValidation`), or the validated rows or the training part of a
        fold have zero total weight for a label. The search checks these before any fit.
    TypeError
        If ``hyperparameter_trials`` is neither an integer nor None, ``search_workers``
        is not an integer, or ``search_validation`` is neither a validation record nor
        None.

    Notes
    -----
    The search runs when ``hyperparameter_trials`` is an integer and each label has at
    least two rows. It has four steps:

    1. Draw ``hyperparameter_trials`` pairs of ``C`` and ``s``, independently and
       log-uniformly from ``[1e-3, 1e3]``: six orders of magnitude around the unit values
       that suit standardized designs.
    2. Draw the partition of ``search_validation``, after the pairs and before any fit:
       one partition for all trials, or one per trial in trial order with
       ``repartition=True``.
    3. Fit each pair on the training part of each fold, with the class-prior weights and
       the standardization of that part. Score the pair by the pooled balanced accuracy
       of its out-of-fold predictions. K-fold and supplied partitions validate every row
       once; a holdout validates only its validation rows. With ``sample_weight``, each
       row counts with its weight.
    4. Refit every pair with the best score (a tie within ``1e-12``) on all rows. Keep
       the refit with the best training balanced accuracy, then the larger ``C``, then
       the first trial.

    Tie-break. With few rows, many pairs reach the same pooled score, often 1. Some of
    them, such as a very small ``C`` with a large ``s``, predict one label for every row
    after the refit, so the first tied pair can be degenerate. The training accuracy of
    the refit exposes such a pair, and a larger ``C`` follows the training labels more
    closely. Tradeoff: each tied pair costs one more SVC fit, at most
    ``hyperparameter_trials`` fits, and the selected pair can differ from the first best
    trial.

    One-class fit. With unit observation weights and exact optimization, ``nu=0.05``
    bounds the fraction of training errors from above and the fraction of support vectors
    from below. The boundary then encloses about 95 percent of the observed designs. These
    bounds do not certify accuracy on unseen designs.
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
        # OneClassSVM has no random_state option, so its fit draws one seed from the legacy
        # global NumPy stream. The seed does not change the fit; restore the stream of the caller.
        global_stream = np.random.get_state()
        try:
            estimator.fit((samples - center) / scale, **metadata.keywords(estimator, weights))
        finally:
            np.random.set_state(global_stream)
        return SklearnSvmClassifier(
            estimator,
            samples,
            target,
            bool(unique[0]),
            center,
            scale,
            kernel_scale=_kernel_scale_of(options["gamma"]),
        )

    options = {"kernel": "rbf", "random_state": SVC_RANDOM_STATE}
    if two_class_options is not None:
        options.update(cast(dict[str, Any], dict(two_class_options)))
    if hyperparameter_trials is not None and {"C", "gamma"} & set(options):
        raise ValueError(
            "two_class_options can set C or gamma only with hyperparameter_trials=None"
        )
    minority = int(min(np.count_nonzero(target), np.count_nonzero(~target)))
    search_score: float | None = None
    prior, center, scale = _svc_standardization(samples, target, weights)
    standardized = (samples - center) / scale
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
        box_constraints, kernel_scales, scores = _search_svc_hyperparameters(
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
        # Refit the tied best pairs and keep one by training accuracy, then larger C.
        trial, estimator, training_score = _refit_tied_trials(
            standardized,
            target,
            prior,
            weights,
            metadata,
            options,
            box_constraints,
            kernel_scales,
            scores,
        )
        box_constraint = float(box_constraints[trial])
        gamma: object = float(kernel_scales[trial]) ** -2.0
        search_score = float(scores[trial])
    else:
        # Fixed fit: the caller's values, or C = 1 and kernel scale sqrt(d).
        box_constraint = float(options.pop("C", 1.0))
        gamma = options.pop("gamma", default_gamma)
        estimator = _fit_standardized_svc(
            standardized, target, prior, metadata, options, box_constraint, gamma
        )
        training_score = _balanced_accuracy(target, estimator.predict(standardized), weights)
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
        training_score,
    )


def _default_classifier_trainer(
    design_samples: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> ClassificationModel:
    """Call :func:`train_svm_classifier` with its defaults: the default trainer of a run.

    The default search has a fixed seed, so every model update of a run is reproducible.
    For a cheaper search, pass a :class:`PeriodicSearchSvmTrainer` or another
    :class:`ClassificationTrainer` to :func:`train_svm_active`.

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
    """
    return train_svm_classifier(
        design_samples,
        labels,
        two_class_options=two_class_options,
        one_class_options=one_class_options,
    )


@dataclass(slots=True)
class PeriodicSearchSvmTrainer:
    """Fit SVM classifiers and repeat the hyperparameter search only every k-th two-class fit.

    Pass an instance as ``classifier_trainer`` of :func:`train_svm_active`. A search fit
    keeps the selected pair of box constraint ``C`` and kernel scale ``s``. The next
    ``search_interval - 1`` two-class fits reuse that pair without a search. One-class
    fits do not count. The instance keeps the pair between calls, so use one instance per
    run.

    Parameters
    ----------
    search_interval : int, default=5
        Number of two-class fits per search, at least 1. 1 searches at every fit, as the
        default trainer of :func:`train_svm_active` does.
    hyperparameter_trials : int, default=50
        Number of random trials of each search, at least 1.
    rng : numpy.random.Generator, int, or None, default=None
        Search seed, forwarded to :func:`train_svm_classifier` at each search. None and an
        integer give every search the same seed; a generator advances from search to
        search.
    search_workers : int, default=1
        Threads of each search, forwarded to :func:`train_svm_classifier`.
    search_validation : SvmKFoldValidation, SvmHoldoutValidation, or None, default=None
        Validation partition of each search, forwarded to :func:`train_svm_classifier`.
        None selects five stratified folds. With ``search_interval=1``, this field gives a
        search in every round with another validation than the default trainer.

    Raises
    ------
    ValueError
        If ``search_interval`` or ``hyperparameter_trials`` is below 1. If
        ``search_validation`` is an :class:`SvmPartitionValidation`: a run adds rows at
        every update, so a fixed fold assignment would fail at a later search, after
        expensive evaluations.
    TypeError
        If ``search_interval`` or ``hyperparameter_trials`` is not an integer. If
        ``search_validation`` is neither a validation record nor None.

    Notes
    -----
    Tradeoff: a fit that reuses the pair makes one SVC fit instead of a full search (see
    ``hyperparameter_trials`` of :func:`train_svm_classifier`). So ``search_interval=k``
    removes about ``(k - 1) / k`` of the search fits of a run. But a reused pair was
    selected for fewer rows, so the classifier can be worse on the new rows than after a
    fresh search. The default trainer of :func:`train_svm_active` therefore searches in
    every round.

    A reused fit reports ``search_score=None``, because no search scored it. If a search
    cannot run, for example because the smaller label has fewer than two rows, the
    trainer keeps no pair and searches again at the next two-class fit. The reused
    ``gamma = s**-2`` comes from the recorded kernel scale and can differ from the
    searched ``gamma`` in its last bits.
    """

    search_interval: int = 5
    hyperparameter_trials: int = 50
    rng: np.random.Generator | int | None = None
    search_workers: int = 1
    search_validation: SvmSearchValidation | None = None
    _pair: tuple[float, float] | None = field(default=None, init=False, repr=False)
    _two_class_fits: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the interval, the trial count, and the validation choice."""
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
            As :func:`train_svm_classifier`, for example when ``two_class_options`` sets
            ``C`` or ``gamma`` at a search fit.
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
    """Validated sampling options of an SVM active-learning run.

    :func:`train_svm_active` builds this record from its parameters of the same names,
    which state their meaning, and stores it in the result. Fields cannot be reassigned.

    Parameters
    ----------
    iterations : int, default=30
        Number of rounds, at least 0.
    number_initial_evaluations : int, default=10
        Number of initial designs, at least 1.
    measure_choice : str or int, default="performance"
        Selects the performance or the physical feasibility measures.
        :mod:`designoptpy.surrogate.learning_boundaries` lists the accepted values. Stored in
        canonical form.
    initial_region_growth : float, default=0.1
        Growth fraction of the initial region, finite and at least 0.
    candidate_count : int, default=1000
        Candidate-pool size of each round, at least 1.
    number_new_samples_per_iteration : int, default=1
        Largest number of designs evaluated in each round, at least 1.

    Raises
    ------
    ValueError
        If a count is not a built-in integer (a bool is rejected) or is below its
        minimum, ``initial_region_growth`` is negative or not finite, or
        ``measure_choice`` selects neither performance nor physical feasibility measures.
    """

    iterations: int = 30
    number_initial_evaluations: int = 10
    measure_choice: str | int = "performance"
    initial_region_growth: float = 0.1
    candidate_count: int = 1_000
    number_new_samples_per_iteration: int = 1

    def __post_init__(self) -> None:
        """Check the fields and store the canonical ``measure_choice``."""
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
    """Record of one active-learning round: candidates, evaluated designs, and labels.

    Parameters
    ----------
    iteration : int
        One-based round number.
    model_before_update : ClassificationModel or None
        Deep copy of the classifier before the refit of this round, when the snapshot
        policy keeps it. None otherwise, and in a round without a refit.
    candidate_designs : ndarray of shape (n_candidates, n_dimensions)
        Candidate pool scored in this round; after a duplicate retry, the larger retry
        pool. Empty when ``retain_candidates`` is False.
    candidate_uncertainty : ndarray of shape (n_candidates,)
        Absolute decision score of each candidate, in pool order. A smaller value is
        nearer the boundary. Empty when ``retain_candidates`` is False.
    evaluated_designs : ndarray of shape (n_evaluated, n_dimensions)
        Designs evaluated in this round, after the novelty filter and the budget
        truncation. Empty when the round found no novel design.
    performance, physical_feasibility : ndarray or None
        Bottom-up performance and physical feasibility measures of the evaluated
        designs. None when the mapping did not return the group or the round evaluated
        nothing.
    labels : ndarray of bool, shape (n_evaluated,)
        Labels of the evaluated designs.
    response_metadata : object or None
        Response metadata of the evaluation.
    used_duplicate_retry : bool
        True when the first pool held no novel design and the round drew the larger
        retry pool (see :func:`train_svm_active`).
    model_parameters_before_update : object or None, default=None
        Parameter snapshot before the refit of this round, when the snapshot policy keeps
        it. None otherwise, and in a round without a refit.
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
    """The labeling rule of a classifier: the selected measures and their limits.

    A label is True when every selected response satisfies its inclusive limits
    (:func:`classify_designs`). A resumed run compares predicates, so that its new labels
    answer the same question as the earlier labels.

    Parameters
    ----------
    measure_choice : str or int
        Selects the performance or the physical feasibility measures.
        :mod:`designoptpy.surrogate.learning_boundaries` lists the accepted values. Stored in
        canonical form.
    lower_limits, upper_limits : scalar or array_like
        Inclusive limits, one value or one value per output. NaN marks an absent limit
        and becomes negative or positive infinity. Stored as one-dimensional read-only
        float64 copies.

    Raises
    ------
    ValueError
        If ``measure_choice`` names neither performance nor physical feasibility
        measures. If a limit is not real or is empty. If the limits cannot broadcast to a
        common width. If a lower limit exceeds its upper limit.
    """

    measure_choice: str | int
    lower_limits: FloatArray
    upper_limits: FloatArray

    def __post_init__(self) -> None:
        """Check the fields and store the canonical choice and the normalized limits."""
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
            after broadcasting to a common width. So a scalar limit matches a vector of
            equal values. Limits that cannot broadcast differ.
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
    """Result of :func:`train_svm_active`: the final classifier, its data, and the trace.

    Fields cannot be reassigned, and the arrays are read-only copies.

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
        Performance and physical feasibility measures of every design evaluated in this
        run, in evaluation order. None when any evaluation lacked the group, or when the
        run resumed an ``initial_model``, whose responses are unknown.
    lower_limits, upper_limits : ndarray of shape (n_measures,)
        Inclusive limits after NaN-to-infinity normalization. After any evaluation, they
        hold one entry per evaluated output.
    initial_designs : ndarray of shape (n_initial, n_dimensions)
        Designs evaluated by initialization. Empty after a resumed model.
    initial_evaluation : BottomUpEvaluation
        Mapping outputs of the initial designs. Both groups are None after a resumed
        model.
    options : SvmActiveLearningOptions
        Validated sampling options.
    initial_rng_state : mapping
        Bit-generator state before the first random draw, so the run can be reproduced.
    iterations : tuple of SvmActiveLearningIteration
        One record per round that requested proposals. Empty when ``retain_trace`` is
        False.
    evaluated_rows : int, default=0
        New expensive evaluations of this run, including initialization. Resumed
        observations do not count.
    stop_reason : LearningStopReason, default=LearningStopReason.ITERATIONS_COMPLETED
        The rule that stopped the run.
    model_fits : int, default=0
        Initial and update fits of this run.
    effective_options : LearningRunOptions or None, default=None
        Effective shared stop controls and route options.
    completed_rounds : int, default=0
        Rounds that evaluated at least one design and refitted the classifier, also when
        the trace is not retained. A round that found no novel design does not count.
    proposal_rounds : int, default=0
        Rounds that drew a candidate pool, also a last round without a novel design and
        also when the trace is not retained. With ``retain_trace=True`` it equals
        ``len(iterations)``. A round that the evaluation budget prevents draws no pool and
        does not count, and a retry pool adds no round.
    evaluation_ledger : ndarray of shape (n_known, n_dimensions), default=empty (0, 0) array
        Distinct coordinates of the training designs and of every design evaluated in
        this run. It holds no responses.
    final_checkpoint : SvmActiveLearningIteration or None, default=None
        Record of the final refit with its pre-update state, when the snapshot policy
        retains the final state: the default, also for streamed runs. None in
        metrics-only mode, with ``retain_final=False``, or in a run without refits. If a
        round without a novel design follows the final refit, a sparse policy keeps the
        pending pre-update state of that refit, and this field is a copy of its record
        with that state. The record in ``iterations`` and the streamed record keep the
        cadence decision.
    elapsed_seconds : float or None, default=None
        Wall-clock time of the whole call, including initialization. None only in a
        record that a caller built directly.
    predicate : ClassificationPredicate or None, default=None
        Selected measures and normalized limits that labeled the evaluated designs. Pass
        it as ``resume_predicate`` to resume from ``model``. None only in a record that a
        caller built directly.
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
    """Label the rows whose measures all lie within inclusive limits.

    Parameters
    ----------
    measures : array_like, shape (n_sample, n_measure) or (n_sample,)
        Real responses without NaN, one row per design; a vector is one measure.
        Infinite values are valid (see Returns).
    lower_limits, upper_limits : scalar or array_like, default=-inf and +inf
        Inclusive limits, one value or one value per measure. NaN marks an absent limit
        and becomes ``-inf`` or ``+inf``.

    Returns
    -------
    ndarray of bool, shape (n_sample,)
        True when every measure of the row satisfies both limits and none is ``+inf``.
        So ``-inf`` satisfies an upper-only requirement but violates a finite lower
        limit, and ``+inf`` rejects the design even without limits.

    Raises
    ------
    ValueError
        If the measures are not real, contain NaN, or are not a vector or matrix. If a
        limit cannot broadcast to the measure count. If a lower limit exceeds its upper
        limit.

    Examples
    --------
    >>> import numpy as np
    >>> classify_designs(np.array([[0.2], [0.7], [np.inf], [-np.inf]]), upper_limits=0.5)
    array([ True, False, False,  True])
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
    """Append the measures of a round to the history when both exist.

    Parameters
    ----------
    current : ndarray of shape (n_current, n_outputs) or None
        Accumulated response history, one row per design.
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
    The function removes known rows after the ranking, so a known row nearest the
    boundary cannot hide a novel row.
    """
    prediction = validate_classification_batch(model.predict(candidates), candidates.shape[0])
    uncertainty = np.abs(prediction.decision_score)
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
    """Learn which designs meet response limits, with an SVM classifier and active learning.

    The run evaluates initial designs and fits a classifier. Each round then evaluates the
    novel candidates with the smallest absolute decision score, labels them with
    :func:`classify_designs`, and refits (see the module docstring).

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Maps a design matrix to performance and physical feasibility measures.
    design_space : Box
        Inclusive domain of the candidates. The training rows of a resumed model can lie
        outside it, because a smaller domain does not invalidate earlier observations.
    lower_limits, upper_limits : scalar, array_like, or None
        Inclusive limits of the selected measures, one value or one value per measure.
        None or NaN leaves that side unbounded. For example, ``(None, 0.0)`` labels a
        design True when all its selected responses are ``<= 0``.
    iterations : int, default=30
        Number of active-learning rounds, at least 0.
    number_initial_evaluations : int, default=10
        Number of initial designs, at least 1. Not used with ``initial_model``.
    measure_choice : str or int, default="performance"
        Selects the performance or the physical feasibility measures for the labels.
        :mod:`designoptpy.surrogate.learning_boundaries` lists the accepted values. The result
        keeps both measure groups and the response metadata.
    initial_model : ClassificationModel or None, default=None
        Fitted classifier to resume from, with its training data. It replaces the initial
        evaluation and requires ``resume_predicate``.
    resume_predicate : ClassificationPredicate or None, default=None
        Rule that labeled the training data of ``initial_model``, usually the
        ``predicate`` of the earlier result. Required with ``initial_model`` and rejected
        without it. It must match ``measure_choice`` and the limits
        (:meth:`ClassificationPredicate.matches`); otherwise the run raises before any
        sampling or evaluation.
    classifier_trainer : ClassificationTrainer, default=train_svm_classifier with its defaults
        Fits the classifier after the initial evaluation and after each round. The default
        runs a full hyperparameter search at every two-class fit (see
        :func:`train_svm_classifier`). :class:`PeriodicSearchSvmTrainer` searches less
        often: faster, but the classifier can be worse.
    two_class_options, one_class_options : mapping or None, default=None
        Passed unchanged to ``classifier_trainer`` at every fit.
    initial_region : Box or None, default=None
        Region of the initial designs, inside ``design_space``. It is grown by
        ``initial_region_growth`` and clipped to ``design_space``. None samples
        ``design_space``.
    initial_region_growth : float, default=0.1
        Fraction of each design-space side length by which each face of
        ``initial_region`` moves outward (:meth:`Box.grown`), finite and at least 0.
    candidate_count : int, default=1000
        Number of candidates scored in each round, at least 1.
    number_new_samples_per_iteration : int, default=1
        Largest number of designs evaluated in each round, at least 1.
    initial_sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Generator of the initial designs.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Generator of the candidate pool of each round.
    initial_sampling_options, sampling_options : mapping or None, default=None
        Keyword arguments of the corresponding sampling function.
    rng : numpy.random.Generator, int, or None, default=None
        Random source. An integer seeds a new generator; None draws fresh operating-system
        entropy. The result saves the initial state.
    snapshot_policy : ActiveLearningSnapshotPolicy or None, default=None
        Classifier state that the round records keep from before each refit. None keeps a
        full copy before every refit. :class:`ActiveLearningSnapshotPolicy` states the
        memory and run-time cost of each mode.
    retain_candidates : bool, default=True
        Keep the candidate pool and its scores in each round record, to show why each
        design was selected. Cost: about ``8 * candidate_count * (n_dimensions + 1)``
        bytes per retained round; a retry round stores its larger retry pool.
    trace_sink : callable or None, default=None
        Receives each round record as the round completes. With ``retain_trace=False``,
        the records stream without being stored.
    allow_repeated_evaluations : bool, default=False
        False skips every design in the evaluation ledger and repeated designs within a
        batch, including repeated initial designs. Skipped designs cost no evaluation.
        True evaluates repeats. A resumed run starts its ledger from the training rows of
        the model.
    max_evaluations : int or None, default=None
        Largest number of new expensive evaluations, including initialization, at least
        0; a run without ``initial_model`` needs at least 1. Resumed observations do not
        count. The run truncates the last batch to the remaining budget. None sets no
        limit.
    retain_trace : bool, default=True
        Store every round record in ``iterations`` of the result.

    Returns
    -------
    SvmActiveLearningResult
        Final classifier, all training data, the round records, the counts and stop
        reason, and the labeling ``predicate``.

    Raises
    ------
    ValueError
        If an option, a sampler batch, a classifier prediction, or a mapping output is
        invalid. A mapping output with NaN is invalid; infinite values are valid. If
        ``max_evaluations`` is 0 without ``initial_model``. If ``initial_model`` is given
        without ``resume_predicate``, or the reverse, or the predicate does not match
        ``measure_choice`` and the limits. If the training data of ``initial_model`` are
        not finite, aligned, and of the design-space dimension.
    TypeError
        If ``snapshot_policy`` is neither a policy nor None, ``retain_trace`` is not
        bool, or the mapping result has none of the accepted forms.

    Notes
    -----
    Duplicate retry. If every candidate of a pool is known, the round draws one retry
    pool of ``max(C, min(10 * C, 2_000_000, floor(67_108_864 / (3 * d + 8))))`` rows, for
    ``C = candidate_count`` and ``d`` design variables. The rule keeps the retry pool
    within an estimated 512 MiB (``67_108_864`` doubles at ``3 * d + 8`` doubles per row)
    and never below the first pool. If the retry pool also holds no novel design, the
    round keeps its record and the run stops with ``no-novel-designs``.

    Progress. The run writes records to the logger
    ``designoptpy.surrogate.classification`` while it works. At INFO level, it reports the
    initial sampling, the initial fit, the start of each round, a retry pool, the end of
    each round, and the round count with the stop reason. At WARNING level, it reports a
    round without a novel design. A resumed run writes no initialization records. The
    records give the new evaluations and the wall-clock seconds of each stage:

    - proposal: the candidate pools, the decision scores, the novelty filter, the retry,
      and the budget truncation;
    - evaluation: the bottom-up mapping call and its output checks;
    - fitting: the classifier training.

    No stage includes the snapshot copy, and a skipped stage reports 0. The library adds
    no log handler: ``logging.basicConfig(level=logging.INFO)`` shows the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides the
    INFO records. The records change no result, count, or random draw.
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
