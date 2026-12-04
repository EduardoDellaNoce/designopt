# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validation of surrogate predictions: cross-validation and classification error envelopes.

Cross-validation. A fold is a group of observations that one fit does not use. The
function fits one model per fold on the other observations and predicts the withheld
fold. Each observation thus gets an out-of-fold prediction from a model that did not see
it, so the error metrics estimate the prediction error on new designs.

Classification error envelope. A surrogate often serves a classification: a design is
inside when its measures satisfy the requirement limits. The measures convert to
deficits (normalized violations of the limits), and a scoring policy reduces the deficits
of a design to one signed score and an inside-or-outside label. A misclassification is a
design whose predicted label differs from its evaluated label. Misclassifications are
expected near the predicted boundary, where the absolute score is small. The threshold is the
largest absolute predicted score among the observed misclassifications. It suggests an
uncertainty band: treat a prediction with ``abs(score) <= threshold`` as uncertain and
evaluate it.

The observed and the predicted measures use one fixed normalization, inferred once from a
reference, so that both scores are in the same units. An evaluated measure of ``+inf`` is
the rejection signal of a bottom-up mapping, so the conversion always rejects it.

Score stratification. :func:`find_uncertainty_score` sorts a large candidate pool by
absolute predicted score and evaluates evenly spaced ranks. The checks then cover small
and large scores, without an assumption that the error changes in only one direction
with the score. A score stratum is the range of ranks that one check represents.

Limits. The envelope is an empirical, finite-sample bound on the checked designs only. It
is not a calibrated probability, and it does not certify unchecked designs. No observed
misclassification does not mean that the predictions can be trusted: use physical
evaluation unless you choose an explicit trust band. A sampling box around the training
designs measures interpolation risk; a box beyond them probes extrapolation risk, where
the surrogate has no nearby observations.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core import (
    BottomUpMapping,
    DeficitConversionPolicy,
    DeficitScoringPolicy,
)
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box, bounding_boxes
from designoptpy.surrogate.active_learning import (
    uniform_design_box_sampler,
)
from designoptpy.surrogate.fitting import FitMetadataPolicy, observation_weights
from designoptpy.surrogate.learning_boundaries import (
    BoxSamplingFunction,
    _chosen_measure,
    _draw_box_sample,
    _evaluate_bottom_up,
    _model_training_data,
    _use_performance,
)
from designoptpy.surrogate.metrics import RegressionMetrics, regression_metrics
from designoptpy.surrogate.model_protocols import (
    PredictionModel,
    RetainedPredictionModel,
    TrainableModel,
    _mean_prediction,
    _real_numeric_array,
    validate_prediction_batch,
)

_LOGGER = logging.getLogger(__name__)

ModelFactory = Callable[[], TrainableModel]
FitAdapter = Callable[
    [TrainableModel, FloatArray, FloatArray, FloatArray | None, FitMetadataPolicy], TrainableModel
]

CROSS_VALIDATION_PARTITION_SEED = 0
"""Seed of the generator that shuffles the folds of :func:`cross_validate` without ``rng``.

Other functions of the library use an unseeded generator when ``rng`` is None. Cross-validation
uses this fixed seed instead, so its fold metrics are reproducible without a generator argument.
"""


@dataclass(frozen=True, slots=True, eq=False)
class CrossValidationFold(ImmutableArrayRecord):
    """Training rows, withheld rows, model, predictions, and metrics of one fold.

    Parameters
    ----------
    fold : int
        Zero-based fold index.
    design_training, measure_training : ndarray
        Rows used to fit the model of this fold.
    design_validation, measure_validation : ndarray
        Withheld rows of this fold.
    model : TrainableModel
        Model fitted without the withheld rows.
    predicted_measure_validation : ndarray of shape (n_validation, n_outputs)
        Predicted means of the withheld rows.
    metrics : RegressionMetrics
        Metrics of the withheld rows, weighted with the diagnostic weights when given.
    """

    fold: int
    design_training: FloatArray
    measure_training: FloatArray
    design_validation: FloatArray
    measure_validation: FloatArray
    model: TrainableModel
    predicted_measure_validation: FloatArray
    metrics: RegressionMetrics


@dataclass(frozen=True, slots=True, eq=False)
class CrossValidationResult(ImmutableArrayRecord):
    """Out-of-fold predictions, fold details, and the model fitted to all rows.

    Parameters
    ----------
    predictions : ndarray of shape (n_samples, n_outputs)
        Out-of-fold predicted means, in the original row order.
    true_measures : ndarray of shape (n_samples, n_outputs)
        The given measures.
    fold_index : ndarray of int64, shape (n_samples,)
        Zero-based fold of each row.
    metrics : RegressionMetrics
        Metrics of all out-of-fold predictions.
    model : TrainableModel or None
        Model fitted to all rows after the folds. None with ``refit_all_rows=False``.
    fold_metrics : tuple of RegressionMetrics, default=()
        Metrics of each fold, in fold order, in both record modes.
    folds : tuple of CrossValidationFold, default=()
        Fold records. Empty when ``save_only_performance_metrics`` is True.
    save_only_performance_metrics : bool, default=False
        The requested record mode.
    """

    predictions: FloatArray
    true_measures: FloatArray
    fold_index: NDArray[np.int64]
    metrics: RegressionMetrics
    model: TrainableModel | None
    fold_metrics: tuple[RegressionMetrics, ...] = ()
    folds: tuple[CrossValidationFold, ...] = ()
    save_only_performance_metrics: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class UncertaintyThresholdResult(ImmutableArrayRecord):
    """Observed misclassifications of a validation sample and their score envelope.

    The counts and the score range describe the checked sample only (see the module
    docstring for the limits).

    Parameters
    ----------
    threshold : float or None
        Largest absolute predicted score among misclassified rows. None when no row is
        misclassified; this does not mean that the predictions can be trusted.
    validation_designs : ndarray of shape (n_rows, n_dimensions)
        Checked designs.
    evaluated_measures, predicted_measures : ndarray of shape (n_rows, n_outputs)
        Observed measures and predicted means.
    evaluated_score, predicted_score : ndarray of shape (n_rows,)
        Scores of the observed and predicted deficits. An observed rejection (``+inf``
        measure) gives a score of ``+inf``.
    evaluated_label, predicted_label : ndarray of bool, shape (n_rows,)
        True when the row satisfies the requirements.
    is_misclassified : ndarray of bool, shape (n_rows,)
        True where the two labels differ.
    status : {"ObservedErrors", "NoErrorsObserved"}
        ``"ObservedErrors"`` when at least one row is misclassified; then ``threshold`` is
        a float. ``"NoErrorsObserved"`` otherwise; then ``threshold`` is None.
    tested_rows, error_count : int
        Numbers of checked rows and misclassified rows.
    tested_absolute_score_range : tuple of float
        Smallest and largest absolute predicted score of the checked rows.
    conversion_policy, scoring_policy : policy or None, default=None
        The policies used, with the fixed normalization.
    """

    threshold: float | None
    validation_designs: FloatArray
    evaluated_measures: FloatArray
    predicted_measures: FloatArray
    evaluated_score: FloatArray
    predicted_score: FloatArray
    evaluated_label: NDArray[np.bool_]
    predicted_label: NDArray[np.bool_]
    is_misclassified: NDArray[np.bool_]
    status: Literal["ObservedErrors", "NoErrorsObserved"]
    tested_rows: int
    error_count: int
    tested_absolute_score_range: tuple[float, float]
    conversion_policy: DeficitConversionPolicy | None = None
    scoring_policy: DeficitScoringPolicy | None = None


@dataclass(frozen=True, slots=True, eq=False)
class UncertaintyValidationIteration(ImmutableArrayRecord):
    """Bottom-up evaluations of one batch of a score-stratified search.

    Parameters
    ----------
    iteration : int
        One-based batch number.
    evaluated_samples : ndarray of shape (n_batch, n_dimensions)
        Candidates evaluated in this batch.
    performance, physical_feasibility : ndarray or None
        Performance and physical feasibility measures of the batch. None when the mapping
        did not return the group.
    response_metadata : object or None
        Response metadata of the batch.
    predicted_deficit : ndarray of shape (n_batch, n_outputs)
        Predicted deficits of the batch.
    predicted_score, evaluated_score : ndarray of shape (n_batch,)
        Predicted and observed scores.
    predicted_label, evaluated_label : ndarray of bool, shape (n_batch,)
        Predicted and observed labels.
    checked_indices : ndarray of int64, shape (n_batch,)
        Ranks of the batch in the sorted candidate pool.
    """

    iteration: int
    evaluated_samples: FloatArray
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    response_metadata: object | None
    predicted_deficit: FloatArray
    predicted_score: FloatArray
    predicted_label: NDArray[np.bool_]
    evaluated_score: FloatArray
    evaluated_label: NDArray[np.bool_]
    checked_indices: NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class UncertaintyScoreSearchResult(ImmutableArrayRecord):
    """Score-stratified evidence of a search, with the observed error envelope.

    The search checks at least one candidate. The checked designs are
    ``candidate_designs[checked_indices]``. The counts and score ranges describe the checked
    candidates only (see the module docstring for the limits).

    Parameters
    ----------
    threshold : float or None
        Largest absolute predicted score among observed misclassifications. None when none
        is observed; this does not mean that the predictions can be trusted.
    sampling_box : Box
        Box from which the candidates were drawn.
    candidate_designs : ndarray of shape (candidate_count, n_dimensions)
        Candidates sorted by absolute predicted score.
    predicted_deficit : ndarray of shape (candidate_count, n_outputs)
        Predicted deficits, in sorted order.
    predicted_score : ndarray of shape (candidate_count,)
        Predicted scores, in sorted order.
    predicted_label : ndarray of bool, shape (candidate_count,)
        Predicted labels, in sorted order.
    evaluated_score : ndarray of shape (candidate_count,)
        Observed scores. NaN marks an unchecked candidate.
    evaluated_label : ndarray of float, shape (candidate_count,)
        Observed labels as 1.0 (satisfied) or 0.0. NaN marks an unchecked candidate, so the
        array uses float storage.
    iterations : tuple of UncertaintyValidationIteration
        One record per evaluation batch.
    status : {"ObservedErrors", "NoErrorsObserved"}
        ``"ObservedErrors"`` when at least one checked candidate is misclassified; then
        ``threshold`` is a float. ``"NoErrorsObserved"`` otherwise; then ``threshold`` is
        None.
    tested_rows, error_count : int
        Numbers of checked and misclassified candidates.
    tested_absolute_score_range : tuple of float
        Smallest and largest absolute predicted score of the checked candidates.
    candidate_count, evaluation_batch_size : int
        The requested pool size and batch size.
    evaluation_budget : int or None
        The requested budget of evaluated rows. None means no budget, so the search checked
        every candidate.
    checked_indices : ndarray of int64, shape (tested_rows,)
        Ascending zero-based ranks of the checked candidates in the sorted pool.
    nearest_error_score : float or None
        Smallest absolute predicted score among observed misclassifications, so these lie
        in ``[nearest_error_score, threshold]``. None without a misclassification.
    score_strata : ndarray of shape (tested_rows, 2)
        Smallest and largest absolute predicted score of the stratum of each check, in the
        order of ``checked_indices`` (rule in :func:`find_uncertainty_score`). A stratum is
        not a certified region: its unchecked candidates stay unverified.
    initial_rng_state : mapping
        Deep copy of ``generator.bit_generator.state`` before the first candidate draw (see
        :func:`find_uncertainty_score` for replay).
    conversion_policy, scoring_policy : policy or None, default=None
        The policies used, with the fixed normalization.
    """

    threshold: float | None
    sampling_box: Box
    candidate_designs: FloatArray
    predicted_deficit: FloatArray
    predicted_score: FloatArray
    predicted_label: NDArray[np.bool_]
    evaluated_score: FloatArray
    evaluated_label: FloatArray
    iterations: tuple[UncertaintyValidationIteration, ...]
    status: Literal["ObservedErrors", "NoErrorsObserved"]
    tested_rows: int
    error_count: int
    tested_absolute_score_range: tuple[float, float]
    candidate_count: int
    evaluation_budget: int | None
    evaluation_batch_size: int
    checked_indices: NDArray[np.int64]
    nearest_error_score: float | None
    score_strata: FloatArray
    initial_rng_state: Mapping[str, Any]
    conversion_policy: DeficitConversionPolicy | None = None
    scoring_policy: DeficitScoringPolicy | None = None


def _fit_rows(
    model_factory: ModelFactory,
    designs: FloatArray,
    measures: FloatArray,
    weights: FloatArray | None,
    metadata: FitMetadataPolicy,
    fit_adapter: FitAdapter | None,
) -> TrainableModel:
    """Fit a new model from ``model_factory`` to the selected rows.

    Without ``fit_adapter``, the model ``fit`` gets ``sample_weight`` and ``fit_metadata``
    only when they exist. The function is at module level and depends only on its
    arguments, so a process pool can pickle it.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory of an unfitted model.
    designs, measures : ndarray
        Selected training rows.
    weights : ndarray or None
        Selected weights: a vector, or a covariance matrix selected on both row axes. None
        fits without weights.
    metadata : FitMetadataPolicy
        Fit metadata of the same rows.
    fit_adapter : callable or None
        Caller fit function. None calls the model ``fit``.

    Returns
    -------
    TrainableModel
        The fitted model.
    """
    model = model_factory()
    if fit_adapter is not None:
        return fit_adapter(model, designs, measures, weights, metadata)
    keywords: dict[str, object] = {}
    if weights is not None:
        keywords["sample_weight"] = weights
    if metadata.static_options or metadata.row_metadata:
        keywords["fit_metadata"] = metadata
    return model.fit(designs, measures, **keywords)


def cross_validate(
    model_factory: ModelFactory,
    design_samples: FloatArray,
    measures: FloatArray,
    *,
    data_validation_partition: int | Sequence[int] | NDArray[np.integer] = 5,
    save_only_performance_metrics: bool = False,
    shuffle: bool = True,
    rng: np.random.Generator | int | None = None,
    n_predictors: int | None = None,
    training_weights: FloatArray | None = None,
    diagnostic_weights: FloatArray | None = None,
    fit_metadata: FitMetadataPolicy | None = None,
    fit_adapter: FitAdapter | None = None,
    refit_all_rows: bool = True,
    executor: Executor | None = None,
) -> CrossValidationResult:
    """Estimate the out-of-fold prediction error of a model.

    The function fits one model per fold, then, by default, a final model on all rows. The
    out-of-fold predictions and all metrics come from the fold models; the final model is
    only returned. The fits are independent and the partition is fixed before the first
    fit, so the results do not depend on ``executor`` for a deterministic model.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory of a new unfitted model, called for each fit.
    design_samples : array_like of shape (n_samples, n_dimensions)
        Finite designs.
    measures : array_like of shape (n_samples, n_outputs) or (n_samples,)
        Finite measures. A vector becomes one output column.
    data_validation_partition : int or array_like of int, default=5
        An integer is the count of balanced folds, from 2 to ``n_samples``. A vector gives
        one positive integer fold label per sample, with at least two distinct labels; the
        labels are renumbered from 0 in order of first appearance.
    save_only_performance_metrics : bool, default=False
        True omits the :class:`CrossValidationFold` records but keeps all metrics. The
        records copy the data of each fold, about
        ``8 * n_folds * n_samples * (n_dimensions + n_outputs)`` bytes, and keep the fold
        models.
    shuffle : bool, default=True
        True shuffles the rows before it assigns balanced folds. A label vector is never
        shuffled.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the shuffle. An integer seeds a new generator. None uses a new
        generator seeded with :data:`CROSS_VALIDATION_PARTITION_SEED`, so the folds are the
        same on every call.
    n_predictors : int or None, default=None
        Predictor count without the intercept, for adjusted R-squared. None uses the
        ``n_predictors`` attribute of the final model, or, without the final fit, the count
        that all fold models report. Adjusted R-squared is unavailable when no count exists
        or the fold counts differ (a model that selects its terms from the data).
    training_weights : ndarray or None, default=None
        Weight vector of shape ``(n_samples,)`` or covariance matrix of shape
        ``(n_samples, n_samples)``, passed to each fit as ``sample_weight``. A matrix is
        selected on both row axes. The model ``fit`` must accept ``sample_weight``, as the
        built-in weighted models do; otherwise give ``fit_adapter``.
    diagnostic_weights : ndarray of shape (n_samples,) or None, default=None
        Nonnegative weights of the metrics only. Each fold must have a positive weight;
        this is checked before the first fit.
    fit_metadata : FitMetadataPolicy or None, default=None
        Fit metadata, selected with the rows of each fit.
    fit_adapter : callable or None, default=None
        ``fit_adapter(model, designs, measures, weights, fit_metadata)`` fits and returns
        the model. Use it when the model ``fit`` needs other arguments.
    refit_all_rows : bool, default=True
        True fits a final model to all rows and returns it as ``model``. False skips this
        fit, the largest of the ``n_folds + 1`` fits; ``model`` is then None.
    executor : concurrent.futures.Executor or None, default=None
        Executor that runs all fits concurrently. None fits them one after another on the
        calling thread. The caller creates and shuts down the executor. See Notes.

    Returns
    -------
    CrossValidationResult
        Out-of-fold predictions, fold indices, metrics, optional fold records, and the
        final model.

    Raises
    ------
    ValueError
        If the data are not finite paired matrices, the partition is invalid, the weights
        are misaligned or invalid, a fold has no positive diagnostic weight, or a fold
        prediction is malformed.
    TypeError
        If ``save_only_performance_metrics`` or ``refit_all_rows`` is not bool.

    Notes
    -----
    Concurrency. With ``executor``, the function submits every fit, then collects the
    models in fold order, so the order of the results does not change. A failed fit raises
    at collection, after the function cancels the fits that have not started. A model
    factory that draws from a shared random generator gives order-dependent models under
    concurrency. A process pool (``concurrent.futures.ProcessPoolExecutor``) runs
    Python-heavy fits in parallel; ``model_factory`` and ``fit_adapter`` must then be
    picklable (a class or a module-level function, not a lambda). A thread pool helps only
    when the fit releases the interpreter lock. In one measurement, five Gaussian-process
    fold fits (48 rows, 3 variables, 2 outputs) took 18 s with five processes, 66 s
    serially, and 83 s with five threads.

    Progress. The function writes INFO records to the logger
    ``designoptpy.surrogate.validation``: ``Training cross-validation fold K/F`` before each
    fold, and ``Training the final model on all N rows`` before the final fit. With an
    executor, a record marks the collection of a model, not the start of its fit. The library
    adds no log handler: ``logging.basicConfig(level=logging.INFO)`` shows the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides them.
    """
    x = _real_numeric_array(design_samples, "design_samples")
    y = _real_numeric_array(measures, "measures")
    if x.ndim != 2:
        raise ValueError("design_samples must be two-dimensional")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("measures must have one row for each design sample")
    if not isinstance(save_only_performance_metrics, (bool, np.bool_)):
        raise TypeError("save_only_performance_metrics must be boolean")
    if not isinstance(refit_all_rows, (bool, np.bool_)):
        raise TypeError("refit_all_rows must be boolean")
    partition = data_validation_partition
    if isinstance(partition, (int, np.integer)) and not isinstance(partition, (bool, np.bool_)):
        number_folds = int(partition)
        if not 2 <= number_folds <= x.shape[0]:
            raise ValueError("partition count must be between two and the sample count")
        generator = np.random.default_rng(CROSS_VALIDATION_PARTITION_SEED if rng is None else rng)
        order = generator.permutation(x.shape[0]) if shuffle else np.arange(x.shape[0])
        folds = np.empty(x.shape[0], dtype=np.int64)
        folds[order] = np.arange(x.shape[0]) % number_folds
    else:
        assignments = np.asarray(partition)
        if (
            np.iscomplexobj(assignments)
            or assignments.ndim != 1
            or assignments.shape[0] != x.shape[0]
            or not np.issubdtype(assignments.dtype, np.number)
            or np.any(~np.isfinite(assignments))
            or np.any(assignments < 1)
            or np.any(assignments != np.floor(assignments))
        ):
            raise ValueError(
                "partition assignments must be a positive integer vector with one entry per sample"
            )
        normalized: dict[int, int] = {}
        fold_values: list[int] = []
        for raw_value in assignments:
            value = int(raw_value)
            if value not in normalized:
                normalized[value] = len(normalized)
            fold_values.append(normalized[value])
        number_folds = len(normalized)
        if number_folds < 2:
            raise ValueError("partition assignments must identify at least two folds")
        folds = np.asarray(fold_values, dtype=np.int64)

    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("cross-validation data must be finite")
    training = (
        None
        if training_weights is None
        else _real_numeric_array(training_weights, "training_weights")
    )
    if training is not None and (
        training.shape not in {(x.shape[0],), (x.shape[0], x.shape[0])}
        or np.any(~np.isfinite(training))
    ):
        raise ValueError("training_weights must be aligned vector or covariance matrix")
    diagnostics = observation_weights(diagnostic_weights, x.shape[0])
    if diagnostics is not None:
        for fold in range(number_folds):
            if not np.any(diagnostics[folds == fold] > 0):
                raise ValueError(f"diagnostic_weights must have positive mass in fold {fold + 1}")
    metadata = (fit_metadata or FitMetadataPolicy()).subset(np.arange(x.shape[0]), x.shape[0])

    def fit_arguments(
        indices: np.ndarray,
    ) -> tuple[
        ModelFactory,
        FloatArray,
        FloatArray,
        FloatArray | None,
        FitMetadataPolicy,
        FitAdapter | None,
    ]:
        """Return the arguments of :func:`_fit_rows` for the training rows ``indices``."""
        weights = (
            None
            if training is None
            else (training[indices] if training.ndim == 1 else training[np.ix_(indices, indices)])
        )
        selected_metadata = metadata.subset(indices, x.shape[0])
        return model_factory, x[indices], y[indices], weights, selected_metadata, fit_adapter

    # With an executor, every fit is submitted before the first result is used, so the
    # fits run concurrently. The all-rows fit, when requested, is the last entry.
    submitted: list[Future[TrainableModel]] = []
    if executor is not None:
        training_rows = [np.flatnonzero(folds != fold) for fold in range(number_folds)]
        if refit_all_rows:
            training_rows.append(np.arange(x.shape[0]))
        submitted = [executor.submit(_fit_rows, *fit_arguments(rows)) for rows in training_rows]
    predictions = np.empty_like(y)
    fold_records: list[CrossValidationFold] = []
    fold_metrics: list[RegressionMetrics] = []
    fold_predictor_counts: set[int | None] = set()
    try:
        for fold in range(number_folds):
            held_out = folds == fold
            _LOGGER.info("Training cross-validation fold %d/%d", fold + 1, number_folds)
            model = (
                submitted[fold].result()
                if submitted
                else _fit_rows(*fit_arguments(np.flatnonzero(~held_out)))
            )
            fold_prediction = validate_prediction_batch(
                _mean_prediction(model, x[held_out]), int(np.count_nonzero(held_out)), y.shape[1]
            ).mean
            predictions[held_out] = fold_prediction
            predictors = (
                n_predictors if n_predictors is not None else getattr(model, "n_predictors", None)
            )
            fold_predictor_counts.add(predictors)
            metrics = regression_metrics(
                y[held_out],
                fold_prediction,
                sample_weight=None if diagnostics is None else diagnostics[held_out],
                n_predictors=predictors,
            )
            fold_metrics.append(metrics)
            if not save_only_performance_metrics:
                fold_records.append(
                    CrossValidationFold(
                        fold=fold,
                        design_training=x[~held_out],
                        measure_training=y[~held_out],
                        design_validation=x[held_out],
                        measure_validation=y[held_out],
                        model=model,
                        predicted_measure_validation=fold_prediction,
                        metrics=metrics,
                    )
                )
        fitted: TrainableModel | None = None
        if refit_all_rows:
            _LOGGER.info("Training the final model on all %d rows", x.shape[0])
            fitted = (
                submitted[-1].result()
                if submitted
                else _fit_rows(*fit_arguments(np.arange(x.shape[0])))
            )
    except BaseException:
        for future in submitted:
            future.cancel()
        raise
    aggregate_predictors: int | None
    if n_predictors is not None:
        aggregate_predictors = n_predictors
    elif fitted is not None:
        aggregate_predictors = getattr(fitted, "n_predictors", None)
    else:
        # The common fold count; differing or missing counts leave adjusted R-squared unavailable.
        aggregate_predictors = (
            next(iter(fold_predictor_counts)) if len(fold_predictor_counts) == 1 else None
        )
    return CrossValidationResult(
        predictions=predictions,
        true_measures=y,
        fold_index=folds,
        metrics=regression_metrics(
            y,
            predictions,
            sample_weight=diagnostics,
            n_predictors=aggregate_predictors,
        ),
        model=fitted,
        fold_metrics=tuple(fold_metrics),
        folds=tuple(fold_records),
        save_only_performance_metrics=bool(save_only_performance_metrics),
    )


def _frozen_conversion(
    policy: DeficitConversionPolicy | None,
    lower_limits: ArrayLike,
    upper_limits: ArrayLike,
    reference: FloatArray,
) -> DeficitConversionPolicy:
    """Return a conversion policy with a fixed normalization and ``+inf`` rejection.

    Parameters
    ----------
    policy : DeficitConversionPolicy or None
        Requested conversion. None builds one from the limits.
    lower_limits, upper_limits : array_like
        Limits used when ``policy`` is None.
    reference : ndarray of shape (n_reference, n_outputs)
        Responses that set a measure-dependent normalization.

    Returns
    -------
    DeficitConversionPolicy
        Policy with one fixed normalization factor per output and
        ``reject_positive_infinity=True``. A policy that has both is returned unchanged.

    Notes
    -----
    Separate divisors for the observations and the predictions would put their scores on
    different scales. Predictions and training measures are finite, so the ``+inf`` rule
    changes only evaluated deficits.
    """
    conversion = policy or DeficitConversionPolicy(
        lower_limit=lower_limits, upper_limit=upper_limits
    )
    if conversion.normalize_with_measure:
        _, factor = conversion.convert(_real_numeric_array(reference, "normalization_reference"))
        conversion = replace(conversion, normalization_factor=factor, normalize_with_measure=False)
    if not conversion.reject_positive_infinity:
        conversion = replace(conversion, reject_positive_infinity=True)
    return conversion


def validate_uncertainty_threshold(
    model: PredictionModel,
    validation_designs: FloatArray,
    evaluated_measures: FloatArray,
    *,
    lower_limits: ArrayLike = -np.inf,
    upper_limits: ArrayLike = np.inf,
    conversion_policy: DeficitConversionPolicy | None = None,
    scoring_policy: DeficitScoringPolicy | None = None,
    normalization_reference: FloatArray | None = None,
) -> UncertaintyThresholdResult:
    """Return the largest absolute predicted score among observed misclassifications.

    The module docstring explains the envelope and its limits.

    Parameters
    ----------
    model : PredictionModel
        Fitted model that predicts the validation designs.
    validation_designs : array_like of shape (n_rows, n_dimensions)
        Nonempty finite designs.
    evaluated_measures : array_like of shape (n_rows, n_outputs) or (n_rows,)
        Evaluated measures without NaN, with the prediction shape. ``-inf`` satisfies an
        upper limit. ``+inf`` rejects the design, also when its limits are disabled.
    lower_limits, upper_limits : array_like, default=-inf, inf
        Inclusive limits accepted by :func:`measure_to_deficit`; NaN marks an unavailable
        limit.
    conversion_policy : DeficitConversionPolicy or None, default=None
        Normalization and limit weights. A policy overrides the limit arguments. The
        function fixes its normalization from the reference and sets
        ``reject_positive_infinity=True``.
    scoring_policy : DeficitScoringPolicy or None, default=None
        Requirement weights and aggregation. None uses ``DeficitScoringPolicy()``.
    normalization_reference : ndarray or None, default=None
        Measures that set the normalization once. None uses ``evaluated_measures``.

    Returns
    -------
    UncertaintyThresholdResult
        Copied data, predictions, scores, labels, misclassification mask, and threshold.

    Raises
    ------
    ValueError
        If the designs are not finite, the measures contain NaN or are misaligned, the
        prediction is malformed or has another shape, or a policy rejects the data.
    """

    designs = _real_numeric_array(validation_designs, "validation_designs")
    evaluated = _real_numeric_array(evaluated_measures, "evaluated_measures")
    if evaluated.ndim == 1:
        evaluated = evaluated[:, None]
    if (
        designs.ndim != 2
        or evaluated.ndim != 2
        or designs.shape[0] != evaluated.shape[0]
        or designs.shape[0] == 0
        or np.any(~np.isfinite(designs))
        or np.any(np.isnan(evaluated))
    ):
        raise ValueError(
            "validation_designs must be finite and evaluated_measures must be aligned without NaN"
        )
    prediction = validate_prediction_batch(
        _mean_prediction(model, designs), designs.shape[0], evaluated.shape[1]
    ).mean
    if prediction.shape != evaluated.shape:
        raise ValueError("model predictions and evaluated measures must have equal shapes")
    conversion = _frozen_conversion(
        conversion_policy,
        lower_limits,
        upper_limits,
        evaluated if normalization_reference is None else normalization_reference,
    )
    scoring = scoring_policy or DeficitScoringPolicy()
    predicted_deficit, _ = conversion.convert(prediction)
    evaluated_deficit, _ = conversion.convert(evaluated)
    predicted_label, predicted_score = scoring.score(predicted_deficit)
    evaluated_label, evaluated_score = scoring.score(evaluated_deficit)
    misclassified = predicted_label != evaluated_label
    error_count = int(np.count_nonzero(misclassified))
    threshold = float(np.max(np.abs(predicted_score[misclassified]))) if error_count else None
    absolute_score = np.abs(predicted_score)
    return UncertaintyThresholdResult(
        threshold=threshold,
        validation_designs=designs,
        evaluated_measures=evaluated,
        predicted_measures=prediction,
        evaluated_score=evaluated_score,
        predicted_score=predicted_score,
        evaluated_label=evaluated_label,
        predicted_label=predicted_label,
        is_misclassified=misclassified,
        status="ObservedErrors" if error_count else "NoErrorsObserved",
        tested_rows=designs.shape[0],
        error_count=error_count,
        tested_absolute_score_range=(float(np.min(absolute_score)), float(np.max(absolute_score))),
        conversion_policy=conversion,
        scoring_policy=scoring,
    )


def find_uncertainty_score(
    bottom_up_mapping: BottomUpMapping | Callable[[FloatArray], object],
    model: RetainedPredictionModel,
    lower_limits: ArrayLike,
    upper_limits: ArrayLike,
    *,
    measure_choice: str | int = "solution",
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    number_candidate_samples: int = 100_000,
    evaluation_batch_size: int = 64,
    rng: np.random.Generator | int | None = None,
    maximum_evaluations: int | None = 500,
    conversion_policy: DeficitConversionPolicy | None = None,
    scoring_policy: DeficitScoringPolicy | None = None,
    normalization_reference: FloatArray | None = None,
    validation_region: Box | None = None,
) -> UncertaintyScoreSearchResult:
    """Find the observed error envelope over score-stratified candidates.

    The function draws a candidate pool, sorts it by absolute predicted score, and evaluates
    the bottom-up mapping at evenly spaced ranks. The module docstring explains the method
    and its limits.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Expensive evaluator of the checked candidates. Its returned measures are real
        without NaN; signed infinities keep their physical meaning.
    model : RetainedPredictionModel
        Fitted model that keeps its training designs and measures.
    lower_limits, upper_limits : array_like
        Inclusive limits of the training, predicted, and evaluated deficits.
    measure_choice : str or int, default="solution"
        Measure selector (see :mod:`designoptpy.surrogate.learning_boundaries`): ``"solution"``,
        ``"performance"``, or ``1`` selects the performance measures;
        ``"physical-feasibility"`` or ``2`` selects the physical feasibility measures.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Candidate generator. It receives the sampling box, the count, the generator, and
        ``sampling_options``.
    sampling_options : mapping or None, default=None
        Keyword arguments of ``sampling_function``.
    number_candidate_samples : int, default=100000
        Positive pool size. The result keeps the sorted pool and five score arrays, about
        ``8 * number_candidate_samples * (n_dimensions + n_outputs + 5)`` bytes.
    evaluation_batch_size : int, default=64
        Positive maximum of rows per mapping call.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the candidates. An integer seeds a new generator; None uses a new
        unseeded generator.
    maximum_evaluations : int or None, default=500
        Positive budget of evaluated rows. None sets no budget, so every candidate is
        checked. The default limits cost; it is not a statistical guarantee.
    conversion_policy : DeficitConversionPolicy or None, default=None
        As in :func:`validate_uncertainty_threshold`.
    scoring_policy : DeficitScoringPolicy or None, default=None
        As in :func:`validate_uncertainty_threshold`.
    normalization_reference : ndarray or None, default=None
        Measures that set the normalization once. None uses the training measures of
        ``model``.
    validation_region : Box or None, default=None
        Sampling box with the training-design dimension. None uses the relaxed bounding box
        (:func:`designoptpy.core.geometry.bounding_boxes`) of the training designs that
        satisfy the limits, or of all training designs when none does.

    Returns
    -------
    UncertaintyScoreSearchResult
        Sorted pool, predictions, sparse evaluated results, batch trace, and envelope.

    Raises
    ------
    ValueError
        If a count is not a positive integer, or ``maximum_evaluations`` is neither a
        positive integer nor None. If ``measure_choice`` names no response group. If the
        model data, sampler output, predictions, or mapping outputs are invalid. If the
        evaluated and predicted widths differ. If ``validation_region`` has another
        dimension than the training designs.
    TypeError
        If the mapping result has an unsupported form.

    Notes
    -----
    Checked ranks. For ``n`` candidates and ``m = min(maximum_evaluations, n)`` checks (``m =
    n`` without a budget), the checked one-based ranks are ``round(linspace(1, n, m))``,
    rounded half away from zero. Rounding takes the rank nearest each evenly spaced
    position, so the checks cover small and large scores symmetrically; truncation would
    shift every check toward smaller scores. Equal rounded ranks are checked once.

    Score strata. Let ``c_0 < ... < c_(m-1)`` be the checked zero-based ranks. The
    boundaries are ``b_0 = 0``, ``b_k = floor((c_(k-1) + c_k) / 2) + 1`` for ``k = 1 ..
    m-1``, and ``b_m = n``. Stratum ``k`` holds the ranks ``b_k .. b_(k+1) - 1``: the ranks
    nearer to ``c_k`` than to its neighbors, with a tie assigned to the lower check. Its row
    of ``score_strata`` is ``[a[b_k], a[b_(k+1) - 1]]`` of the sorted absolute predicted
    scores ``a``. The strata partition the pool, and each holds one check.

    Replay. Create a bit generator of the same type, assign
    ``dict(result.initial_rng_state)`` to its ``state``, and pass
    ``numpy.random.Generator(bit_generator)`` as ``rng`` with the same inputs. A sampler
    that draws only from the generator then returns the same candidates.
    """

    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, bool)
        or not isinstance(maximum_evaluations, int)
        or maximum_evaluations < 1
    ):
        raise ValueError("maximum_evaluations must be a positive integer or None")
    for name, value in (
        ("number_candidate_samples", number_candidate_samples),
        ("evaluation_batch_size", evaluation_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    use_performance = _use_performance(measure_choice)
    training_designs, training_measures = _model_training_data(model, "model")
    if validation_region is not None and validation_region.dimension != training_designs.shape[1]:
        raise ValueError("validation_region dimension must match the training designs")
    conversion = _frozen_conversion(
        conversion_policy,
        lower_limits,
        upper_limits,
        training_measures if normalization_reference is None else normalization_reference,
    )
    scoring = scoring_policy or DeficitScoringPolicy()
    train_deficit, _ = conversion.convert(training_measures)
    train_label, _ = scoring.score(train_deficit)
    if validation_region is None:
        _, sampling_box = bounding_boxes(
            training_designs,
            train_label if np.any(train_label) else None,
        )
    else:
        sampling_box = validation_region
    generator = np.random.default_rng(rng)
    # Record the state before the first draw, so a caller can replay the candidate pool.
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    candidates = _draw_box_sample(
        sampling_function, sampling_box, number_candidate_samples, generator, sampling_options
    )
    predicted_measures = validate_prediction_batch(
        _mean_prediction(model, candidates), candidates.shape[0], training_measures.shape[1]
    ).mean
    predicted_deficit, _ = conversion.convert(predicted_measures)
    predicted_label, predicted_score = scoring.score(predicted_deficit)
    order = np.argsort(np.abs(predicted_score), kind="stable")
    candidates = candidates[order]
    predicted_deficit = predicted_deficit[order]
    predicted_label = predicted_label[order]
    predicted_score = predicted_score[order]

    evaluated_score = np.full(number_candidate_samples, np.nan, dtype=float)
    evaluated_label = np.full(number_candidate_samples, np.nan, dtype=float)
    records: list[UncertaintyValidationIteration] = []
    # Evenly spaced one-based ranks, rounded half away from zero, then converted to
    # zero-based indices. NumPy rint rounds half to even instead. Without a budget, every
    # candidate is checked.
    check_count = (
        number_candidate_samples
        if maximum_evaluations is None
        else min(maximum_evaluations, number_candidate_samples)
    )
    coverage = np.unique(
        np.floor(np.linspace(1, number_candidate_samples, check_count) + 0.5).astype(np.int64) - 1
    )
    for iteration, start in enumerate(range(0, coverage.size, evaluation_batch_size), 1):
        check = coverage[start : start + evaluation_batch_size]
        evaluation = _evaluate_bottom_up(bottom_up_mapping, candidates[check], allow_infinite=True)
        measures = _chosen_measure(evaluation, use_performance)
        if measures.shape[1] != predicted_measures.shape[1]:
            raise ValueError("evaluated and predicted measure widths must match")
        deficit, _ = conversion.convert(measures)
        label_batch, score_batch = scoring.score(deficit)
        evaluated_label[check] = label_batch
        evaluated_score[check] = score_batch
        records.append(
            UncertaintyValidationIteration(
                iteration,
                candidates[check],
                evaluation.performance,
                evaluation.physical_feasibility,
                evaluation.metadata,
                predicted_deficit[check],
                predicted_score[check],
                predicted_label[check],
                evaluated_score[check],
                np.asarray(evaluated_label[check], dtype=bool),
                check,
            )
        )
    observed = np.isfinite(evaluated_label)
    errors = observed & (predicted_label != evaluated_label)
    tested_rows = int(np.count_nonzero(observed))
    error_count = int(np.count_nonzero(errors))
    threshold = float(np.max(np.abs(predicted_score[errors]))) if error_count else None
    nearest_error_score = float(np.min(np.abs(predicted_score[errors]))) if error_count else None
    status: Literal["ObservedErrors", "NoErrorsObserved"] = (
        "ObservedErrors" if error_count else "NoErrorsObserved"
    )
    absolute_score = np.abs(predicted_score[observed])
    tested_absolute_score_range = (float(np.min(absolute_score)), float(np.max(absolute_score)))
    # Stratum k holds the ranks nearer to check k than to its neighbors: it starts one
    # rank after the midpoint to the previous check and ends at the midpoint to the next.
    sorted_absolute_score = np.abs(predicted_score)
    boundaries = np.concatenate(
        ([0], (coverage[:-1] + coverage[1:]) // 2 + 1, [number_candidate_samples])
    )
    score_strata = np.column_stack(
        (sorted_absolute_score[boundaries[:-1]], sorted_absolute_score[boundaries[1:] - 1])
    )
    return UncertaintyScoreSearchResult(
        threshold=threshold,
        sampling_box=sampling_box,
        candidate_designs=candidates,
        predicted_deficit=predicted_deficit,
        predicted_score=predicted_score,
        predicted_label=predicted_label,
        evaluated_score=evaluated_score,
        evaluated_label=evaluated_label,
        iterations=tuple(records),
        status=status,
        tested_rows=tested_rows,
        error_count=error_count,
        tested_absolute_score_range=tested_absolute_score_range,
        candidate_count=number_candidate_samples,
        evaluation_budget=maximum_evaluations,
        evaluation_batch_size=evaluation_batch_size,
        checked_indices=coverage,
        nearest_error_score=nearest_error_score,
        score_strata=score_strata,
        initial_rng_state=initial_rng_state,
        conversion_policy=conversion,
        scoring_policy=scoring,
    )
