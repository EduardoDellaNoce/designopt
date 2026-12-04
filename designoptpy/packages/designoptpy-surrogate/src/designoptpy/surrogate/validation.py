# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate surrogate predictions with held-out folds or evaluated classification errors.

Cross-validation predicts each observation from a model fitted without its validation fold.
Uncertainty checks retain the largest absolute predicted score among observed classification errors.
This observed error envelope does not establish reliability for unsampled designs.

A fold is a validation group withheld from the corresponding fit. Out-of-fold
predictions therefore exclude their own group.
An error envelope bounds the absolute predicted scores of observed classification
errors.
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
"""Seed of the fallback generator that shuffles balanced cross-validation folds.

:func:`cross_validate` is the one documented exception to the library's
unseeded-fallback convention: omitting ``rng`` produces the same partition on
every call so reported fold metrics are reproducible without threading a
generator through calling code.
"""


@dataclass(frozen=True, slots=True, eq=False)
class CrossValidationFold(ImmutableArrayRecord):
    """Training, validation, model, prediction, and metrics for one fold.

    Parameters
    ----------
    fold : int
        Zero-based fold index.
    design_training, measure_training : ndarray
        Rows used to fit this fold's model.
    design_validation, measure_validation : ndarray
        Withheld rows of this fold.
    model : TrainableModel
        Model fitted without the withheld rows.
    predicted_measure_validation : ndarray of shape (n_validation, n_outputs)
        Predicted means of the withheld rows.
    metrics : RegressionMetrics
        Metrics of the withheld rows, with the diagnostic weights when supplied.

    Notes
    -----
    A fold is a group withheld from this training fit and then used to assess its
    predictions.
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
    """Out-of-fold predictions, fold details, and the fitted all-data model.

    Parameters
    ----------
    predictions : ndarray of shape (n_samples, n_outputs)
        Out-of-fold predicted means in the original row order.
    true_measures : ndarray of shape (n_samples, n_outputs)
        Supplied measures.
    fold_index : ndarray of int64, shape (n_samples,)
        Zero-based fold of each row.
    metrics : RegressionMetrics
        Metrics of all out-of-fold predictions.
    model : TrainableModel or None
        Model refitted to all rows after validation. None when the call skipped this
        fit (``refit_all_rows=False``).
    fold_metrics : tuple of RegressionMetrics
        Metrics of each fold, in fold order.
    folds : tuple of CrossValidationFold
        Fold records. Empty when ``save_only_performance_metrics`` is true.
    save_only_performance_metrics : bool
        The requested record mode.

    Notes
    -----
    Fold metrics remain available through ``fold_metrics`` in either mode, so the result
    type does not change.

    An out-of-fold prediction comes from a model trained without that observation's
    validation group.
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
    """Observed classification errors and their finite-sample score envelope.

    ``threshold`` is the largest absolute predicted score among observed errors.
    It remains None with ``status='NoErrorsObserved'`` when all checked labels agree.
    ``tested_rows``, ``error_count``, and ``tested_absolute_score_range`` describe
    the checked sample. This evidence does not certify unchecked designs.
    A None threshold therefore does not mean that the predicted labels can be trusted.
    Evaluate designs physically unless you choose an explicit trust band.

    Parameters
    ----------
    threshold : float or None
        Largest absolute predicted score among misclassified rows, or None.
    validation_designs : ndarray of shape (n_rows, n_dimensions)
        Checked designs.
    evaluated_measures, predicted_measures : ndarray of shape (n_rows, n_outputs)
        Observed measures and predicted means.
    evaluated_score, predicted_score : ndarray of shape (n_rows,)
        Ranking scores from the observed and predicted deficits. An observed rejection
        (``+inf`` measure) gives a positive-infinity score.
    evaluated_label, predicted_label : ndarray of bool, shape (n_rows,)
        True when the row satisfies the requirements.
    is_misclassified : ndarray of bool, shape (n_rows,)
        True where the two labels differ.
    status : {"ObservedErrors", "NoErrorsObserved"}
        Whether any row was misclassified.
    tested_rows, error_count : int
        Checked rows and misclassified rows.
    tested_absolute_score_range : tuple of float
        Smallest and largest absolute predicted score among checked rows.
    conversion_policy, scoring_policy : policy or None
        The policies used, with the frozen normalization.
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
    """New bottom-up evaluations made during one score-stratified batch.

    Parameters
    ----------
    iteration : int
        One-based batch number.
    evaluated_samples : ndarray of shape (n_batch, n_dimensions)
        Candidates evaluated in this batch.
    performance, physical_feasibility : ndarray or None
        Bottom-up performance and physical feasibility measures of the batch. None when
        the mapping did not return the group.
    response_metadata : object or None
        Response metadata of the batch.
    predicted_deficit : ndarray of shape (n_batch, n_outputs)
        Predicted deficits of the batch.
    predicted_score, evaluated_score : ndarray of shape (n_batch,)
        Predicted and observed ranking scores.
    predicted_label, evaluated_label : ndarray of bool, shape (n_batch,)
        Predicted and observed satisfaction labels.
    checked_indices : ndarray of int64, shape (n_batch,)
        Positions of the batch in the score-sorted candidate pool.

    Notes
    -----
    Score stratification selects candidates across ordered score ranks rather than
    assuming error changes monotonically.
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
    """Bounded score-stratified evidence with an optional observed-error threshold.

    ``threshold`` remains None with ``status='NoErrorsObserved'`` when no error was
    observed. The search checks at least one row, because the evaluation budget and the
    candidate count are positive.
    ``tested_rows`` and ``error_count`` count completed observations. The absolute
    predicted-score range describes checked rows, not a certified interval.

    ``evaluation_budget`` records the caller's physical-row budget; None means that the
    caller set no budget, so the search checked every candidate.
    ``evaluation_batch_size`` bounds physical rows per mapping call. Candidate
    prediction remains separate from expensive physical evaluation.

    The checked designs are ``candidate_designs[checked_indices]``. ``score_strata``
    divides the sorted pool into one rank range per checked candidate. Each range holds
    the candidates whose rank is nearer to its checked rank than to a neighboring checked
    rank. The strata show which band of absolute predicted scores each check represents.
    They are not certified regions.

    Parameters
    ----------
    threshold : float or None
        Largest absolute predicted score among observed errors, or None.
    sampling_box : Box
        Box from which the candidates were drawn.
    candidate_designs : ndarray of shape (candidate_count, n_dimensions)
        Candidates sorted by absolute predicted score.
    predicted_deficit : ndarray of shape (candidate_count, n_outputs)
        Predicted deficits, in sorted order.
    predicted_score : ndarray of shape (candidate_count,)
        Predicted ranking scores, in sorted order.
    predicted_label : ndarray of bool, shape (candidate_count,)
        Predicted satisfaction labels, in sorted order.
    evaluated_score : ndarray of shape (candidate_count,)
        Observed scores of checked candidates. NaN marks an unchecked candidate.
    evaluated_label : ndarray of float, shape (candidate_count,)
        Observed labels of checked candidates as 1.0 (satisfied) or 0.0. NaN marks an
        unchecked candidate, so the array uses float storage.
    iterations : tuple of UncertaintyValidationIteration
        One record per evaluation batch.
    status : {"ObservedErrors", "NoErrorsObserved"}
        Whether any checked candidate was misclassified.
    tested_rows, error_count : int
        Checked candidates and misclassified candidates.
    tested_absolute_score_range : tuple of float
        Smallest and largest absolute predicted score among checked candidates.
    candidate_count, evaluation_batch_size : int
        The requested pool size and batch size.
    evaluation_budget : int or None
        The requested physical-row budget. None when the caller set no budget.
    checked_indices : ndarray of int64, shape (tested_rows,)
        Ascending zero-based ranks of the checked candidates in the sorted pool.
    nearest_error_score : float or None
        Smallest absolute predicted score among observed errors, so the observed errors
        lie in ``[nearest_error_score, threshold]``. None without an observed error.
    score_strata : ndarray of shape (tested_rows, 2)
        Smallest and largest absolute predicted score of the rank range that each checked
        candidate represents, in the order of ``checked_indices``. See
        :func:`find_uncertainty_score`, Notes.
    initial_rng_state : mapping
        State of the bit generator of the run before the first candidate draw, a deep
        copy of ``generator.bit_generator.state``. Assign ``dict(initial_rng_state)`` to
        the ``state`` of a new bit generator of the same type to replay the draws.
    conversion_policy, scoring_policy : policy or None
        The policies used, with the frozen normalization.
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
    """Fit a fresh model to selected training rows.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory of a fresh unfitted model.
    designs, measures : ndarray
        Selected sample-major (one row per sample) training designs and measures.
    weights : ndarray or None
        Selected training weights: a vector, or a covariance matrix subset on both row
        axes. None fits without weights.
    metadata : FitMetadataPolicy
        Fit metadata selected for the same rows.
    fit_adapter : callable or None
        Caller fit function. None calls the model's ``fit``.

    Returns
    -------
    TrainableModel
        A new model from ``model_factory``, fitted to the rows.

    Notes
    -----
    An adapter is a function supplied by the caller to fit the model with its selected
    data. Without one, the model's ``fit`` receives the weights as ``sample_weight`` and
    the metadata as ``fit_metadata``, and only when they exist.

    The function is defined at module level and depends only on its arguments. A process
    pool can therefore send it with its arguments to a worker process by pickling
    (serializing) them; a local function cannot be pickled.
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
    """Estimate out-of-fold prediction error with reproducible folds.

    Without ``rng``, the folds are deterministic (reproducible for the same inputs). An
    integer ``rng`` seed is also reproducible. The function does not depend on
    scikit-learn.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory creating a fresh unfitted surrogate for each fold
        and for the final all-data fit.
    design_samples : array_like
        Sample-major (one row per sample) design matrix.
    measures : array_like
        Measure matrix with one row per design. A vector is promoted to one
        output column.
    data_validation_partition : int or array_like of int, default=5
        Balanced fold count or one positive fold label per sample. Arbitrary
        labels are normalized in first-appearance order.
    save_only_performance_metrics : bool, default=False
        True omits the data-heavy :class:`CrossValidationFold` records; aggregate and
        per-fold metrics are still retained. Each fold record copies the training and
        validation data and keeps its fitted model. The records therefore store about
        ``8 * number_of_folds * n_samples * (n_dimensions + n_outputs)`` bytes of arrays
        plus the fold models.
    shuffle : bool, default=True
        Randomize sample order before assigning balanced scalar-count folds.
        Explicit assignment vectors are never shuffled.
    rng : numpy.random.Generator | int | None
        Generator used only for shuffled scalar-count folds. Omission uses a new
        generator seeded with :data:`CROSS_VALIDATION_PARTITION_SEED`, so the
        partition is reproducible across calls. An integer seed creates a new
        generator through ``numpy.random.default_rng``.
    training_weights : ndarray, optional
        Observation vector or covariance matrix passed to each fit as the keyword
        ``sample_weight``. Covariance matrices are subset on both training-row axes;
        final fitting uses all rows. The model's ``fit`` must accept ``sample_weight``,
        as every built-in weighted model does; otherwise supply ``fit_adapter``.
    diagnostic_weights : ndarray of shape (n_samples,), optional
        Independent nonnegative reporting weights, subset for fold metrics.
        Every held-out fold must contain positive diagnostic weight mass.
        This requirement is checked before creating or fitting any fold model.
    fit_metadata : FitMetadataPolicy, optional
        Row-associated fitting data selected with each training fold.
    fit_adapter : callable, optional
        Receives (model, designs, measures, training_weights, fit_metadata) and
        returns the fitted model. Use it for metadata beyond built-in adapters.
    n_predictors : int, optional
        Predictor count excluding the intercept. Omission uses the fitted
        model's ``n_predictors`` when available; otherwise adjusted R-squared
        remains unavailable while ordinary R-squared is still reported. Without the
        all-rows fit, the aggregate metrics use the count that every fold model
        reports; adjusted R-squared is unavailable when the fold counts differ or one
        is missing.
    refit_all_rows : bool, default=True
        True fits a final model to all rows after the folds and returns it as
        ``model``. False skips this fit, the largest of the ``number_folds + 1`` fits,
        for a caller that needs only the metrics; ``model`` is then None.
    executor : concurrent.futures.Executor, optional
        Executor that runs the fold fits and the all-rows fit concurrently. None (the
        default) fits them one after another on the calling thread. The caller creates
        and shuts down the executor. For a process pool, ``model_factory`` and
        ``fit_adapter`` must be picklable, for example a model class or a module-level
        function, not a lambda. See Notes.

    Returns
    -------
    CrossValidationResult
        Out-of-fold predictions in original sample order, normalized zero-based
        (first index is 0) fold indices, aggregate and fold metrics, optional fold
        records, and a model refitted to all supplied data (None without the refit).

    Raises
    ------
    ValueError
        If the data are not finite paired matrices. If the partition is invalid. If the
        weights are misaligned or invalid. If a fold has no positive diagnostic weight.
        If a fold prediction is malformed.
    TypeError
        If ``save_only_performance_metrics`` or ``refit_all_rows`` is not Boolean.

    Notes
    -----
    The function assigns or validates folds, fits each training subset, and writes
    held-out predictions back to their original rows. It subsets training weights and
    diagnostic weights independently. After validation, it fits a final model to all
    observations, unless ``refit_all_rows`` is False.

    The out-of-fold predictions and all metrics come from the fold models. The final
    model serves only as the returned model, and its predictor count sets the adjusted
    R-squared of the aggregate metrics when ``n_predictors`` is omitted. Without the
    final fit, the fold models give that count instead. They agree for a model whose
    predictor count does not depend on the training rows, such as a fixed polynomial
    basis. A model that selects its terms from the data can report different counts;
    then no single count describes the aggregate, so adjusted R-squared is unavailable.

    The fits are independent: each one uses a fresh model and its own rows, and the
    partition is fixed before the first fit. With ``executor``, the function submits
    every fit first and then collects the models in fold order. The predictions,
    metrics, and records therefore keep their order and their values for a
    deterministic model. A model factory that draws from a shared random generator
    gives order-dependent models under concurrency. A progress record then marks the
    collection of its model, not the start of its fit. A failed fit raises its error at
    collection, and the function first cancels the fits that have not started.
    A process pool (``concurrent.futures.ProcessPoolExecutor``) runs Python-heavy fits
    in parallel. A thread pool helps only when the fit releases the interpreter lock for
    most of its work. In a measurement with five Gaussian-process fold fits (48 rows,
    3 design variables, 2 outputs), five processes took 18 s instead of 66 s, while five
    threads took 83 s.

    Progress records. The function writes INFO records to the logger
    ``designoptpy.surrogate.validation`` on every call: ``Training cross-validation fold
    K/F`` before fold ``K`` of ``F`` (one-based), and ``Training the final model on all N
    rows`` before the all-rows fit, only when ``refit_all_rows`` is True. The library adds
    no log handler. ``logging.basicConfig(level=logging.INFO)`` displays the records, and
    ``logging.getLogger("designoptpy.surrogate").setLevel(logging.WARNING)`` hides them.
    The records change no result.

    A scalar partition specification creates that many balanced folds. A
    one-dimensional integer specification assigns each sample to a fold;
    arbitrary positive labels are normalized in first-appearance order.

    A fold is a group withheld from fitting and then used to assess predictions.
    Repeating the fit across withheld folds is cross-validation. Predictions for a fold
    come from its other training folds; these are out-of-fold predictions.
    A model factory creates a fresh unfitted model. A fit adapter is a caller-supplied
    function that forwards fitting data and controls.
    Metadata is additional fitting data or controls. Zero-based fold indices start at
    zero.
    The intercept is the constant response term; adjusted R-squared also accounts for
    the number of remaining predictors.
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
        """Select the arguments of ``_fit_rows`` for one set of training rows.

        Parameters
        ----------
        indices : ndarray of int
            Rows of the training data to fit.

        Returns
        -------
        tuple
            The factory, the selected designs, measures, weights, and metadata, and the
            fit adapter. Matrix weights are selected on both row axes to preserve the
            observation pairing.
        """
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
    """Infer a common normalization once from the declared observed reference.

    Parameters
    ----------
    policy : DeficitConversionPolicy or None
        Requested conversion, or ``None`` to construct one from the supplied limits.
    lower_limits, upper_limits : array_like
        Limits used when no conversion policy is supplied.
    reference : ndarray of shape (n_reference, n_outputs)
        Observed responses used when normalization depends on measured values.

    Returns
    -------
    DeficitConversionPolicy
        Policy with one fixed normalization factor per output and
        ``reject_positive_infinity=True``. A policy that already has both settings is
        returned unchanged.

    Notes
    -----
    A deficit measures response violation relative to its requirement limits.
    Inferring separate divisors for observations and predictions would change their scale.
    The function resolves the divisor from the observed reference once, then reuses it
    for both scores. This keeps classification comparisons and error thresholds in
    common normalized units.
    An evaluated measure of ``+inf`` is the bottom-up model's rejection signal, so the policy
    rejects it in every column, whatever the limits. Predictions and retained training
    measures are finite, so this rule changes only evaluated deficits. The returned policy
    therefore reproduces every deficit that the caller computes with it.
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
    """Find the maximum absolute predicted score with observed misclassification.

    Parameters
    ----------
    model : PredictionModel
        Fitted model used to predict the validation designs.
    validation_designs : array_like
        Nonempty finite sample-major (one row per sample) design matrix.
    evaluated_measures : array_like
        Real bottom-up measures without NaN, aligned with the validation rows.
        Negative infinity satisfies upper-only requirements. Positive infinity
        rejects the design even when its limits are disabled. A vector becomes
        one output column and must match prediction shape. Predictions stay finite.
    lower_limits, upper_limits : array_like, optional
        Inclusive measure limits accepted by :func:`measure_to_deficit`; NaN
        retains its unavailable-limit marker semantics.
    conversion_policy : DeficitConversionPolicy, optional
        Normalization and directional limit weights. If supplied, it overrides the limit
        arguments. The function freezes normalization to the observed reference. The
        policy used and returned sets ``reject_positive_infinity=True``.
    scoring_policy : DeficitScoringPolicy, optional
        Requirement weights and aggregation applied to every data source.
    normalization_reference : ndarray, optional
        Reference measures used once to infer normalization. Defaults to evaluated
        validation measures here and retained training measures in score search.

    Returns
    -------
    UncertaintyThresholdResult
        Copied validation data, predictions, evaluated/predicted labels and
        scores, the misclassification mask, and the maximum absolute predicted
        score among errors. ``threshold`` is None with ``status='NoErrorsObserved'``
        when no error is observed. Counts and the checked absolute-score range
        describe the supplied validation sample.

    Raises
    ------
    ValueError
        If the designs are not finite. If the measures contain NaN or are misaligned. If
        the prediction is malformed or has another shape. If a policy rejects the data.

    Notes
    -----
    The function converts observed and predicted measures using one fixed normalization
    reference, then compares inclusive classifications. It takes the largest absolute
    predicted score among errors. No observed error leaves the threshold unavailable.

    A missing threshold means no error boundary was observed. It does not imply
    that unchecked predictions are reliable. Use physical evaluation by default
    when a caller requires a fidelity decision. For an observed threshold, treat
    abs(score) <= threshold as uncertain. This envelope does not certify
    unsampled designs.

    Misclassification means observed and predicted responses produce different
    inside-or-outside labels.
    A fixed normalization reference supplies one common divisor for both sources. The
    error envelope bounds observed error scores only.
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
    """Estimate the maximum observed error score over score-stratified candidates.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator used for a bounded score-stratified candidate subset. Available
        performance and physical feasibility measures must be real and contain no NaN.
        Signed infinities retain their physical-response meaning; predictions and
        training data stay finite.
    model : RetainedPredictionModel
        Fitted model retaining aligned training designs and measures.
    lower_limits, upper_limits : array_like
        Inclusive limits used consistently for training, predicted, and
        evaluated deficits.
    measure_choice : str or int, default="solution"
        ``1`` selects performance/solution measures and ``2`` selects physical
        feasibility measures from bottom-up evaluations.
    sampling_function : BoxSamplingFunction, optional
        Candidate generator receiving the sampling box (the relaxed training-data box,
        or ``validation_region``), requested count, generator, and sampling options.
    sampling_options : mapping, optional
        Keyword arguments forwarded to ``sampling_function``.
    number_candidate_samples : int, default=100000
        Positive candidate-pool size. The result keeps the sorted pool and five
        aligned score arrays, about
        ``8 * number_candidate_samples * (n_dimensions + n_outputs + 5)`` bytes.
    evaluation_batch_size : int, default=64
        Maximum physical rows per bottom-up mapping call. This controls batch
        storage independently of the total physical-evaluation budget.
    rng : numpy.random.Generator | int | None
        Random source for candidate sampling; a new default generator is created
        when omitted.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
        The result records the state before the first draw in ``initial_rng_state``.
    maximum_evaluations : int or None, default=500
        Hard expensive-row budget over the candidate pool, a positive integer;
        unchecked results are NaN. None sets no budget, so every candidate is checked.
        No observed misclassification returns threshold None and an explicit status.
        The default limits cost; it is not a statistical guarantee.
    conversion_policy : DeficitConversionPolicy, optional
        Normalization and directional limit weights. If supplied, it overrides the limit
        arguments. The function freezes normalization to the observed reference. The
        policy used and returned sets ``reject_positive_infinity=True``.
    scoring_policy : DeficitScoringPolicy, optional
        Requirement weights and aggregation applied to every data source.
    normalization_reference : ndarray, optional
        Reference measures used once to infer normalization. Defaults to evaluated
        validation measures here and retained training measures in score search.
    validation_region : Box, optional
        Finite ordered box that replaces the training-derived sampling box. Its
        dimension must equal the training-design dimension. None (default) samples the
        training-derived box.

    Returns
    -------
    UncertaintyScoreSearchResult
        Sampling box, candidates sorted by absolute predicted score, predicted
        deficits/scores/labels, sparse evaluated scores and labels, search
        threshold, and complete iteration trace. Counts, checked absolute-score
        range, and the evaluation budget describe completed coverage. Unchecked
        entries in both evaluated arrays remain NaN. Checked rows without errors
        report ``NoErrorsObserved`` and leave the threshold unavailable. The search
        evidence also holds the checked ranks (``checked_indices``), the smallest
        absolute predicted score of an observed error (``nearest_error_score``), the
        score range that each check represents (``score_strata``), and the random state
        before the first draw (``initial_rng_state``).

    Raises
    ------
    ValueError
        If a count is not a positive integer, or ``maximum_evaluations`` is neither a
        positive integer nor None. If ``measure_choice`` names no response
        group. If the model data, sampler output, predictions, or mapping outputs are
        invalid. If the evaluated and predicted widths differ. If ``validation_region``
        has another dimension than the training designs.
    TypeError
        If the mapping result has an unsupported form.

    Notes
    -----
    The function sorts candidates by absolute predicted score and evaluates bounded,
    evenly spaced ranks. It compares observed and predicted labels on the shared score
    scale without assuming errors vary monotonically.

    Up to ``maximum_evaluations`` (default 500) evenly spaced ranks are evaluated.
    For ``n`` candidates and ``m = min(maximum_evaluations, n)`` checks, the checked
    one-based ranks are ``round(linspace(1, n, m))``, rounded half away from zero.
    With ``maximum_evaluations=None``, ``m = n``. Rounding selects the rank nearest each
    evenly spaced position, so the checks cover small and large absolute scores
    symmetrically. Truncation would shift every check toward smaller absolute scores.
    Equal rounded ranks are checked once. Every candidate is checked when the pool fits
    that budget. ``checked_indices`` holds the zero-based checked ranks.

    The threshold is the maximum observed error score, or None if none is observed,
    consistent with the standalone validator. ``nearest_error_score`` is the minimum
    observed error score, so the observed errors lie in the band of absolute scores
    ``[nearest_error_score, threshold]``. Both are empirical score bounds, not
    calibrated probabilities. An unavailable threshold must not imply
    trust: use physical evaluation by default. Any empirical trust policy requires an
    explicit caller decision. Unchecked NaN rows report coverage explicitly. This
    finite-sample diagnostic does not certify unsampled designs.

    Score strata: let ``c_0 < ... < c_(m-1)`` be the checked zero-based ranks. The
    stratum boundaries are ``b_0 = 0``, ``b_k = floor((c_(k-1) + c_k) / 2) + 1`` for
    ``k = 1 .. m-1``, and ``b_m = n``. Stratum ``k`` is the rank range
    ``b_k .. b_(k+1) - 1``: the ranks nearer to ``c_k`` than to its neighbors, with a
    tie assigned to the lower check. Its row of ``score_strata`` is
    ``[a[b_k], a[b_(k+1) - 1]]`` of the sorted absolute predicted scores ``a``. The
    strata partition the pool, and each holds exactly one checked candidate. A stratum
    says which scores a check stands for; its unchecked candidates stay unverified.

    Replay: create a bit generator of the same type, assign
    ``dict(result.initial_rng_state)`` to its ``state``, and pass
    ``numpy.random.Generator(bit_generator)`` as ``rng`` with the same inputs. A
    sampler that draws only from the generator then returns the same candidates.

    Score stratification selects evenly spaced positions across ordered absolute
    predicted scores.
    The default sampling box covers the training designs, so the result describes
    interpolation risk inside that box. A ``validation_region`` beyond the training box
    probes extrapolation risk, where the surrogate has no nearby observations.
    A fixed normalization reference supplies a common divisor for observed and predicted
    responses.
    Monotone errors would change in only one direction with score rank; this search
    makes no such assumption.
    The search stores evaluated candidate scores and labels for later reuse. This is
    caching: already evaluated rows avoid another expensive evaluator call.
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
