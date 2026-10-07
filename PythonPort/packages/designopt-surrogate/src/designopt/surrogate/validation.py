"""Validate surrogate predictions with held-out folds or evaluated classification errors.

Cross-validation predicts each observation from a model fitted without its validation fold.
Uncertainty checks retain the largest absolute predicted score among observed classification errors.
This observed error envelope does not establish reliability for unsampled designs.

A fold is a validation group withheld from the corresponding fit. Out-of-fold
predictions therefore exclude their own group.
An error envelope bounds the absolute predicted scores of observed classification
errors.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from designopt.core import (
    BottomUpMapping,
    DeficitConversionPolicy,
    DeficitScoringPolicy,
)
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box, bounding_boxes
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.active_learning import (
    uniform_design_box_sampler,
)
from designopt.surrogate.fitting import FitMetadataPolicy, observation_weights
from designopt.surrogate.learning_boundaries import (
    BoxSamplingFunction,
    _chosen_measure,
    _evaluate_bottom_up,
    _use_performance,
    _validate_box_sample,
)
from designopt.surrogate.learning_work import (
    LearningLedger,
    LearningWorkEvidence,
    LearningWorkPolicy,
    effective_work_policy,
)
from designopt.surrogate.metrics import RegressionMetrics, regression_metrics
from designopt.surrogate.model_protocols import (
    PredictionModel,
    RetainedPredictionModel,
    TrainableModel,
    _real_numeric_array,
    validate_prediction_batch,
)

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

    ``folds`` is empty when ``save_only_performance_metrics`` is true.  Fold
    metrics remain available through ``fold_metrics`` in either mode, and the compact
    output keeps the same result type.

    An out-of-fold prediction comes from a model trained without that observation's
    validation group.
    """

    predictions: FloatArray
    true_measures: FloatArray
    fold_index: NDArray[np.int64]
    metrics: RegressionMetrics
    model: TrainableModel
    fold_metrics: tuple[RegressionMetrics, ...] = ()
    folds: tuple[CrossValidationFold, ...] = ()
    save_only_performance_metrics: bool = False
    work: LearningWorkEvidence = field(default_factory=LearningWorkEvidence)


@dataclass(frozen=True, slots=True, eq=False)
class UncertaintyThresholdResult(ImmutableArrayRecord):
    """Observed classification errors and their finite-sample score envelope.

    ``threshold`` is the largest absolute predicted score among observed errors.
    It remains None with ``status='NoErrorsObserved'`` when all checked labels agree.
    ``tested_rows``, ``error_count``, and ``tested_absolute_score_range`` describe
    the checked sample. This evidence does not certify unchecked designs.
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

    Score stratification selects candidates across ordered score ranks rather than
    assuming error changes monotonically.
    """

    iteration: int
    evaluated_samples: FloatArray
    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    mapping_metadata: object | None
    predicted_deficit: FloatArray
    predicted_score: FloatArray
    predicted_label: NDArray[np.bool_]
    evaluated_score: FloatArray
    evaluated_label: NDArray[np.bool_]
    checked_indices: NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class UncertaintyScoreSearchResult(ImmutableArrayRecord):
    """Bounded score-stratified evidence with an optional observed-error threshold.

    ``threshold`` remains None when no error was observed. ``status`` distinguishes
    ``NoErrorsObserved`` from ``InsufficientEvidence``, which means no row was checked.
    ``tested_rows`` and ``error_count`` count completed observations. The absolute
    predicted-score range describes checked rows, not a certified interval.

    ``requested_evaluation_budget`` records the caller's physical-row cap.
    ``evaluation_budget`` includes a smaller supplied resource-policy cap.
    ``evaluation_batch_size`` bounds physical rows per mapping call. Candidate
    prediction remains separate from expensive physical evaluation.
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
    status: Literal["ObservedErrors", "NoErrorsObserved", "InsufficientEvidence"]
    tested_rows: int
    error_count: int
    tested_absolute_score_range: tuple[float, float] | None
    candidate_count: int
    requested_evaluation_budget: int
    evaluation_budget: int
    evaluation_batch_size: int
    conversion_policy: DeficitConversionPolicy | None = None
    scoring_policy: DeficitScoringPolicy | None = None
    work: LearningWorkEvidence = field(default_factory=LearningWorkEvidence)


def cross_validate(
    model_factory: ModelFactory,
    design_samples: FloatArray,
    measures: FloatArray,
    *,
    n_folds: int | Sequence[int] | NDArray[np.integer] = 5,
    data_validation_partition: int | Sequence[int] | NDArray[np.integer] | None = None,
    save_only_performance_metrics: bool = False,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
    logging_level: int | str | None = None,
    n_predictors: int | None = None,
    training_weights: FloatArray | None = None,
    diagnostic_weights: FloatArray | None = None,
    fit_metadata: FitMetadataPolicy | None = None,
    fit_adapter: FitAdapter | None = None,
    work_policy: LearningWorkPolicy | None = None,
) -> CrossValidationResult:
    """Fit deterministic (reproducible for the same inputs) folds without depending on scikit-learn.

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
    n_folds : int or array_like of int, default=5
        Balanced fold count or one positive fold label per sample. Arbitrary
        labels are normalized in first-appearance order.
    data_validation_partition : int or array_like of int, optional
        Explicit partition specification taking precedence over ``n_folds``.
    save_only_performance_metrics : bool, default=False
        Omit the data-heavy :class:`CrossValidationFold` records when true;
        aggregate and per-fold metrics are still retained.
    shuffle : bool, default=True
        Randomize sample order before assigning balanced scalar-count folds.
        Explicit assignment vectors are never shuffled.
    rng : numpy.random.Generator, optional
        Generator used only for shuffled scalar-count folds. Omission uses a
        new generator seeded with :data:`CROSS_VALIDATION_PARTITION_SEED` so
        the partition is reproducible across calls.
    logging_level : int or str, optional
        Standard logging severity used for one progress message per fold. No
        progress messages are emitted when omitted.
    training_weights : ndarray, optional
        Observation vector or covariance matrix passed to each fit. Covariance
        matrices are subset on both training-row axes; final fitting uses all rows.
    diagnostic_weights : ndarray of shape (n_samples,), optional
        Independent nonnegative reporting weights, subset for fold metrics.
        Every held-out fold must contain positive diagnostic weight mass.
        This requirement is checked before creating or fitting any fold model.
    fit_metadata : FitMetadataPolicy, optional
        Row-associated fitting data selected with each training fold.
    fit_adapter : callable, optional
        Receives (model, designs, measures, training_weights, fit_metadata) and
        returns the fitted model. Use for metadata beyond built-in adapters.
    work_policy : LearningWorkPolicy, optional
        Predictor-row, fold-round, retained-training and evidence controls.
    n_predictors : int, optional
        Predictor count excluding the intercept. Omission uses the fitted
        model's ``n_predictors`` when available; otherwise adjusted R-squared
        remains unavailable while ordinary R-squared is still reported.

    Returns
    -------
    CrossValidationResult
        Out-of-fold predictions in original sample order, normalized zero-based (first index is 0)
        fold indices, aggregate and fold metrics, optional fold records, and a
        model refitted to all supplied data.

    A scalar partition specification creates that many balanced folds.  A
    one-dimensional integer specification assigns each sample to a fold;
    arbitrary positive labels are normalized in first-appearance order.  The
    ``data_validation_partition`` keyword takes precedence over the legacy ``n_folds`` name.

    Notes
    -----
    Assign or validate folds, fit each training subset, and write held-out predictions
    back to their original rows. Subset training weights and diagnostic weights
    independently. Fit a final model to all observations after validation.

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
    partition = n_folds if data_validation_partition is None else data_validation_partition
    if isinstance(partition, (int, np.integer)) and not isinstance(partition, (bool, np.bool_)):
        number_folds = int(partition)
        if not 2 <= number_folds <= x.shape[0]:
            raise ValueError("partition count must be between two and the sample count")
        generator = np.random.default_rng(CROSS_VALIDATION_PARTITION_SEED) if rng is None else rng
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

    logger = logging.getLogger(__name__)
    if logging_level is None:
        effective_level: int | None = None
    elif isinstance(logging_level, str):
        candidate = logging.getLevelName(logging_level.upper())
        if not isinstance(candidate, int):
            raise ValueError("logging_level must be a standard logging level")
        effective_level = candidate
    elif isinstance(logging_level, int) and not isinstance(logging_level, bool):
        effective_level = logging_level
    else:
        raise ValueError("logging_level must be an integer, string, or None")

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
    ledger = LearningLedger(effective_work_policy(work_policy, ResourceBudgetPolicy()))
    ledger.require_training(x.shape[0])
    if (
        ledger.policy.maximum_predictor_rows is not None
        and x.shape[0] > ledger.policy.maximum_predictor_rows
    ):
        raise OverflowError("maximum_predictor_rows insufficient for cross-validation rows")
    if (
        ledger.policy.maximum_proposal_rounds is not None
        and number_folds > ledger.policy.maximum_proposal_rounds
    ):
        raise OverflowError("maximum_proposal_rounds insufficient for cross-validation folds")
    if not save_only_performance_metrics and ledger.policy.retain_trace:
        ledger.require_retention(number_folds * x.shape[0] * (3 * x.shape[1] + 3 * y.shape[1]) * 8)

    def fit_rows(indices: np.ndarray) -> TrainableModel:
        """Fit a fresh model with metadata selected on both covariance axes.

        An adapter is a function supplied by the caller to fit the model with its
        selected data.
        Matrix weights require selection on both row axes to preserve observation
        pairing.
        """
        weights = (
            None
            if training is None
            else (training[indices] if training.ndim == 1 else training[np.ix_(indices, indices)])
        )
        selected_metadata = metadata.subset(indices, x.shape[0])
        model = model_factory()
        if fit_adapter is not None:
            model = fit_adapter(model, x[indices], y[indices], weights, selected_metadata)
        elif (
            weights is None
            and not selected_metadata.static_options
            and not selected_metadata.row_metadata
        ):
            model = model.fit(x[indices], y[indices])
        else:
            from inspect import signature

            parameters = signature(model.fit).parameters
            keywords: dict[str, object] = {}
            if weights is not None:
                weight_name = (
                    "sample_weights" if "sample_weights" in parameters else "sample_weight"
                )
                keywords[weight_name] = weights
            if selected_metadata.static_options or selected_metadata.row_metadata:
                keywords["fit_metadata"] = selected_metadata
            model = model.fit(x[indices], y[indices], **keywords)
        ledger.fit_completed(model)
        return model

    predictions = np.empty_like(y)
    fold_records: list[CrossValidationFold] = []
    fold_metrics: list[RegressionMetrics] = []
    for fold in range(number_folds):
        held_out = folds == fold
        if effective_level is not None:
            logger.log(
                effective_level,
                "Training cross-validation fold %d/%d",
                fold + 1,
                number_folds,
            )
        if not ledger.begin_round():
            raise OverflowError("maximum_proposal_rounds insufficient for cross-validation folds")
        model = fit_rows(np.flatnonzero(~held_out))
        ledger.request_prediction(int(np.count_nonzero(held_out)))
        fold_prediction = validate_prediction_batch(
            model.predict(x[held_out]), int(np.count_nonzero(held_out)), y.shape[1]
        ).mean
        ledger.completed_predictor_rows += int(np.count_nonzero(held_out))
        ledger.completed_rounds += 1
        predictions[held_out] = fold_prediction
        predictors = (
            n_predictors if n_predictors is not None else getattr(model, "n_predictors", None)
        )
        metrics = regression_metrics(
            y[held_out],
            fold_prediction,
            sample_weights=None if diagnostics is None else diagnostics[held_out],
            n_predictors=predictors,
        )
        fold_metrics.append(metrics)
        if not save_only_performance_metrics and ledger.policy.retain_trace:
            fold_records.append(
                CrossValidationFold(
                    fold=fold,
                    design_training=x[~held_out].copy(),
                    measure_training=y[~held_out].copy(),
                    design_validation=x[held_out].copy(),
                    measure_validation=y[held_out].copy(),
                    model=model,
                    predicted_measure_validation=fold_prediction.copy(),
                    metrics=metrics,
                )
            )
    for record in fold_records:
        ledger.retain(record)
    fitted = fit_rows(np.arange(x.shape[0]))
    ledger.retain((predictions, y, folds, fitted))
    return CrossValidationResult(
        predictions=predictions,
        true_measures=y.copy(),
        fold_index=folds,
        metrics=regression_metrics(
            y,
            predictions,
            sample_weights=diagnostics,
            n_predictors=n_predictors
            if n_predictors is not None
            else getattr(fitted, "n_predictors", None),
        ),
        model=fitted,
        fold_metrics=tuple(fold_metrics),
        folds=tuple(fold_records),
        save_only_performance_metrics=bool(save_only_performance_metrics),
        work=ledger.evidence(),
    )


def _frozen_conversion(
    policy: DeficitConversionPolicy | None,
    lower_limits: object,
    upper_limits: object,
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
        Policy with one fixed normalization factor per output. A policy that already
        uses fixed normalization is returned unchanged.

    Notes
    -----
    A deficit measures response violation relative to its requirement limits.
    Inferring separate divisors for observations and predictions would change their scale.
    Resolve the divisor from the observed reference once, then reuse it for both scores.
    This keeps classification comparisons and error thresholds in common normalized units.
    """
    conversion = policy or DeficitConversionPolicy(
        lower_limit=lower_limits, upper_limit=upper_limits
    )
    if conversion.normalize_with_measure:
        _, factor = conversion.convert(_real_numeric_array(reference, "normalization_reference"))
        conversion = replace(conversion, normalization_factor=factor, normalize_with_measure=False)
    return conversion


def validate_uncertainty_threshold(
    model: PredictionModel,
    validation_designs: FloatArray,
    evaluated_measures: FloatArray,
    *,
    lower_limits: object = -np.inf,
    upper_limits: object = np.inf,
    conversion_policy: DeficitConversionPolicy | None = None,
    scoring_policy: DeficitScoringPolicy | None = None,
    normalization_reference: FloatArray | None = None,
) -> UncertaintyThresholdResult:
    """Find the maximum absolute predicted score with observed misclassification.

    Parameters
    ----------
    model : SurrogateModel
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
        Normalization and directional limit weights. If supplied, override the limit
        arguments. Freeze normalization to the observed reference.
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

    A missing threshold means no error boundary was observed. It does not imply
    that unchecked predictions are reliable. Use physical evaluation by default
    when a caller requires a fidelity decision. For an observed threshold, treat
    abs(score) <= threshold as uncertain. This envelope does not certify
    unsampled designs.

    Notes
    -----
    Convert observed and predicted measures using one fixed normalization reference,
    then compare inclusive classifications. Take the largest absolute predicted score
    among errors. No observed error leaves the threshold unavailable.

    Misclassification means observed and predicted responses produce different inside-
    or-outside labels.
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
        model.predict(designs), designs.shape[0], evaluated.shape[1]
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
    evaluated_deficit[np.isposinf(evaluated)] = np.inf
    predicted_label, predicted_score = scoring.score(predicted_deficit)
    evaluated_label, evaluated_score = scoring.score(evaluated_deficit)
    misclassified = predicted_label != evaluated_label
    error_count = int(np.count_nonzero(misclassified))
    threshold = float(np.max(np.abs(predicted_score[misclassified]))) if error_count else None
    absolute_score = np.abs(predicted_score)
    return UncertaintyThresholdResult(
        threshold=threshold,
        validation_designs=designs.copy(),
        evaluated_measures=evaluated.copy(),
        predicted_measures=prediction.copy(),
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
    lower_limits: object,
    upper_limits: object,
    *,
    measure_choice: str | int = "solution",
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    number_candidate_samples: int = 100_000,
    evaluation_batch_size: int = 64,
    rng: np.random.Generator | None = None,
    maximum_evaluations: int = 500,
    resource_policy: ResourceBudgetPolicy | None = None,
    conversion_policy: DeficitConversionPolicy | None = None,
    scoring_policy: DeficitScoringPolicy | None = None,
    normalization_reference: FloatArray | None = None,
    work_policy: LearningWorkPolicy | None = None,
) -> UncertaintyScoreSearchResult:
    """Estimate the maximum observed error score over score-stratified candidates.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator used for a bounded score-stratified candidate subset. Available
        response groups must be real and contain no NaN. Signed infinities retain
        their physical-response meaning; predictions and training data stay finite.
    model : SurrogateModel
        Fitted model retaining aligned training designs and measures.
    lower_limits, upper_limits : array_like
        Inclusive limits used consistently for training, predicted, and
        evaluated deficits.
    measure_choice : str or int, default="solution"
        Select performance/solution measures (``1``) or physical-feasibility
        measures (``2``) from bottom-up evaluations.
    sampling_function : BoxSamplingFunction, optional
        Candidate generator receiving the relaxed training-data box, requested
        count, generator, and sampling options.
    sampling_options : mapping, optional
        Keyword arguments forwarded to ``sampling_function``.
    number_candidate_samples : int, default=100000
        Positive candidate-pool size.
    evaluation_batch_size : int, default=64
        Maximum physical rows per bottom-up mapping call. This controls batch
        storage independently of the total physical-evaluation budget.
    rng : numpy.random.Generator, optional
        Random source for candidate sampling; a new default generator is created
        when omitted.

    maximum_evaluations : int, default=500
        Hard expensive-row cap over the candidate pool; unchecked results are
        NaN. No observed misclassification returns threshold None and an explicit
        status. The default is a work policy, not a statistical guarantee.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds candidate arrays/counts and the expensive-row cap.
    conversion_policy : DeficitConversionPolicy, optional
        Normalization and directional limit weights. If supplied, override the limit
        arguments. Freeze normalization to the observed reference.
    scoring_policy : DeficitScoringPolicy, optional
        Requirement weights and aggregation applied to every data source.
    normalization_reference : ndarray, optional
        Reference measures used once to infer normalization. Defaults to evaluated
        validation measures here and retained training measures in score search.

    Returns
    -------
    UncertaintyScoreSearchResult
        Sampling box, candidates sorted by absolute predicted score, predicted
        deficits/scores/labels, sparse evaluated scores and labels, search
        threshold, and complete iteration trace. Counts, checked absolute-score
        range, and effective budgets describe completed coverage. Unchecked
        entries in both evaluated arrays remain NaN. Zero checked rows report
        ``InsufficientEvidence``; checked rows without errors report
        ``NoErrorsObserved``. Both leave threshold unavailable.

    Candidates are sorted by absolute predicted score and up to
    ``maximum_evaluations`` (default 500) evenly spaced ranks are evaluated.
    Every candidate is checked when the pool fits that budget. This makes no
    monotone-error assumption. The threshold is the maximum observed error
    score, or None if none is observed, consistent with the standalone validator.
    An unavailable threshold must not imply trust: use physical evaluation by
    default. Any empirical trust policy requires an explicit caller decision.
    Unchecked NaN rows report coverage explicitly. This finite-sample diagnostic
    does not certify unsampled designs.

    Notes
    -----
    Sort candidates by absolute predicted score and evaluate bounded, evenly spaced
    ranks. Compare observed and predicted labels on the shared score scale without
    assuming errors vary monotonically.

    Score stratification selects evenly spaced positions across ordered absolute
    predicted scores.
    A fixed normalization reference supplies a common divisor for observed and predicted
    responses.
    Monotone errors would change in only one direction with score rank; this search
    makes no such assumption.
    Store evaluated candidate scores and labels for later reuse. This is caching:
    already evaluated rows avoid another expensive evaluator call.
    """

    for name, value in (
        ("maximum_evaluations", maximum_evaluations),
        ("number_candidate_samples", number_candidate_samples),
        ("evaluation_batch_size", evaluation_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    resource = resource_policy or ResourceBudgetPolicy()
    ledger = LearningLedger(effective_work_policy(work_policy, resource))
    resource.require_at_most(number_candidate_samples, "maximum_samples", "uncertainty candidates")
    requested_evaluation_budget = maximum_evaluations
    if resource_policy is not None:
        maximum_evaluations = min(maximum_evaluations, resource.maximum_evaluations)
    use_performance = _use_performance(measure_choice)
    training = model.design_samples
    measure_train = model.measures
    if training is None or measure_train is None:
        raise ValueError("model must contain fitted training designs and measures")
    training_designs = _real_numeric_array(training, "training designs")
    if training_designs.ndim == 2:
        resource.estimate_allocation(
            number_candidate_samples,
            training_designs.shape[1] + 8,
            operation="uncertainty candidates",
        )
    training_measures = _real_numeric_array(measure_train, "training measures")
    if training_measures.ndim == 1:
        training_measures = training_measures[:, None]
    if (
        training_designs.ndim != 2
        or training_designs.shape[0] == 0
        or training_measures.ndim != 2
        or training_measures.shape[0] != training_designs.shape[0]
        or np.any(~np.isfinite(training_designs))
        or np.any(~np.isfinite(training_measures))
    ):
        raise ValueError("model training data must be finite aligned matrices")
    ledger.require_training(training_designs.shape[0])
    ledger.require_retention(
        number_candidate_samples * (training_designs.shape[1] + training_measures.shape[1] + 5) * 8
    )
    conversion = _frozen_conversion(
        conversion_policy,
        lower_limits,
        upper_limits,
        training_measures if normalization_reference is None else normalization_reference,
    )
    scoring = scoring_policy or DeficitScoringPolicy()
    train_deficit, _ = conversion.convert(training_measures)
    train_label, _ = scoring.score(train_deficit)
    _, sampling_box = bounding_boxes(
        training_designs,
        train_label if np.any(train_label) else None,
    )
    generator = np.random.default_rng() if rng is None else rng
    candidates = _validate_box_sample(
        sampling_function(
            sampling_box,
            number_candidate_samples,
            generator,
            **dict(sampling_options or {}),
        ),
        sampling_box,
        expected_rows=number_candidate_samples,
    )
    if candidates.shape != (number_candidate_samples, training_designs.shape[1]) or np.any(
        ~np.isfinite(candidates)
    ):
        raise ValueError(
            "sampling_function must return a finite number_candidate_samples-by-dimension matrix"
        )
    ledger.request_prediction(candidates.shape[0])
    predicted_measures = validate_prediction_batch(
        model.predict(candidates), candidates.shape[0], training_measures.shape[1]
    ).mean
    ledger.completed_predictor_rows += candidates.shape[0]
    if predicted_measures.shape[1] != training_measures.shape[1]:
        raise ValueError("model prediction width does not match its training measures")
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
    coverage = np.unique(
        np.linspace(
            0,
            number_candidate_samples - 1,
            min(maximum_evaluations, number_candidate_samples),
            dtype=np.int64,
        )
    )
    for iteration, start in enumerate(range(0, coverage.size, evaluation_batch_size), 1):
        if not ledger.begin_round():
            break
        check = coverage[start : start + evaluation_batch_size]
        evaluate_indices = check
        evaluation = _evaluate_bottom_up(
            bottom_up_mapping, candidates[evaluate_indices], allow_infinite=True
        )
        measures = _chosen_measure(evaluation, use_performance)
        if measures.shape[1] != predicted_measures.shape[1]:
            raise ValueError("evaluated and predicted measure widths must match")
        deficit, _ = conversion.convert(measures)
        deficit[np.isposinf(measures)] = np.inf
        label_batch, score_batch = scoring.score(deficit)
        evaluated_label[evaluate_indices] = label_batch
        evaluated_score[evaluate_indices] = score_batch
        record = UncertaintyValidationIteration(
            iteration,
            candidates[evaluate_indices].copy(),
            evaluation.performance,
            evaluation.physical_feasibility,
            evaluation.metadata,
            predicted_deficit[evaluate_indices].copy(),
            predicted_score[evaluate_indices].copy(),
            predicted_label[evaluate_indices].copy(),
            evaluated_score[evaluate_indices].copy(),
            np.asarray(evaluated_label[evaluate_indices], dtype=bool),
            check.copy(),
        )
        ledger.completed_rounds += 1
        if ledger.policy.retain_trace:
            ledger.retain(record)
            records.append(record)
    observed = np.isfinite(evaluated_label)
    errors = observed & (predicted_label != evaluated_label)
    tested_rows = int(np.count_nonzero(observed))
    error_count = int(np.count_nonzero(errors))
    threshold = float(np.max(np.abs(predicted_score[errors]))) if error_count else None
    status: Literal["ObservedErrors", "NoErrorsObserved", "InsufficientEvidence"] = (
        "ObservedErrors"
        if error_count
        else ("NoErrorsObserved" if tested_rows else "InsufficientEvidence")
    )
    absolute_score = np.abs(predicted_score[observed])
    tested_absolute_score_range = (
        (float(np.min(absolute_score)), float(np.max(absolute_score))) if tested_rows else None
    )

    ledger.retain(
        (
            candidates,
            predicted_deficit,
            predicted_score,
            predicted_label,
            evaluated_score,
            evaluated_label,
        )
    )
    return UncertaintyScoreSearchResult(
        threshold=threshold,
        sampling_box=sampling_box,
        candidate_designs=candidates.copy(),
        predicted_deficit=predicted_deficit.copy(),
        predicted_score=predicted_score.copy(),
        predicted_label=predicted_label.copy(),
        evaluated_score=evaluated_score.copy(),
        evaluated_label=evaluated_label.copy(),
        iterations=tuple(records),
        status=status,
        tested_rows=tested_rows,
        error_count=error_count,
        tested_absolute_score_range=tested_absolute_score_range,
        candidate_count=number_candidate_samples,
        requested_evaluation_budget=requested_evaluation_budget,
        evaluation_budget=maximum_evaluations,
        evaluation_batch_size=evaluation_batch_size,
        conversion_policy=conversion,
        scoring_policy=scoring,
        work=ledger.evidence(),
    )
