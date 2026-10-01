"""Deterministic cross-validation for fast-forward models.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core import (
    BottomUpMapping,
    deficit_to_label_score,
    measure_to_deficit,
)
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box, bounding_boxes
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.active_learning import (
    BoxSamplingFunction,
    _chosen_measure,
    _evaluate_bottom_up,
    _use_performance,
    uniform_design_box_sampler,
)
from designopt.surrogate.metrics import RegressionMetrics, regression_metrics
from designopt.surrogate.model_protocols import SurrogateModel

ModelFactory = Callable[[], SurrogateModel]

CROSS_VALIDATION_PARTITION_SEED = 0
"""Seed of the fallback generator that shuffles balanced cross-validation folds.

:func:`cross_validate` is the one documented exception to the library's
unseeded-fallback convention: omitting ``rng`` produces the same partition on
every call so reported fold metrics are reproducible without threading a
generator through calling code.
"""


@dataclass(frozen=True, slots=True)
class CrossValidationFold(ImmutableArrayRecord):
    """Training, validation, model, prediction, and metrics for one fold."""

    fold: int
    design_training: FloatArray
    measure_training: FloatArray
    design_validation: FloatArray
    measure_validation: FloatArray
    model: SurrogateModel
    predicted_measure_validation: FloatArray
    metrics: RegressionMetrics


@dataclass(frozen=True, slots=True)
class CrossValidationResult(ImmutableArrayRecord):
    """Out-of-fold predictions, fold details, and the fitted all-data model.

    ``folds`` is empty when ``save_only_performance_metrics`` is true.  Fold
    metrics remain available through ``fold_metrics`` in either mode, and the compact
    output keeps the same result type.
    """

    predictions: FloatArray
    true_measures: FloatArray
    fold_index: NDArray[np.int64]
    metrics: RegressionMetrics
    model: SurrogateModel
    fold_metrics: tuple[RegressionMetrics, ...] = ()
    folds: tuple[CrossValidationFold, ...] = ()
    save_only_performance_metrics: bool = False


@dataclass(frozen=True, slots=True)
class UncertaintyThresholdResult(ImmutableArrayRecord):
    """Observed surrogate classification reliability on a validation sample."""

    threshold: float
    validation_designs: FloatArray
    evaluated_measures: FloatArray
    predicted_measures: FloatArray
    evaluated_score: FloatArray
    predicted_score: FloatArray
    evaluated_label: NDArray[np.bool_]
    predicted_label: NDArray[np.bool_]
    is_misclassified: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class UncertaintyValidationIteration(ImmutableArrayRecord):
    """New bottom-up evaluations made during one score-stratified batch."""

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


@dataclass(frozen=True, slots=True)
class UncertaintyScoreSearchResult(ImmutableArrayRecord):
    """Uncertainty-score search result with a complete evaluation trace."""

    threshold: float
    sampling_box: Box
    candidate_designs: FloatArray
    predicted_deficit: FloatArray
    predicted_score: FloatArray
    predicted_label: NDArray[np.bool_]
    evaluated_score: FloatArray
    evaluated_label: FloatArray
    iterations: tuple[UncertaintyValidationIteration, ...]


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
) -> CrossValidationResult:
    """Fit deterministic folds without depending on scikit-learn.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory creating a fresh unfitted surrogate for each fold
        and for the final all-data fit.
    design_samples : array_like
        Sample-major design matrix.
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
    n_predictors : int, optional
        Predictor count excluding the intercept. Omission uses the fitted
        model's ``n_predictors`` when available; otherwise adjusted R-squared
        remains unavailable while ordinary R-squared is still reported.

    Returns
    -------
    CrossValidationResult
        Out-of-fold predictions in original sample order, normalized zero-based
        fold indices, aggregate and fold metrics, optional fold records, and a
        model refitted to all supplied data.

    A scalar partition specification creates that many balanced folds.  A
    one-dimensional integer specification assigns each sample to a fold;
    arbitrary positive labels are normalized in first-appearance order.  The
    ``data_validation_partition`` keyword takes precedence over the legacy ``n_folds`` name.
    """
    x = np.asarray(design_samples, dtype=np.float64)
    y = np.asarray(measures, dtype=np.float64)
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
            assignments.ndim != 1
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
        model = model_factory().fit(x[~held_out], y[~held_out])
        fold_prediction = model.predict(x[held_out]).mean
        predictions[held_out] = fold_prediction
        predictors = (
            n_predictors if n_predictors is not None else getattr(model, "n_predictors", None)
        )
        metrics = regression_metrics(y[held_out], fold_prediction, n_predictors=predictors)
        fold_metrics.append(metrics)
        if not save_only_performance_metrics:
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
    fitted = model_factory().fit(x, y)
    return CrossValidationResult(
        predictions=predictions,
        true_measures=y.copy(),
        fold_index=folds,
        metrics=regression_metrics(
            y,
            predictions,
            n_predictors=n_predictors
            if n_predictors is not None
            else getattr(fitted, "n_predictors", None),
        ),
        model=fitted,
        fold_metrics=tuple(fold_metrics),
        folds=tuple(fold_records),
        save_only_performance_metrics=bool(save_only_performance_metrics),
    )


def validate_uncertainty_threshold(
    model: SurrogateModel,
    validation_designs: FloatArray,
    evaluated_measures: FloatArray,
    *,
    lower_limits: object = -np.inf,
    upper_limits: object = np.inf,
) -> UncertaintyThresholdResult:
    """Find the smallest absolute predicted score with observed misclassification.

    Parameters
    ----------
    model : SurrogateModel
        Fitted model used to predict the validation designs.
    validation_designs : array_like
        Nonempty finite sample-major design matrix.
    evaluated_measures : array_like
        Finite bottom-up measures aligned with the validation rows. A vector is
        promoted to one output column and must match prediction shape.
    lower_limits, upper_limits : array_like, optional
        Inclusive measure limits accepted by :func:`measure_to_deficit`; NaN
        retains its unavailable-limit sentinel semantics.

    Returns
    -------
    UncertaintyThresholdResult
        Copied validation data, predictions, evaluated/predicted labels and
        scores, the misclassification mask, and the minimum absolute predicted
        score among errors. ``threshold`` is positive infinity when no error is
        observed.

    ``np.inf`` is returned when the supplied validation data contains no
    classification errors, explicitly signaling that no finite uncertainty
    boundary was observed.
    """

    designs = np.asarray(validation_designs, dtype=float)
    evaluated = np.asarray(evaluated_measures, dtype=float)
    if evaluated.ndim == 1:
        evaluated = evaluated[:, None]
    if (
        designs.ndim != 2
        or evaluated.ndim != 2
        or designs.shape[0] != evaluated.shape[0]
        or designs.shape[0] == 0
        or np.any(~np.isfinite(designs))
        or np.any(~np.isfinite(evaluated))
    ):
        raise ValueError("validation designs and measures must be aligned finite matrices")
    prediction = model.predict(designs).mean
    if prediction.shape != evaluated.shape:
        raise ValueError("model predictions and evaluated measures must have equal shapes")
    predicted_deficit, _ = measure_to_deficit(prediction, lower_limits, upper_limits)
    evaluated_deficit, _ = measure_to_deficit(evaluated, lower_limits, upper_limits)
    predicted_label, predicted_score = deficit_to_label_score(predicted_deficit)
    evaluated_label, evaluated_score = deficit_to_label_score(evaluated_deficit)
    misclassified = predicted_label != evaluated_label
    threshold = (
        float(np.min(np.abs(predicted_score[misclassified]))) if np.any(misclassified) else np.inf
    )
    return UncertaintyThresholdResult(
        threshold,
        designs.copy(),
        evaluated.copy(),
        prediction.copy(),
        evaluated_score,
        predicted_score,
        evaluated_label,
        predicted_label,
        misclassified,
    )


def find_uncertainty_score(
    bottom_up_mapping: BottomUpMapping | Callable[[FloatArray], object],
    model: SurrogateModel,
    lower_limits: object,
    upper_limits: object,
    *,
    measure_choice: str | int = "solution",
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    number_candidate_samples: int = 100_000,
    number_neighbor_evaluations: int = 3,
    rng: np.random.Generator | None = None,
    maximum_evaluations: int = 1000,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> UncertaintyScoreSearchResult:
    """Estimate the smallest observed error score over score-stratified candidates.

    Parameters
    ----------
    bottom_up_mapping : BottomUpMapping or callable
        Evaluator used for a bounded score-stratified candidate subset.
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
    number_neighbor_evaluations : int, default=3
        Nonnegative batch-size parameter: each batch holds up to
        2*number_neighbor_evaluations+1 evenly spaced score-rank selections.
    rng : numpy.random.Generator, optional
        Random source for candidate sampling; a new default generator is created
        when omitted.

    maximum_evaluations : int, default=1000
        Hard expensive-row cap over the candidate pool; unchecked results are
        NaN, and no observed misclassification returns an infinite threshold.
    resource_policy : ResourceBudgetPolicy, optional
        Bounds candidate arrays/counts and the expensive-row cap.
    Returns
    -------
    UncertaintyScoreSearchResult
        Sampling box, candidates sorted by absolute predicted score, predicted
        deficits/scores/labels, sparse evaluated scores and labels, search
        threshold, and complete iteration trace. Unchecked entries in both
        evaluated arrays remain NaN.

    Candidates are sorted by absolute predicted score and up to
    ``maximum_evaluations`` (default 1000) evenly spaced ranks are evaluated.
    Every candidate is checked when the pool fits that budget. This makes no
    monotone-error assumption. The threshold is the smallest observed error
    score, or infinity if none is observed, consistent with the standalone
    validator. Unchecked NaN rows report coverage explicitly; this finite-sample
    diagnostic is not a reliability certificate for unsampled designs.
    """

    for name, value, allow_zero in (
        ("maximum_evaluations", maximum_evaluations, False),
        ("number_candidate_samples", number_candidate_samples, False),
        ("number_neighbor_evaluations", number_neighbor_evaluations, True),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < int(not allow_zero):
            qualifier = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer")
    resource = resource_policy or ResourceBudgetPolicy()
    resource.require_at_most(number_candidate_samples, "maximum_samples", "uncertainty candidates")
    if resource_policy is not None:
        maximum_evaluations = min(maximum_evaluations, resource.maximum_evaluations)
    use_performance = _use_performance(measure_choice)
    training = model.design_samples
    measure_train = model.measures
    if training is None or measure_train is None:
        raise ValueError("model must contain fitted training designs and measures")
    training_designs = np.asarray(training, dtype=float)
    if training_designs.ndim == 2:
        resource.estimate_allocation(
            number_candidate_samples,
            training_designs.shape[1] + 8,
            operation="uncertainty candidates",
        )
    training_measures = np.asarray(measure_train, dtype=float)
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
    train_deficit, _ = measure_to_deficit(
        training_measures,
        lower_limits,
        upper_limits,
    )
    train_label, _ = deficit_to_label_score(train_deficit)
    _, sampling_box = bounding_boxes(
        training_designs,
        train_label if np.any(train_label) else None,
    )
    generator = np.random.default_rng() if rng is None else rng
    candidates = np.asarray(
        sampling_function(
            sampling_box,
            number_candidate_samples,
            generator,
            **dict(sampling_options or {}),
        ),
        dtype=float,
    )
    if candidates.shape != (number_candidate_samples, training_designs.shape[1]) or np.any(
        ~np.isfinite(candidates)
    ):
        raise ValueError(
            "sampling_function must return a finite number_candidate_samples-by-dimension matrix"
        )
    predicted_measures = model.predict(candidates).mean
    if predicted_measures.shape[1] != training_measures.shape[1]:
        raise ValueError("model prediction width does not match its training measures")
    predicted_deficit, _ = measure_to_deficit(
        predicted_measures,
        lower_limits,
        upper_limits,
    )
    predicted_label, predicted_score = deficit_to_label_score(predicted_deficit)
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
    batch_size = 2 * number_neighbor_evaluations + 1
    for iteration, start in enumerate(range(0, coverage.size, batch_size), 1):
        check = coverage[start : start + batch_size]
        evaluate_indices = check
        if evaluate_indices.size:
            evaluation = _evaluate_bottom_up(bottom_up_mapping, candidates[evaluate_indices])
            measures = _chosen_measure(evaluation, use_performance)
            if measures.shape[1] != predicted_measures.shape[1]:
                raise ValueError("evaluated and predicted measure widths must match")
            deficit, _ = measure_to_deficit(measures, lower_limits, upper_limits)
            label_batch, score_batch = deficit_to_label_score(deficit)
            evaluated_label[evaluate_indices] = label_batch
            evaluated_score[evaluate_indices] = score_batch
            performance = evaluation.performance
            physical = evaluation.physical_feasibility
            metadata = evaluation.metadata
        else:
            # No callback is made when every neighboring design is cached.
            performance = None
            physical = None
            metadata = None
        records.append(
            UncertaintyValidationIteration(
                iteration,
                candidates[evaluate_indices].copy(),
                performance,
                physical,
                metadata,
                predicted_deficit[evaluate_indices].copy(),
                predicted_score[evaluate_indices].copy(),
                predicted_label[evaluate_indices].copy(),
                evaluated_score[evaluate_indices].copy(),
                np.asarray(evaluated_label[evaluate_indices], dtype=bool),
                check.copy(),
            )
        )
    observed = np.isfinite(evaluated_label)
    errors = observed & (predicted_label != evaluated_label)
    threshold = float(np.min(np.abs(predicted_score[errors]))) if np.any(errors) else np.inf

    return UncertaintyScoreSearchResult(
        threshold,
        sampling_box,
        candidates.copy(),
        predicted_deficit.copy(),
        predicted_score.copy(),
        predicted_label.copy(),
        evaluated_score.copy(),
        evaluated_label.copy(),
        tuple(records),
    )
