"""Deterministic cross-validation for fast-forward models.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core import (
    BottomUpMapping,
    deficit_to_label_score,
    measure_to_deficit,
)
from designopt.geometry import Box, bounding_boxes
from designopt.surrogates.active_learning import (
    BoxSamplingFunction,
    _chosen_measure,
    _evaluate_bottom_up,
    _use_performance,
    uniform_design_box_sampler,
)
from designopt.surrogates.metrics import RegressionMetrics, regression_metrics
from designopt.surrogates.models import SurrogateModel

FloatArray = NDArray[np.float64]
ModelFactory = Callable[[], SurrogateModel]


@dataclass(frozen=True, slots=True)
class CrossValidationResult:
    """Out-of-fold predictions, metrics, and the fitted all-data model."""

    predictions: FloatArray
    true_measures: FloatArray
    fold_index: NDArray[np.int64]
    metrics: RegressionMetrics
    model: SurrogateModel


@dataclass(frozen=True, slots=True)
class UncertaintyThresholdResult:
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
class UncertaintyValidationIteration:
    """New bottom-up evaluations made during one binary-search step."""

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
class UncertaintyScoreSearchResult:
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
    n_folds: int = 5,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> CrossValidationResult:
    """Fit deterministic folds without depending on scikit-learn."""
    x = np.asarray(design_samples, dtype=np.float64)
    y = np.asarray(measures, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("design_samples must be two-dimensional")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("measures must have one row for each design sample")
    if not 2 <= n_folds <= x.shape[0]:
        raise ValueError("n_folds must be between two and the sample count")
    generator = rng if rng is not None else np.random.default_rng(0)
    order = generator.permutation(x.shape[0]) if shuffle else np.arange(x.shape[0])
    folds = np.empty(x.shape[0], dtype=np.int64)
    folds[order] = np.arange(x.shape[0]) % n_folds
    predictions = np.empty_like(y)
    for fold in range(n_folds):
        held_out = folds == fold
        model = model_factory().fit(x[~held_out], y[~held_out])
        predictions[held_out] = model.predict(x[held_out]).mean
    fitted = model_factory().fit(x, y)
    return CrossValidationResult(
        predictions=predictions,
        true_measures=y.copy(),
        fold_index=folds,
        metrics=regression_metrics(y, predictions, n_predictors=x.shape[1]),
        model=fitted,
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
    number_candidate_samples: int = 100_000,
    number_neighbor_evaluations: int = 3,
    rng: np.random.Generator | None = None,
) -> UncertaintyScoreSearchResult:
    """Find the predicted score where classification errors begin.

    Candidates are generated in the relaxed bounding box of the model's
    feasible training data, sorted by absolute predicted score, and checked
    using a binary search that also evaluates the neighbors of each checked candidate.
    """

    for name, value, allow_zero in (
        ("number_candidate_samples", number_candidate_samples, False),
        ("number_neighbor_evaluations", number_neighbor_evaluations, True),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < int(not allow_zero)
        ):
            qualifier = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer")
    use_performance = _use_performance(measure_choice)
    training = model.design_samples
    measure_train = model.measures
    if training is None or measure_train is None:
        raise ValueError("model must contain fitted training designs and measures")
    training_designs = np.asarray(training, dtype=float)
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
        sampling_function(sampling_box, number_candidate_samples, generator),
        dtype=float,
    )
    if (
        candidates.shape != (number_candidate_samples, training_designs.shape[1])
        or np.any(~np.isfinite(candidates))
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
    start = 0
    end = number_candidate_samples - 1
    records: list[UncertaintyValidationIteration] = []
    iteration = 1
    while True:
        middle = start + (end - start) // 2
        check = np.arange(
            middle - number_neighbor_evaluations,
            middle + number_neighbor_evaluations + 1,
            dtype=np.int64,
        )
        check = check[(check >= 0) & (check < number_candidate_samples)]
        evaluate_indices = check[np.isnan(evaluated_score[check])]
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
        is_error = predicted_label[check] != np.asarray(evaluated_label[check], dtype=bool)
        if np.any(is_error):
            start = middle
        else:
            end = middle
        if end - start <= 1:
            break
        iteration += 1

    return UncertaintyScoreSearchResult(
        float(abs(predicted_score[end])),
        sampling_box,
        candidates.copy(),
        predicted_deficit.copy(),
        predicted_score.copy(),
        predicted_label.copy(),
        evaluated_score.copy(),
        evaluated_label.copy(),
        tuple(records),
    )
