"""Deterministic cross-validation for fast-forward models.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core import deficit_to_label_score, measure_to_deficit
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
