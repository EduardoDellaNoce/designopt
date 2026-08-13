"""Regression performance metrics used by surrogate validation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _weighted_median(values: FloatArray, weights: FloatArray) -> float:
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    cumulative = np.cumsum(weights[order])
    return float(ordered_values[np.searchsorted(cumulative, cumulative[-1] / 2, side="left")])


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """One value per output measure for common regression diagnostics."""

    mae: FloatArray
    mse: FloatArray
    rmse: FloatArray
    mape: FloatArray
    smape: FloatArray
    median_absolute_error: FloatArray
    mean_bias_error: FloatArray
    mean_absolute_deviation: FloatArray
    maximum_error: FloatArray
    msle: FloatArray
    rmsle: FloatArray
    r_squared: FloatArray
    adjusted_r_squared: FloatArray
    explained_variance: FloatArray
    standard_deviation_residuals: FloatArray


def regression_metrics(
    true_measures: FloatArray,
    predicted_measures: FloatArray,
    *,
    sample_weights: FloatArray | None = None,
    n_predictors: int = 0,
) -> RegressionMetrics:
    """Compute robust multi-output regression metrics.

    Weights are normalized to have a sum equal to the sample count.
    """
    truth = np.asarray(true_measures, dtype=np.float64)
    prediction = np.asarray(predicted_measures, dtype=np.float64)
    if truth.ndim == 1:
        truth = truth[:, None]
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[0] == 0:
        raise ValueError("true and predicted measures must be equal, nonempty matrices")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(prediction)):
        raise ValueError("measure arrays must be finite")
    n_samples = truth.shape[0]
    if sample_weights is None:
        weights = np.ones(n_samples)
    else:
        weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if weights.shape != (n_samples,) or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("sample_weights must be nonnegative with a positive entry")
        weights = weights * n_samples / np.sum(weights)
    weighted = weights[:, None]
    residual = truth - prediction
    absolute = np.abs(residual)
    mae = np.sum(weighted * absolute, axis=0) / n_samples
    mse = np.sum(weighted * residual**2, axis=0) / n_samples
    rmse = np.sqrt(mse)
    tolerance = np.spacing(np.maximum(np.max(np.abs(truth), axis=0), 1.0))
    denominator = np.maximum(np.abs(truth), tolerance)
    mape = np.sum(weighted * absolute / denominator, axis=0) * 100 / n_samples
    symmetric_denominator = np.maximum((np.abs(truth) + np.abs(prediction)) / 2, tolerance)
    smape = np.sum(weighted * absolute / symmetric_denominator, axis=0) * 100 / n_samples
    median_absolute = np.array(
        [_weighted_median(absolute[:, column], weights) for column in range(truth.shape[1])]
    )
    bias = np.sum(weighted * residual, axis=0) / n_samples
    mean_absolute_deviation = np.sum(weighted * np.abs(residual - bias), axis=0) / n_samples
    maximum = np.max(absolute, axis=0)
    invalid_log = np.any((truth < 0) | (prediction < 0), axis=0)
    msle = np.full(truth.shape[1], np.nan)
    valid_log = ~invalid_log
    msle[valid_log] = (
        np.sum(
            weighted * (np.log1p(truth[:, valid_log]) - np.log1p(prediction[:, valid_log])) ** 2,
            axis=0,
        )
        / n_samples
    )
    mean_truth = np.sum(weighted * truth, axis=0) / n_samples
    centered_truth = truth - mean_truth
    total = np.sum(weighted * centered_truth**2, axis=0)
    r_squared = np.full(truth.shape[1], np.nan)
    nonconstant = total > np.spacing(np.maximum(np.max(np.abs(truth), axis=0), 1.0))
    r_squared[nonconstant] = (
        1 - np.sum(weighted * residual[:, nonconstant] ** 2, axis=0) / total[nonconstant]
    )
    adjusted = np.full(truth.shape[1], np.nan)
    if n_samples > n_predictors + 1:
        adjusted = 1 - (1 - r_squared) * (n_samples - 1) / (n_samples - n_predictors - 1)
    centered_residual = residual - bias
    residual_variance = np.sum(weighted * centered_residual**2, axis=0) / n_samples
    true_variance = total / n_samples
    explained = np.full(truth.shape[1], np.nan)
    explained[nonconstant] = 1 - residual_variance[nonconstant] / true_variance[nonconstant]
    return RegressionMetrics(
        mae,
        mse,
        rmse,
        mape,
        smape,
        median_absolute,
        bias,
        mean_absolute_deviation,
        maximum,
        msle,
        np.sqrt(msle),
        r_squared,
        adjusted,
        explained,
        np.sqrt(residual_variance),
    )
