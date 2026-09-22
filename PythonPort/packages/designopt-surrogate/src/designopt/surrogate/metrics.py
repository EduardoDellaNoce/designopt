"""Regression performance metrics used by surrogate validation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord


def _weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Return the 50th weighted percentile after sorting finite values."""
    positive = weights > 0
    selected_values = values[positive]
    selected_weights = weights[positive]
    order = np.argsort(selected_values, kind="stable")
    ordered_values = selected_values[order]
    cumulative = np.cumsum(selected_weights[order])
    half = cumulative[-1] / 2
    index = int(np.searchsorted(cumulative, half, side="left"))
    tolerance = 8 * np.spacing(max(1.0, float(cumulative[-1])))
    if index < ordered_values.size - 1 and abs(cumulative[index] - half) <= tolerance:
        return float(np.mean(ordered_values[index : index + 2]))
    return float(ordered_values[index])


@dataclass(frozen=True, slots=True)
class RegressionMetrics(ImmutableArrayRecord):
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

    @property
    def mean_error(self) -> FloatArray:
        """Mean residual, identical to ``mean_bias_error`` by definition.

        Returns
        -------
        numpy.ndarray
            One signed mean residual per output measure.
        """

        return self.mean_bias_error


def regression_metrics(
    true_measures: FloatArray,
    predicted_measures: FloatArray,
    *,
    sample_weights: FloatArray | None = None,
    n_predictors: int = 0,
) -> RegressionMetrics:
    """Compute robust multi-output regression metrics.

    Parameters
    ----------
    true_measures, predicted_measures : array_like
        Equal finite arrays with shape ``(n_samples, n_outputs)``. Vectors are
        interpreted as a single output.
    sample_weights : array_like, optional
        Nonnegative finite weight per sample with at least one positive entry.
        Weights are rescaled to sum to ``n_samples``.
    n_predictors : int, default=0
        Nonnegative predictor count used for adjusted R-squared.

    Returns
    -------
    RegressionMetrics
        One value per output for each regression diagnostic. Logarithmic
        metrics are NaN for outputs containing negative values; constant-output
        R-squared quantities and unavailable adjusted R-squared are also NaN.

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
    if (
        isinstance(n_predictors, bool)
        or not isinstance(n_predictors, (int, np.integer))
        or n_predictors < 0
    ):
        raise ValueError("n_predictors must be a nonnegative integer")
    n_samples = truth.shape[0]
    if sample_weights is None:
        weights = np.ones(n_samples)
    else:
        weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if (
            weights.shape != (n_samples,)
            or np.any(~np.isfinite(weights))
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError("sample_weights must be finite and nonnegative with a positive entry")
        weights = weights / np.max(weights)
        weights = weights * (n_samples / np.sum(weights))
    weighted = weights[:, None]
    residual = truth - prediction
    absolute = np.abs(residual)
    mae = np.sum(weighted * absolute, axis=0) / n_samples
    mse = np.sum(weighted * residual**2, axis=0) / n_samples
    rmse = np.sqrt(mse)
    tolerance = np.spacing(np.max(np.abs(truth), axis=0))
    denominator = np.maximum(np.abs(truth), tolerance)
    mape = np.sum(weighted * absolute / denominator, axis=0) * 100 / n_samples
    symmetric_scale = np.max(np.vstack((np.abs(truth), np.abs(prediction))), axis=0)
    symmetric_tolerance = np.spacing(symmetric_scale)
    symmetric_denominator = np.maximum(
        (np.abs(truth) + np.abs(prediction)) / 2, symmetric_tolerance
    )
    smape = np.sum(weighted * absolute / symmetric_denominator, axis=0) * 100 / n_samples
    median_absolute = np.array(
        [_weighted_median(absolute[:, column], weights) for column in range(truth.shape[1])]
    )
    bias = np.sum(weighted * residual, axis=0) / n_samples
    mean_absolute_deviation = np.sum(weighted * np.abs(residual - bias), axis=0) / n_samples
    maximum = np.max(absolute, axis=0)
    invalid_log = np.any((truth < 0) | (prediction < 0), axis=0)
    if np.any(invalid_log):
        warnings.warn(
            "MSLE and RMSLE are NaN for outputs containing negative values",
            RuntimeWarning,
            stacklevel=2,
        )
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
    positive = weights > 0
    constant_tolerance = np.spacing(np.max(np.abs(truth[positive]), axis=0))
    nonconstant = np.max(np.abs(centered_truth[positive]), axis=0) > constant_tolerance
    r_squared = np.full(truth.shape[1], np.nan)
    scale = np.maximum(
        np.max(np.abs(residual[positive][:, nonconstant]), axis=0),
        np.max(np.abs(centered_truth[positive][:, nonconstant]), axis=0),
    )
    positive_weights = weights[positive, None]
    scaled_residual = residual[positive][:, nonconstant] / scale
    scaled_truth = centered_truth[positive][:, nonconstant] / scale
    r_squared[nonconstant] = 1 - np.sum(positive_weights * scaled_residual**2, axis=0) / np.sum(
        positive_weights * scaled_truth**2, axis=0
    )
    adjusted = np.full(truth.shape[1], np.nan)
    if n_samples > n_predictors + 1:
        adjusted = 1 - (1 - r_squared) * (n_samples - 1) / (n_samples - n_predictors - 1)
    centered_residual = residual - bias
    residual_variance = np.sum(weighted * centered_residual**2, axis=0) / n_samples
    explained = np.full(truth.shape[1], np.nan)
    variance_scale = np.maximum(
        np.max(np.abs(centered_residual[positive][:, nonconstant]), axis=0),
        np.max(np.abs(centered_truth[positive][:, nonconstant]), axis=0),
    )
    scaled_centered_residual = centered_residual[positive][:, nonconstant] / variance_scale
    scaled_centered_truth = centered_truth[positive][:, nonconstant] / variance_scale
    explained[nonconstant] = 1 - np.sum(
        positive_weights * scaled_centered_residual**2, axis=0
    ) / np.sum(positive_weights * scaled_centered_truth**2, axis=0)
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
