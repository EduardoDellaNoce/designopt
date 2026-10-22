"""Compute regression errors and quality measures for each response output.

``regression_metrics`` compares observed responses with predictions and returns one value per
output for each metric. A residual is an observed response minus its prediction. Weighted
metrics use the positive observation weights, normalized to sum to one.

Supported numeric domain: ordinary engineering magnitudes in double precision, for example
1e-6 to 1e6 in the units of each response. The formulas use their plain form, such as
R-squared = 1 - SS_res/SS_tot. They square responses and residuals, so magnitudes beyond about
1e154, or response variation below about 1e-154, leave the double-precision range. A metric that
is then not finite raises ValueError that names it. Mean absolute percentage error (MAPE) is the
only exception: it can be +inf, as ``regression_metrics`` states.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array


def _weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Return the weighted median of one column of values.

    Parameters
    ----------
    values : ndarray of shape (n_rows,)
        Finite values, here the absolute residuals of one output.
    weights : ndarray of shape (n_rows,)
        Positive observation weights. They need not sum to one.

    Returns
    -------
    float
        The first ordered value whose cumulative weight reaches half the total weight. If that
        cumulative weight equals half within rounding tolerance, the average of this value and
        the next ordered value.

    Notes
    -----
    When the cumulative weight stops exactly at half, every number between the two adjacent
    values splits the weight equally. The midpoint is then the median, as for an ordinary median
    of an even count. Rounding in the cumulative sum can move an exact half by a few units in the
    last place, so the tolerance is eight floating-point spacings at the total weight.
    """
    order = np.argsort(values)
    ordered = values[order]
    cumulative = np.cumsum(weights[order])
    half = cumulative[-1] / 2
    tolerance = 8 * np.spacing(cumulative[-1])
    index = int(np.searchsorted(cumulative, half - tolerance, side="left"))
    if index < ordered.size - 1 and abs(cumulative[index] - half) <= tolerance:
        return float((ordered[index] + ordered[index + 1]) / 2)
    return float(ordered[index])


@dataclass(frozen=True, slots=True, eq=False)
class RegressionMetrics(ImmutableArrayRecord):
    """One value per output measure for common regression diagnostics.

    Every field is an ndarray of shape ``(n_outputs,)``. :func:`regression_metrics`
    defines each formula, its numeric domain, and when a value is NaN.

    MAE means mean absolute error; MSE means mean squared error; RMSE is its square root.
    MAPE means mean absolute percentage error; SMAPE means symmetric mean absolute
    percentage error. Both use percentage units, with the denominator conventions in
    regression_metrics.
    MSLE means mean squared logarithmic error, using natural logarithms of one plus each response.
    RMSLE is its square root.
    R-squared compares residual squared error with observed response variation; its
    adjusted form accounts for the predictor count.
    Mean bias is the signed average residual. Explained variance compares residual
    variance with observed response variance. Variance measures average squared
    deviation from a mean; it describes spread rather than a constant prediction bias.
    """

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

        Notes
        -----
        A residual is an observed response minus its prediction. Positive bias means
        predictions are too low on average.
        """

        return self.mean_bias_error


def regression_metrics(
    true_measures: FloatArray,
    predicted_measures: FloatArray,
    *,
    sample_weight: FloatArray | None = None,
    n_predictors: int | None = None,
) -> RegressionMetrics:
    """Compute multi-output regression metrics.

    Parameters
    ----------
    true_measures, predicted_measures : array_like
        Equal finite arrays with shape ``(n_samples, n_outputs)``. Vectors are
        interpreted as a single output.
    sample_weight : array_like, optional
        Nonnegative finite weight per sample with at least one positive entry and a finite sum.
        Zero-weight rows are excluded before weighted arithmetic, scale
        estimates, and logarithmic-domain checks. Maximum error remains the
        unweighted maximum across all supplied rows.
    n_predictors : int or None, default=None
        Model- or caller-supplied nonnegative predictor count for adjusted
        R-squared. Unknown counts leave adjusted R-squared unavailable (NaN).
        Its sample count is the number of positive-weight observations.

    Returns
    -------
    RegressionMetrics
        One value per output for each regression diagnostic. Logarithmic metrics are NaN, with a
        ``RuntimeWarning``, for outputs with negative positive-weight observations or
        predictions. R-squared and explained variance are NaN for an output without resolvable
        observed variation. Adjusted R-squared is NaN when the predictor count is unknown or too
        large for the sample count. MAPE can be +inf when all effective observations of an
        output are zero.

    Raises
    ------
    ValueError
        If the inputs are invalid, or if a metric other than MAPE, or a denominator that it
        uses, is not finite. This means that the inputs are outside the supported numeric domain
        of this module. The message names that metric.

    Notes
    -----
    Let y be an observed response, p its prediction, and r = y - p the residual. Remove the
    zero-weight rows, and normalize the positive observation weights w to sum to one. Each sum
    below runs over these effective rows of one output.

    - MAE is ``sum(w*abs(r))``. MSE is ``sum(w*r**2)``, and RMSE is ``sqrt(MSE)``.
    - Mean bias error is ``b = sum(w*r)``. Positive bias means predictions are too low on average.
    - Mean absolute deviation is ``sum(w*abs(r - b))``. Residual standard deviation is
      ``sqrt(sum(w*(r - b)**2))``.
    - Maximum error is ``max(abs(r))`` over all supplied rows, including zero-weight rows.
    - MAPE is ``100*sum(w*abs(r)/max(abs(y), t_y))``. The floor t_y is the floating-point
      spacing at the largest effective ``abs(y)``. The floor prevents zero denominators. MAPE
      near zero observations can still be very large. If all effective observations are zero,
      t_y is the smallest positive double (about 4.9e-324). MAPE then overflows to +inf for any
      residual of ordinary size. scikit-learn instead uses the fixed floor 2.2e-16.
    - SMAPE is ``100*sum(w*abs(r)/max((abs(y) + abs(p))/2, t_s))``. The floor t_s is the
      spacing at the largest effective ``abs(y)`` or ``abs(p)``. Because ``abs(r)`` is at most
      ``abs(y) + abs(p)``, SMAPE is between zero and 200.
    - MSLE is ``sum(w*(log(1 + y) - log(1 + p))**2)``, and RMSLE is its square root. These
      natural logarithms reduce the influence of large absolute response differences. A negative
      effective observation or prediction makes this output NaN, with a warning.
      scikit-learn raises an error instead.
    - R-squared is ``1 - SS_res/SS_tot``, with ``SS_res = sum(w*r**2)`` and
      ``SS_tot = sum(w*(y - y_mean)**2)``, where ``y_mean = sum(w*y)``. Explained variance is
      ``1 - sum(w*(r - b)**2)/SS_tot``. Normalized weights make these sums weighted averages;
      the ratios are the same as for unnormalized sums.
    - Adjusted R-squared is ``1 - (1 - R-squared)*(n - 1)/(n - k - 1)``, with n effective
      observations and k = ``n_predictors``. It requires a known k and ``n > k + 1``.
    - The median absolute error is the weighted median of ``abs(r)``. It orders the absolute
      residuals and finds half their cumulative positive weight. If a cumulative boundary equals
      half within rounding tolerance, it averages the two adjacent residuals.

    SS_tot = 0 is a mathematical case, not a range failure. It occurs when all effective
    observations of an output are equal. Then the ratios in R-squared and explained variance
    have a zero denominator. Their numerators can be zero (0/0) or positive (x/0), so both
    ratios are undefined. Both are NaN when the range of the effective observations is at most
    one floating-point spacing at their largest magnitude. This includes SS_tot = 0. At one
    spacing, the rounding error of ``y_mean`` is as large as the variation itself, so SS_tot
    has no correct digits.
    scikit-learn instead reports 1.0 for a perfect constant fit and 0.0 otherwise.

    The variances subtract the weighted mean before squaring (centering). The equivalent form
    ``sum(w*y**2) - y_mean**2`` subtracts two nearly equal numbers when the mean is large
    compared with the spread, and loses digits (cancellation). Centering keeps ordinary
    accuracy for responses with a large offset.
    """
    truth = as_float_array(true_measures, name="true_measures")
    prediction = as_float_array(predicted_measures, name="predicted_measures")
    if truth.ndim == 1:
        truth = truth[:, None]
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[0] == 0:
        raise ValueError("true and predicted measures must be equal, nonempty matrices")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(prediction)):
        raise ValueError("measure arrays must be finite")
    if n_predictors is not None and (
        isinstance(n_predictors, bool)
        or not isinstance(n_predictors, (int, np.integer))
        or n_predictors < 0
    ):
        raise ValueError("n_predictors must be a nonnegative integer")
    n_samples = truth.shape[0]
    if sample_weight is None:
        weights = np.ones(n_samples)
    else:
        weights = as_float_array(sample_weight, name="sample_weight").reshape(-1)
        if (
            weights.shape != (n_samples,)
            or np.any(~np.isfinite(weights))
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError("sample_weight must be finite and nonnegative with a positive entry")
        with np.errstate(over="ignore"):
            if not np.isfinite(np.sum(weights)):
                raise ValueError("sample_weight must have a finite sum")
    # Outside the numeric domain, these formulas can overflow or underflow.
    # The finiteness check after this block names the affected metric.
    with np.errstate(all="ignore"):
        # Maximum error includes every row, including rows with zero observation weight.
        maximum = np.max(np.abs(truth - prediction), axis=0)
        positive = weights > 0.0
        truth = truth[positive]
        prediction = prediction[positive]
        weights = weights[positive]
        n_samples = truth.shape[0]
        w = (weights / np.sum(weights))[:, None]
        residual = truth - prediction
        absolute = np.abs(residual)
        mae = np.sum(w * absolute, axis=0)
        mse = np.sum(w * residual**2, axis=0)
        largest_truth = np.max(np.abs(truth), axis=0)
        largest_prediction = np.max(np.abs(prediction), axis=0)
        percentage_denominator = np.maximum(np.abs(truth), np.spacing(largest_truth))
        mape = 100 * np.sum(w * absolute / percentage_denominator, axis=0)
        symmetric_denominator = np.maximum(
            (np.abs(truth) + np.abs(prediction)) / 2,
            np.spacing(np.maximum(largest_truth, largest_prediction)),
        )
        smape = 100 * np.sum(w * absolute / symmetric_denominator, axis=0)
        median_absolute = np.array(
            [_weighted_median(absolute[:, column], weights) for column in range(truth.shape[1])]
        )
        bias = np.sum(w * residual, axis=0)
        centered_residual = residual - bias
        mean_absolute_deviation = np.sum(w * np.abs(centered_residual), axis=0)
        residual_variance = np.sum(w * centered_residual**2, axis=0)
        invalid_log = np.any((truth < 0) | (prediction < 0), axis=0)
        valid_log = ~invalid_log
        log_residual = np.log1p(truth[:, valid_log]) - np.log1p(prediction[:, valid_log])
        msle = np.full(truth.shape[1], np.nan)
        msle[valid_log] = np.sum(w * log_residual**2, axis=0)
        truth_mean = np.sum(w * truth, axis=0)
        truth_variance = np.sum(w * (truth - truth_mean) ** 2, axis=0)
        # Resolvable variation: the range exceeds one spacing at the largest magnitude.
        nonconstant = np.ptp(truth, axis=0) > np.spacing(largest_truth)
        r_squared = np.full(truth.shape[1], np.nan)
        r_squared[nonconstant] = 1 - mse[nonconstant] / truth_variance[nonconstant]
        explained = np.full(truth.shape[1], np.nan)
        explained[nonconstant] = 1 - residual_variance[nonconstant] / truth_variance[nonconstant]
    # Each entry is a metric, or a quantity that a metric divides by.
    # A finite metric with an infinite denominator would be a wrong value, not a signal.
    required_finite = {
        "maximum_error": maximum,
        "mae": mae,
        "mse": mse,
        "smape denominator (abs(y) + abs(p))/2": symmetric_denominator,
        "median_absolute_error": median_absolute,
        "mean_bias_error": bias,
        "mean_absolute_deviation": mean_absolute_deviation,
        "standard_deviation_residuals": residual_variance,
        "msle": msle[valid_log],
        "r_squared denominator SS_tot": truth_variance,
        "r_squared": r_squared[nonconstant],
        "explained_variance": explained[nonconstant],
    }
    for name, values in required_finite.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{name} is not finite; the inputs are outside the supported numeric domain"
            )
    if np.any(invalid_log):
        warnings.warn(
            "MSLE and RMSLE are NaN for outputs containing negative values",
            RuntimeWarning,
            stacklevel=2,
        )
    adjusted = np.full(truth.shape[1], np.nan)
    if n_predictors is not None and n_samples > n_predictors + 1:
        adjusted = 1 - (1 - r_squared) * (n_samples - 1) / (n_samples - n_predictors - 1)
    return RegressionMetrics(
        mae,
        mse,
        np.sqrt(mse),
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
