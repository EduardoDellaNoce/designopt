"""Compute regression errors and quality measures for each response output.

``regression_metrics`` compares observed responses with predictions and returns one value per
output for each metric. A residual is an observed response minus its prediction. Weighted
metrics use the positive observation weights, normalized to sum to one.

Supported numeric domain: finite double-precision data whose residuals and centered values are
also finite. Root mean squares use per-column scaling: each column is divided by its largest
absolute value before squaring, and the root is multiplied by that value afterward. The positive
weights are divided by their largest value before their sum is formed. The result is the
textbook value, and it stays valid for data near 1e-200 or 1e200 and for weights near 1e308.
RMSE, R-squared, explained variance, and the residual standard deviation use these scaled roots.
A residual, the maximum error, a centered residual, or a centered observation that is not finite
raises ValueError that names it. ``regression_metrics`` states the remaining limits, for
roots, weight normalization, and residual errors. ``regression_metrics`` states the remaining
limits, for example MSE = RMSE**2 can be +inf.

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
        Nonnegative observation weights with a positive finite sum. ``regression_metrics``
        passes the normalized weights, which sum to one.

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


def _weighted_root_mean_square(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Return ``sqrt(sum(weights * values**2))`` for each column, with per-column scaling.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_outputs)
        Observations, here residuals or centered values.
    weights : ndarray of shape (n_rows, 1)
        Normalized nonnegative weights with sum one.

    Returns
    -------
    ndarray of shape (n_outputs,)
        Nonnegative weighted root mean square of each column. A column of zeros gives zero.
        A column that contains an infinite value gives +inf.

    Notes
    -----
    Divide each column by its largest absolute value, the scale, before squaring. Multiply
    the root by the same scale afterward. In exact arithmetic the scale cancels, so the result
    is the textbook root mean square. In floating point, the scaled values lie in [-1, 1], so
    their squares cannot overflow. The largest scaled square is one, so the weighted sum is at
    least the weight of its row and does not underflow to zero. Without this scaling, the
    squares of residuals near 1e-200 underflow to zero, and the squares of residuals near
    1e200 overflow to +inf. This technique is the scaled 2-norm of ``hypot`` and of the BLAS
    routine ``nrm2``.
    """
    scale = np.max(np.abs(values), axis=0)
    scale[scale == 0] = 1.0
    root = scale * np.sqrt(np.sum(weights * (values / scale) ** 2, axis=0))
    root[np.isinf(scale)] = np.inf
    return root


def _require_representable(values: FloatArray, quantity: str) -> None:
    """Reject a residual quantity that overflowed the double-precision range.

    Parameters
    ----------
    values : ndarray
        Residuals, centered values, or maximum errors computed from finite inputs.
    quantity : str
        Name of the quantity in the error message.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If any entry is not finite. The message names ``quantity``.

    Notes
    -----
    The inputs are finite, so an infinite or NaN entry comes from an overflow beyond about
    1.8e308. A metric that used the entry would be inf or NaN instead of its true value. A
    named error replaces such metrics, because a NaN R-squared already means a constant target.
    """
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"the {quantity} is not representable in double precision; "
            "the data lie outside the numeric domain of the metrics"
        )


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

        No call-time inputs.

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
        Nonnegative finite weight per sample with at least one positive entry.
        Zero-weight rows are excluded before weighted arithmetic, scale
        estimates, and logarithmic-domain checks. Maximum error remains the
        unweighted maximum across all supplied rows. A common positive weight scale, also
        near 1e308, leaves every metric unchanged.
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
        output are zero, or for a huge relative error. MSE is ``RMSE**2``: it is +inf when
        RMSE exceeds ``sqrt(realmax)``, about 1.34e154, and it loses precision below about
        1.5e-154 and underflows to zero below about 1.6e-162. RMSE, R-squared, explained
        variance, and the residual standard deviation stay valid in these MSE cases, because
        they use the scaled roots. R-squared or explained variance is -inf when RMSE or the
        residual standard deviation, respectively, exceeds the observed root mean square by a
        factor above about 1.34e154.

    Raises
    ------
    ValueError
        If the inputs are invalid, or if a residual ``y - p``, the maximum error, a centered
        residual ``r - b``, or a centered observation ``y - y_mean`` is not finite. Such a
        value lies beyond the double-precision range, about 1.8e308, so the inputs are
        outside the supported numeric domain of this module. The message names that
        quantity. Also if the SMAPE denominator ``(abs(y) + abs(p))/2`` is not finite.

    Notes
    -----
    Let y be an observed response, p its prediction, and r = y - p the residual. Remove the
    zero-weight rows. Divide the positive observation weights by their largest value, and
    then by their sum, so that the weights w sum to one. Each sum below runs over these
    effective rows of one output.

    - MAE is ``sum(w*abs(r))``. RMSE is ``sqrt(sum(w*r**2))``, and MSE is ``RMSE**2``.
    - Mean bias error is ``b = sum(w*r)``. Positive bias means predictions are too low on average.
    - Mean absolute deviation is ``sum(w*abs(r - b))``. Residual standard deviation is
      ``s_r = sqrt(sum(w*(r - b)**2))``.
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
      the ratios are the same as for unnormalized sums. With the observed root mean square
      ``s_y = sqrt(SS_tot)``, the function evaluates the equal root-ratio forms
      ``1 - (RMSE/s_y)**2`` and ``1 - (s_r/s_y)**2``.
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

    The root mean squares RMSE, ``s_r``, and ``s_y`` divide each column by its largest
    absolute value before squaring and multiply the root by that value afterward. A positive
    scale does not change a root mean square or a ratio of two of them, so the result equals
    the textbook formula. Without the scaling, the squares of residuals near 1e-200 underflow
    to zero. A perfect fit of data near 1e-200 would then give R-squared 0/0 = NaN instead of
    one. The scaling also keeps the squares of residuals near 1e200 finite. The weights are
    divided by their largest value before their sum is formed, so very large weights keep a
    representable sum. Residuals and centered values that are not representable raise
    ``ValueError``.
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
    # Overflow and underflow below are either rejected by the named residual checks or are
    # documented limits, such as MSE = RMSE**2 = +inf.
    with np.errstate(all="ignore"):
        # Maximum error includes every row, including rows with zero observation weight.
        maximum = np.max(np.abs(truth - prediction), axis=0)
        positive = weights > 0.0
        truth = truth[positive]
        prediction = prediction[positive]
        n_samples = truth.shape[0]
        # Divide by the largest weight first, so the sum of very large weights stays finite.
        scaled_weights = weights[positive] / np.max(weights)
        normalized_weights = scaled_weights / np.sum(scaled_weights)
        w = normalized_weights[:, None]
        residual = truth - prediction
        _require_representable(residual, "residual y - p")
        _require_representable(maximum, "maximum error max(abs(y - p))")
        absolute = np.abs(residual)
        mae = np.sum(w * absolute, axis=0)
        rmse = _weighted_root_mean_square(residual, w)
        mse = rmse**2
        largest_truth = np.max(np.abs(truth), axis=0)
        largest_prediction = np.max(np.abs(prediction), axis=0)
        percentage_denominator = np.maximum(np.abs(truth), np.spacing(largest_truth))
        mape = 100 * np.sum(w * absolute / percentage_denominator, axis=0)
        symmetric_denominator = np.maximum(
            (np.abs(truth) + np.abs(prediction)) / 2,
            np.spacing(np.maximum(largest_truth, largest_prediction)),
        )
        # An infinite denominator would give a wrong finite SMAPE term (zero), not a signal.
        _require_representable(symmetric_denominator, "SMAPE denominator (abs(y) + abs(p))/2")
        smape = 100 * np.sum(w * absolute / symmetric_denominator, axis=0)
        median_absolute = np.array(
            [
                _weighted_median(absolute[:, column], normalized_weights)
                for column in range(truth.shape[1])
            ]
        )
        bias = np.sum(w * residual, axis=0)
        centered_residual = residual - bias
        _require_representable(centered_residual, "centered residual r - b")
        mean_absolute_deviation = np.sum(w * np.abs(centered_residual), axis=0)
        residual_deviation = _weighted_root_mean_square(centered_residual, w)
        invalid_log = np.any((truth < 0) | (prediction < 0), axis=0)
        valid_log = ~invalid_log
        log_residual = np.log1p(truth[:, valid_log]) - np.log1p(prediction[:, valid_log])
        msle = np.full(truth.shape[1], np.nan)
        msle[valid_log] = np.sum(w * log_residual**2, axis=0)
        truth_mean = np.sum(w * truth, axis=0)
        centered_truth = truth - truth_mean
        _require_representable(centered_truth, "centered observation y - y_mean")
        truth_root_mean_square = _weighted_root_mean_square(centered_truth, w)
        # Resolvable variation: the range exceeds one spacing at the largest magnitude.
        nonconstant = np.ptp(truth, axis=0) > np.spacing(largest_truth)
        r_squared = np.full(truth.shape[1], np.nan)
        r_squared[nonconstant] = 1 - (rmse[nonconstant] / truth_root_mean_square[nonconstant]) ** 2
        explained = np.full(truth.shape[1], np.nan)
        explained[nonconstant] = (
            1 - (residual_deviation[nonconstant] / truth_root_mean_square[nonconstant]) ** 2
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
        residual_deviation,
    )
