# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Regression error and quality metrics, one value per response output.

:func:`regression_metrics` compares observed responses ``y`` with their predictions ``p`` and
returns a :class:`RegressionMetrics` record. The residual is ``r = y - p``.

Weights. Rows with zero weight are removed; the remaining rows are the effective rows. The
positive weights are divided by their largest value and then by their sum, so the weights
``w`` sum to one and every weighted sum is a weighted mean. A common positive weight factor
does not change any metric. The division by the largest weight first keeps the sum of very
large weights finite.

Centering. The variances subtract the weighted mean before squaring. The equivalent form
``sum(w*y**2) - y_mean**2`` subtracts two nearly equal numbers when the mean is large
compared with the spread, and loses digits (cancellation). Centering keeps ordinary accuracy
for responses with a large offset.

Scaled root mean squares. The root mean squares divide each column by its largest absolute
value before squaring and multiply the root by that value afterward. This is the scaled
2-norm of ``hypot`` and of the BLAS routine ``nrm2``. A positive scale does not change a
root mean square or a ratio of two of them, so the result equals the textbook formula. The
scaled values lie in [-1, 1], so their squares cannot overflow, and the largest square is
one, so the sum does not underflow. Without the scaling, the squares of residuals near
1e-200 underflow to zero: a perfect fit of such data would give R-squared 0/0 = NaN instead
of one. The squares of residuals near 1e200 would overflow to +inf.

Constant observations. When all effective observations of an output are equal, the total
sum of squares is zero. The ratios of R-squared and explained variance are then 0/0 or x/0,
so both are undefined. This is a mathematical case, not a range failure. The same holds when
the range of the observations is at most one floating-point spacing at their largest
magnitude: the rounding error of the weighted mean is then as large as the variation, so the
total sum of squares has no correct digits.

Numeric domain. The supported data are finite double-precision values whose residuals and
centered values are also finite. With the scaled roots, data near 1e-200 or 1e200 and weights
near 1e308 give the textbook values. A residual quantity that overflows the double-precision
range (about 1.8e308) would make a metric inf or NaN instead of its true value, so the
function raises an error that names the quantity. A NaN R-squared already means constant
observations, so it cannot also signal an overflow.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array


def _weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Return the weighted median of one column of values.

    Parameters
    ----------
    values : ndarray of shape (n_rows,)
        Finite values.
    weights : ndarray of shape (n_rows,)
        Nonnegative weights with a positive finite sum.

    Returns
    -------
    float
        The first ordered value whose cumulative weight reaches half the total weight. If
        that cumulative weight equals half within rounding tolerance, the average of this
        value and the next ordered value.

    Notes
    -----
    A cumulative weight of exactly half means that every number between the two adjacent
    values splits the weight equally. The midpoint is then the median, as for an even count.
    Rounding in the cumulative sum can move an exact half by a few units in the last place,
    so the tolerance is eight floating-point spacings at the total weight.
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
    """Return ``sqrt(sum(weights * values**2))`` of each column, with per-column scaling.

    The module docstring explains the scaling.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_outputs)
        Residuals or centered values.
    weights : ndarray of shape (n_rows, 1)
        Nonnegative weights that sum to one.

    Returns
    -------
    ndarray of shape (n_outputs,)
        Nonnegative root mean square of each column. A column of zeros gives zero. A column
        with an infinite value gives +inf.
    """
    scale = np.max(np.abs(values), axis=0)
    scale[scale == 0] = 1.0
    root = scale * np.sqrt(np.sum(weights * (values / scale) ** 2, axis=0))
    root[np.isinf(scale)] = np.inf
    return root


def _require_representable(values: FloatArray, quantity: str) -> None:
    """Raise a ValueError that names ``quantity`` if any entry of ``values`` is not finite."""
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"the {quantity} is not representable in double precision; "
            "the data lie outside the numeric domain of the metrics"
        )


@dataclass(frozen=True, slots=True, eq=False)
class RegressionMetrics(ImmutableArrayRecord):
    """Regression metrics of each output, from :func:`regression_metrics`.

    Each attribute is a read-only ndarray of shape ``(n_outputs,)``. In the formulas, ``r`` is
    the residual ``y - p``, ``w`` are the normalized weights, and the sums run over the
    effective rows (see the module docstring). The total sum of squares is
    ``SS_tot = sum(w*(y - y_mean)**2)`` with ``y_mean = sum(w*y)``, and ``s_y = sqrt(SS_tot)``
    is the observed root mean square.

    Attributes
    ----------
    mae : ndarray
        Mean absolute error (MAE), ``sum(w*abs(r))``.
    mse : ndarray
        Mean squared error (MSE), ``rmse**2``. It is +inf when RMSE exceeds
        ``sqrt(realmax)``, about 1.34e154. It loses precision below about 1.5e-154 and
        underflows to zero below about 1.6e-162. RMSE, R-squared, explained variance, and
        the residual standard deviation stay valid in these cases, because they use scaled
        roots.
    rmse : ndarray
        Root mean squared error (RMSE), ``sqrt(sum(w*r**2))``, a scaled root.
    mape : ndarray
        Mean absolute percentage error (MAPE) in percent,
        ``100*sum(w*abs(r)/max(abs(y), t_y))``. The floor ``t_y`` is the floating-point
        spacing at the largest effective ``abs(y)``; it prevents zero denominators. MAPE near
        zero observations can still be very large. If all effective observations are zero,
        ``t_y`` is the smallest positive double (about 4.9e-324), and MAPE is +inf for any
        residual of ordinary size. A huge relative error also gives +inf. scikit-learn uses
        the fixed floor 2.2e-16 instead.
    smape : ndarray
        Symmetric mean absolute percentage error (SMAPE) in percent,
        ``100*sum(w*abs(r)/max((abs(y) + abs(p))/2, t_s))``, in [0, 200]. The floor ``t_s`` is
        the spacing at the largest effective ``abs(y)`` or ``abs(p)``.
    median_absolute_error : ndarray
        Weighted median of ``abs(r)``: the first ordered value whose cumulative weight reaches
        half. At an exact half, within rounding tolerance, the average of the two adjacent
        values.
    mean_bias_error : ndarray
        Mean bias ``b = sum(w*r)``. A positive bias means that the predictions are too low on
        average.
    mean_absolute_deviation : ndarray
        Mean absolute deviation of the residuals, ``sum(w*abs(r - b))``.
    maximum_error : ndarray
        ``max(abs(r))`` over all supplied rows, also the rows with zero weight.
    msle : ndarray
        Mean squared logarithmic error (MSLE), ``sum(w*(log(1 + y) - log(1 + p))**2)`` with
        natural logarithms. The logarithms reduce the influence of large absolute
        differences. NaN, with a ``RuntimeWarning``, for an output with a negative effective
        observation or prediction. scikit-learn raises an error instead.
    rmsle : ndarray
        Root mean squared logarithmic error (RMSLE), ``sqrt(msle)``.
    r_squared : ndarray
        Coefficient of determination, ``1 - SS_res/SS_tot`` with ``SS_res = sum(w*r**2)``,
        evaluated as ``1 - (rmse/s_y)**2``. NaN for an output without resolvable observed
        variation (see the module docstring); scikit-learn reports 1.0 for a perfect constant
        fit and 0.0 otherwise. -inf when RMSE exceeds ``s_y`` by a factor above about 1.34e154.
    adjusted_r_squared : ndarray
        ``1 - (1 - r_squared)*(n - 1)/(n - k - 1)``, with ``n`` effective rows and
        ``k = n_predictors``. NaN when ``k`` is unknown or ``n <= k + 1``.
    explained_variance : ndarray
        ``1 - sum(w*(r - b)**2)/SS_tot``, evaluated as ``1 - (s_r/s_y)**2``. Unlike
        ``r_squared``, it ignores a constant prediction bias ``b``. NaN as
        ``r_squared``. -inf when ``s_r`` exceeds ``s_y`` by a factor above about 1.34e154.
    standard_deviation_residuals : ndarray
        Residual standard deviation ``s_r = sqrt(sum(w*(r - b)**2))``, a scaled root.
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
        """Mean residual, the same array as ``mean_bias_error``."""

        return self.mean_bias_error


def regression_metrics(
    true_measures: FloatArray,
    predicted_measures: FloatArray,
    *,
    sample_weight: FloatArray | None = None,
    n_predictors: int | None = None,
) -> RegressionMetrics:
    """Compute regression metrics of each output.

    Parameters
    ----------
    true_measures, predicted_measures : array_like of shape (n_samples, n_outputs)
        Finite observed responses and their predictions, with equal shapes and at least one
        row. A vector is one output.
    sample_weight : array_like of shape (n_samples,) or None, default=None
        Nonnegative finite weight of each row, with a positive entry. Rows with zero weight
        enter only ``maximum_error``. None gives equal weights.
    n_predictors : int or None, default=None
        Nonnegative predictor count of the model, for adjusted R-squared. None leaves
        adjusted R-squared NaN.

    Returns
    -------
    RegressionMetrics
        One value per output for each metric. The record states each formula and when a
        value is NaN or infinite.

    Warns
    -----
    RuntimeWarning
        If an output has a negative effective observation or prediction, so its MSLE and
        RMSLE are NaN.

    Raises
    ------
    ValueError
        If the shapes differ or have no row, a value is not finite, ``n_predictors`` is not
        a nonnegative integer, or the weights are not aligned, finite, and nonnegative with a
        positive entry. If a residual ``y - p``, the maximum error, a centered residual
        ``r - b``, a centered observation ``y - y_mean``, or the SMAPE denominator
        ``(abs(y) + abs(p))/2`` is not finite: the data lie outside the numeric domain (see
        the module docstring). The message names the quantity.

    Examples
    --------
    >>> import numpy as np
    >>> metrics = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    >>> metrics.mae.tolist(), metrics.maximum_error.tolist(), metrics.mean_bias_error.tolist()
    ([0.3333333333333333], [1.0], [-0.3333333333333333])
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
