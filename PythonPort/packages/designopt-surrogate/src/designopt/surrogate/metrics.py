"""Compute regression errors and quality measures for each response output.

Use normalized positive observation weights for weighted statistics.
Calculate root moments separately so they can remain finite when squared metrics overflow.

A residual is an observed response minus its prediction. A root moment is the square
root of a weighted second moment.
Overflow occurs when a computed magnitude exceeds the largest value its numeric storage
can represent.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array


def _weighted_median(
    values: FloatArray, weights: FloatArray, factors: FloatArray | float = 1.0
) -> float:
    """Order finite difference parts and restore only the selected median.

    The weighted median splits cumulative positive weight in half after ordering the
    values.
    Separating values from scale factors postpones restoration of possibly oversized
    differences.
    """
    positive = weights > 0
    selected_values = values[positive]
    selected_factors = np.broadcast_to(factors, values.shape)[positive]
    selected_weights = weights[positive]
    selected_weights /= np.max(selected_weights)
    fraction, exponent = np.frexp(np.abs(selected_values))
    fraction, factor_shift = np.frexp(fraction * selected_factors)
    exponent += factor_shift
    signs = np.sign(selected_values)
    order = np.lexsort((fraction * signs, exponent * signs, signs))
    ordered_values = selected_values[order]
    ordered_factors = selected_factors[order]
    cumulative = np.cumsum(selected_weights[order])
    half = cumulative[-1] / 2
    tolerance = 8 * np.spacing(max(1.0, float(cumulative[-1])))
    index = int(np.searchsorted(cumulative, half - tolerance, side="left"))
    if index < ordered_values.size - 1 and abs(cumulative[index] - half) <= tolerance:
        with np.errstate(over="ignore"):
            return float(
                (ordered_values[index] / 2) * ordered_factors[index]
                + (ordered_values[index + 1] / 2) * ordered_factors[index + 1]
            )
    with np.errstate(over="ignore"):
        return float(ordered_values[index] * ordered_factors[index])


def _difference_parts(left: FloatArray, right: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Represent a difference with finite values and separate scale factors before weighting.

    The result separates a difference into a finite value and its scale factor.
    When direct subtraction overflows, subtracting half-values retains the difference
    with a factor of two.
    """
    with np.errstate(over="ignore"):
        difference = left - right
    overflow = np.isinf(difference)
    factors = np.where(overflow, 2.0, 1.0)
    difference[overflow] = left[overflow] / 2 - right[overflow] / 2
    return difference, factors


def _weighted_location(
    values: FloatArray, root_weights: FloatArray, factors: FloatArray | float = 1.0
) -> FloatArray:
    """Return one signed weighted average per response column.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_outputs)
        Finite values for observations with positive weight.
    root_weights : ndarray of shape (n_rows,)
        Square roots of normalized observation weights. Their squares sum to one.
    factors : float or ndarray, optional
        Scale factors broadcastable to ``values``. Restore these after weighting.

    Returns
    -------
    ndarray of shape (n_outputs,)
        Weighted averages. An unrepresentable mathematical result can be infinite.

    Notes
    -----
    Weight each finite value before restoring its scale factor.
    Divide partial terms by their largest magnitude before summing them.
    This postpones overflow until the result requires that magnitude.
    A constant column keeps its original value, avoiding weight-normalization roundoff.
    """
    terms = (values * root_weights[:, None]) * root_weights[:, None]
    scale = np.max(np.abs(terms), axis=0)
    divisor = np.where(scale > 0.0, scale, 1.0)
    with np.errstate(over="ignore"):
        result: FloatArray = np.sum((terms / divisor) * factors, axis=0) * scale
    expanded_factors = np.broadcast_to(factors, values.shape)
    constant = np.all(values == values[0], axis=0) & np.all(
        expanded_factors == expanded_factors[0], axis=0
    )
    with np.errstate(over="ignore"):
        result[constant] = values[0, constant] * expanded_factors[0, constant]
    return result


def _root_moment_parts(
    values: FloatArray, root_weights: FloatArray, factors: FloatArray | float = 1.0
) -> tuple[FloatArray, NDArray[np.int32]]:
    """Return independently scaled binary root-moment representations.

    A root moment is the square root of a weighted second moment.
    Separating fractions and powers of two avoids forming oversized squares before
    reducing each column.
    """
    value_fraction, value_exponent = np.frexp(np.abs(values))
    weight_fraction, weight_exponent = np.frexp(root_weights[:, None])
    factor_fraction, factor_exponent = np.frexp(factors)
    fractions = value_fraction * weight_fraction * factor_fraction
    exponents = value_exponent + weight_exponent + factor_exponent
    exponents = np.where(fractions > 0, exponents, -4096)
    largest_exponent: NDArray[np.int32] = np.max(exponents, axis=0)
    normalized: FloatArray = np.hypot.reduce(
        np.ldexp(fractions, exponents - largest_exponent), axis=0
    )
    return normalized, largest_exponent


def _root_mean_square(
    values: FloatArray, root_weights: FloatArray, factors: FloatArray | float = 1.0
) -> FloatArray:
    """Compute root second moments without unscaled products or squares.

    A root second moment is the square root of the weighted average of squared values.
    Independent column scaling avoids forming unrepresentable intermediate squares.
    """
    normalized, exponent = _root_moment_parts(values, root_weights, factors)
    with np.errstate(over="ignore"):
        result: FloatArray = np.ldexp(normalized, exponent)
    return result


def _root_moment_ratio(
    numerator: FloatArray,
    denominator: FloatArray,
    root_weights: FloatArray,
    numerator_factors: FloatArray,
    denominator_factors: FloatArray,
) -> FloatArray:
    """Divide independent root moments without imposing common data units.

    Each root moment is the square root of a weighted second moment.
    Separate binary scales preserve their ratio even when the individual restored
    moments would overflow.
    """
    numerator_norm, numerator_exponent = _root_moment_parts(
        numerator, root_weights, numerator_factors
    )
    denominator_norm, denominator_exponent = _root_moment_parts(
        denominator, root_weights, denominator_factors
    )
    numerator_fraction, numerator_shift = np.frexp(numerator_norm)
    denominator_fraction, denominator_shift = np.frexp(denominator_norm)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result: FloatArray = np.ldexp(
            numerator_fraction / denominator_fraction,
            numerator_exponent + numerator_shift - denominator_exponent - denominator_shift,
        )
    return result


def _scale_tolerance(scale: FloatArray) -> FloatArray:
    """Return one local rounding scale for each finite nonnegative magnitude.

    Parameters
    ----------
    scale : ndarray
        Finite nonnegative magnitudes used by the metric calculations.

    Returns
    -------
    ndarray
        Distances to neighboring representable values, with the input shape.

    Notes
    -----
    Local spacing measures the resolution of floating-point storage at each magnitude.
    The largest finite value has no finite upper neighbor.
    Use its lower neighbor to retain a finite rounding scale.
    """
    with np.errstate(over="ignore"):
        tolerance = np.spacing(scale)
    return np.where(np.isfinite(tolerance), tolerance, scale - np.nextafter(scale, 0.0))


@dataclass(frozen=True, slots=True, eq=False)
class RegressionMetrics(ImmutableArrayRecord):
    """One value per output measure for common regression diagnostics.

    MAE means mean absolute error; MSE means mean squared error; RMSE is its
    independently calculated square root.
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
    sample_weights: FloatArray | None = None,
    n_predictors: int | None = None,
) -> RegressionMetrics:
    """Compute robust multi-output regression metrics.

    Parameters
    ----------
    true_measures, predicted_measures : array_like
        Equal finite arrays with shape ``(n_samples, n_outputs)``. Vectors are
        interpreted as a single output.
    sample_weights : array_like, optional
        Nonnegative finite weight per sample with at least one positive entry.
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
        One value per output for each regression diagnostic. Logarithmic
        metrics are NaN for outputs with negative positive-weight observations.
        Constant-output R-squared quantities and unavailable adjusted
        R-squared are also NaN.

    All weighted averages use normalized positive weights. Root metrics are
    computed independently of squared metrics, so root mean squared error (RMSE) and residual
    standard
    deviation remain finite when their squared counterparts exceed float64.
    Opposite-sign differences use finite representations before weighting;
    unweighted maximum error may be infinite.

    Notes
    -----
    Let y be an observed response, p its prediction, and r = y - p.
    For each output, normalize positive observation weights w to sum to one.
    Mean absolute percentage error (MAPE) is ``100*sum(w*abs(r)/max(abs(y), t_y))``.
    The floor t_y is local floating-point spacing at the largest effective absolute observation.
    Symmetric mean absolute percentage error (SMAPE) is
    ``100*sum(w*abs(r)/max((abs(y)+abs(p))/2, t_s))``.
    The floor t_s uses the largest effective absolute observation or prediction.
    At the largest finite magnitude, use spacing to its lower neighbor.
    These floors prevent zero denominators. MAPE near zero can still be very large or infinite.
    SMAPE uses the mean of the two absolute magnitudes; its percentage range is zero to 200.

    Mean squared logarithmic error (MSLE) uses residuals ``log(1+y) - log(1+p)``.
    These natural logarithms reduce the influence of large absolute response differences.
    Negative effective observations or predictions make this output unavailable.
    The weighted median orders absolute residuals and finds half their cumulative positive weight.
    If a cumulative boundary equals half within rounding tolerance, average its two adjacent
    residuals.
    Otherwise, use the residual at the first cumulative boundary reaching half.

    Form residuals only after selecting effective positive-weight observations.
    Normalize their weights and use scaled binary representations for extreme
    magnitudes. Adjusted R-squared additionally requires a known predictor count and
    enough effective observations.

    Residuals are observed responses minus predictions. R-squared compares residual
    squared error with observed response variation.
    Adjusted R-squared also accounts for the predictor count. Explained variance
    compares residual and observed variances.
    A root moment is the square root of a weighted second moment. Float64 stores each
    floating-point value in 64 bits.
    Binary scaling separates a fraction from its power-of-two scale, avoiding oversized
    intermediate squares.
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
    if sample_weights is None:
        weights = np.ones(n_samples)
    else:
        weights = as_float_array(sample_weights, name="sample_weights").reshape(-1)
        if (
            weights.shape != (n_samples,)
            or np.any(~np.isfinite(weights))
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError("sample_weights must be finite and nonnegative with a positive entry")
    # Maximum error includes every row, including rows with zero observation weight.
    with np.errstate(over="ignore"):
        maximum = np.max(np.abs(truth - prediction), axis=0)
    positive = weights > 0.0
    truth = truth[positive]
    prediction = prediction[positive]
    weights = weights[positive]
    n_samples = truth.shape[0]
    root_weights = np.sqrt(weights)
    root_weights /= np.hypot.reduce(root_weights)
    residual, residual_factors = _difference_parts(truth, prediction)
    absolute = np.abs(residual)
    mae = _weighted_location(absolute, root_weights, residual_factors)
    rmse = _root_mean_square(residual, root_weights, residual_factors)
    with np.errstate(over="ignore", under="ignore"):
        mse = rmse**2
    tolerance = _scale_tolerance(np.max(np.abs(truth), axis=0))
    denominator = np.maximum(np.abs(truth), tolerance)
    with np.errstate(over="ignore"):
        percentage = absolute / denominator
    finite_percentage = np.isfinite(percentage)
    finite_terms = np.where(finite_percentage, percentage, 0.0)
    mape = _weighted_location(finite_terms, root_weights, residual_factors)
    if not np.all(finite_percentage):
        weighted_numerator = (absolute * root_weights[:, None]) * root_weights[:, None]
        with np.errstate(over="ignore"):
            overflow_terms = (
                np.where(finite_percentage, 0.0, weighted_numerator / denominator)
                * residual_factors
            )
            mape += np.sum(overflow_terms, axis=0)
    mape *= 100
    symmetric_scale = np.max(np.vstack((np.abs(truth), np.abs(prediction))), axis=0)
    symmetric_tolerance = _scale_tolerance(symmetric_scale)
    symmetric_denominator = np.maximum(
        np.abs(truth) / 2 + np.abs(prediction) / 2, symmetric_tolerance
    )
    smape = (
        _weighted_location(absolute / symmetric_denominator, root_weights, residual_factors) * 100
    )
    median_absolute = np.array(
        [
            _weighted_median(absolute[:, column], weights, residual_factors[:, column])
            for column in range(truth.shape[1])
        ]
    )
    bias = _weighted_location(residual, root_weights, residual_factors)
    finite_bias = np.where(np.isfinite(bias), bias, 0.0)
    centered_residual, centered_factors = _difference_parts(
        residual, np.broadcast_to(finite_bias, residual.shape) / residual_factors
    )
    centered_factors *= residual_factors
    oversized_bias = ~np.isfinite(bias)
    if np.any(oversized_bias):
        common_factors = np.max(residual_factors[:, oversized_bias], axis=0)
        normalized_residual = residual[:, oversized_bias] * (
            residual_factors[:, oversized_bias] / common_factors
        )
        normalized_bias = _weighted_location(normalized_residual, root_weights)
        centered_residual[:, oversized_bias], normalized_factors = _difference_parts(
            normalized_residual, np.broadcast_to(normalized_bias, normalized_residual.shape)
        )
        centered_factors[:, oversized_bias] = normalized_factors * common_factors
    mean_absolute_deviation = _weighted_location(
        np.abs(centered_residual), root_weights, centered_factors
    )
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
        _root_mean_square(
            np.log1p(truth[:, valid_log]) - np.log1p(prediction[:, valid_log]), root_weights
        )
        ** 2
    )
    mean_truth = _weighted_location(truth, root_weights)
    centered_truth, truth_factors = _difference_parts(
        truth, np.broadcast_to(mean_truth, truth.shape)
    )
    constant_tolerance = _scale_tolerance(np.max(np.abs(truth), axis=0))
    with np.errstate(over="ignore"):
        nonconstant = np.max(truth, axis=0) - np.min(truth, axis=0) > constant_tolerance
    r_squared = np.full(truth.shape[1], np.nan)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r_squared[nonconstant] = (
            1
            - _root_moment_ratio(
                residual[:, nonconstant],
                centered_truth[:, nonconstant],
                root_weights,
                residual_factors[:, nonconstant],
                truth_factors[:, nonconstant],
            )
            ** 2
        )
    adjusted = np.full(truth.shape[1], np.nan)
    if n_predictors is not None and n_samples > n_predictors + 1:
        adjusted = 1 - (1 - r_squared) * (n_samples - 1) / (n_samples - n_predictors - 1)
    standard_deviation = _root_mean_square(centered_residual, root_weights, centered_factors)
    explained = np.full(truth.shape[1], np.nan)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        explained[nonconstant] = (
            1
            - _root_moment_ratio(
                centered_residual[:, nonconstant],
                centered_truth[:, nonconstant],
                root_weights,
                centered_factors[:, nonconstant],
                truth_factors[:, nonconstant],
            )
            ** 2
        )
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
        standard_deviation,
    )
