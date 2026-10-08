"""Test regression metrics with extreme values, observation weights, and predictor counts.

Formula-based errors establish expected means, root moments, percentages, and weighted medians.
Zero-weight observations must not affect weighted statistics or logarithmic-domain checks.

A root moment is the square root of a weighted second moment.
pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import warnings

import numpy as np
import pytest

from designopt.surrogate.metrics import regression_metrics


def test_zero_target_and_zero_mass_outlier_keep_manual_percentage_errors() -> None:
    """Errors zero and minus one give mean square 0.5 and symmetric percentage error 100/3."""
    result = regression_metrics([0.0, 1.0, 1e200], [0.0, 2.0, -1e200], sample_weights=[1, 1, 0])
    # The zero target contributes zero error. The second row contributes 100% absolute
    # percentage error and 200/3% symmetric percentage error. Average both effective rows.
    np.testing.assert_allclose(result.mse, [0.5], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.rmse, [np.sqrt(0.5)], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.mape, [50.0], rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(result.smape, [100.0 / 3.0], rtol=1e-12, atol=1e-11)
    assert np.isnan(result.adjusted_r_squared[0])


@pytest.mark.parametrize("outlier", [1e20, 1e200])
def test_zero_mass_outlier_cannot_change_weighted_metrics(outlier: float) -> None:
    """The two effective observations have literal known errors."""
    result = regression_metrics([1.0, 2.0, outlier], [2.0, 2.0, 0.0], sample_weights=[1, 1, 0])
    np.testing.assert_allclose(result.mae, [0.5], rtol=2e-14)
    np.testing.assert_allclose(result.mse, [0.5], rtol=2e-14)
    np.testing.assert_allclose(result.rmse, [np.sqrt(0.5)], rtol=2e-14)
    np.testing.assert_allclose(result.mape, [50.0], rtol=2e-14)
    np.testing.assert_allclose(result.smape, [100.0 / 3.0], rtol=2e-14)
    np.testing.assert_allclose(result.median_absolute_error, [0.5], rtol=2e-14)
    np.testing.assert_allclose(result.mean_bias_error, [-0.5], rtol=2e-14)
    np.testing.assert_allclose(result.mean_absolute_deviation, [0.5], rtol=2e-14)
    np.testing.assert_allclose(result.standard_deviation_residuals, [0.5], rtol=2e-14)
    np.testing.assert_allclose(result.r_squared, [-1.0], atol=1e-12)
    np.testing.assert_allclose(result.explained_variance, [0.0], atol=1e-12)
    np.testing.assert_allclose(result.msle, [np.log(2.0 / 3.0) ** 2 / 2], rtol=2e-14)
    np.testing.assert_allclose(result.maximum_error, [outlier], rtol=2e-14)


def test_zero_mass_overflow_residual_is_excluded_before_arithmetic() -> None:
    """A zero-weight row with an unrepresentable residual leaves a perfect fit."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = regression_metrics(
            [1.0, 2.0, np.finfo(float).max],
            [1.0, 2.0, -np.finfo(float).max],
            sample_weights=[1, 1, 0],
        )
    assert not caught
    for metric in (
        result.mae,
        result.mse,
        result.rmse,
        result.mape,
        result.smape,
        result.mean_bias_error,
        result.mean_absolute_deviation,
        result.msle,
        result.rmsle,
        result.standard_deviation_residuals,
    ):
        np.testing.assert_allclose(metric, [0.0], atol=1e-12)
    np.testing.assert_allclose(result.r_squared, [1.0], atol=1e-12)
    np.testing.assert_allclose(result.explained_variance, [1.0], atol=1e-12)
    assert np.isposinf(result.maximum_error[0])


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_root_errors_preserve_extreme_finite_magnitudes(scale: float) -> None:
    """Root moments survive even if the squared metric is not representable.

    A root moment is the square root of a weighted second moment.
    """
    result = regression_metrics([scale, 2 * scale], [0.0, 0.0])
    np.testing.assert_allclose(result.rmse, [np.sqrt(2.5) * scale], rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(
        result.standard_deviation_residuals, [0.5 * scale], rtol=2e-14, atol=0.0
    )
    np.testing.assert_allclose(result.mae, [1.5 * scale], rtol=2e-14, atol=0.0)
    assert result.rmse[0] > 0.0


def test_extreme_common_sample_weight_scaling_preserves_errors() -> None:
    """Equal huge weights retain literal errors and ordinary weighted statistics.

    Normalized equal weights give equal observations. Their unscaled sum can
    overflow without changing mean or median errors and the coefficient of determination.
    """
    ordinary = regression_metrics([1.0, 2.0], [2.0, 2.0], sample_weights=[1.0, 1.0])
    result = regression_metrics([1.0, 2.0], [2.0, 2.0], sample_weights=[1e308, 1e308])
    np.testing.assert_allclose(result.mse, [0.5], rtol=2e-14)
    np.testing.assert_allclose(result.mape, [50.0], rtol=2e-14)
    np.testing.assert_allclose(result.mae, [0.5], atol=1e-12)
    np.testing.assert_allclose(result.r_squared, [-1.0], atol=1e-12)
    np.testing.assert_allclose(result.mae, ordinary.mae, atol=1e-12)
    np.testing.assert_allclose(
        result.median_absolute_error, ordinary.median_absolute_error, atol=1e-12
    )
    np.testing.assert_allclose(result.r_squared, ordinary.r_squared, atol=1e-12)


def test_adjusted_r_squared_requires_a_model_or_caller_count() -> None:
    """Ordinary R² remains available while the unknown adjusted metric is NaN."""
    unknown = regression_metrics([1, 2, 3, 4], [1, 2, 3, 3])
    known = regression_metrics([1, 2, 3, 4], [1, 2, 3, 3], n_predictors=1)
    np.testing.assert_allclose(unknown.r_squared, [0.8], atol=1e-12)
    assert np.isnan(unknown.adjusted_r_squared[0])
    np.testing.assert_allclose(known.adjusted_r_squared, [0.7], atol=1e-12)


def test_zero_mass_rows_do_not_supply_adjusted_sample_count() -> None:
    """Two effective rows remain insufficient for one predictor after append."""
    result = regression_metrics([1, 2, 100], [1, 2, 0], sample_weights=[1, 1, 0], n_predictors=1)
    np.testing.assert_allclose(result.r_squared, [1.0], atol=1e-12)
    assert np.isnan(result.adjusted_r_squared[0])


def test_logarithmic_domain_is_defined_by_effective_observations() -> None:
    """Verify a zero-weight negative row cannot invalidate mean squared logarithmic error for
    positive effective data.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = regression_metrics([1, 2, -10], [1, 2, -20], sample_weights=[1, 1, 0])
    assert not caught
    np.testing.assert_allclose(result.msle, [0.0], atol=1e-12)
    np.testing.assert_allclose(result.rmsle, [0.0], atol=1e-12)


def test_largest_finite_target_preserves_percentage_errors() -> None:
    """Finite maximum targets keep their formula-based 100 and 200 percent errors."""
    scale = np.finfo(float).max
    result = regression_metrics([scale, scale / 2], [0.0, 0.0])
    np.testing.assert_allclose(result.mape, [100.0], rtol=2e-14)
    np.testing.assert_allclose(result.smape, [200.0], rtol=2e-14)
    assert np.isfinite(result.rmse[0])


def test_constant_extreme_target_keeps_undefined_quality_metrics() -> None:
    """Roundoff in a weighted mean cannot make an identical target variable."""
    scale = np.finfo(float).max
    result = regression_metrics([scale, scale], [scale, scale])
    assert np.isnan(result.r_squared[0])
    assert np.isnan(result.explained_variance[0])


@pytest.mark.parametrize("weights", [[1e-300, 1.0], [1.0, 1e300]])
def test_opposite_extreme_observations_are_weighted_before_restoring_error(
    weights: list[float],
) -> None:
    """A mathematically oversized residual has finite weighted error moments."""
    with pytest.warns(RuntimeWarning, match="MSLE"):
        result = regression_metrics([1e308, 0.0], [-1e308, 0.0], sample_weights=weights)
    np.testing.assert_allclose(result.mae, [2e8], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.rmse, [2e158], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.mape, [2e-298], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.smape, [2e-298], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.mean_bias_error, [2e8], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.mean_absolute_deviation, [4e8], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.standard_deviation_residuals, [2e158], rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(result.r_squared, [-3.0], atol=1e-12)
    np.testing.assert_allclose(result.explained_variance, [-3.0], atol=1e-12)
    np.testing.assert_allclose(result.median_absolute_error, [0.0], rtol=0.0, atol=1e-12)
    assert np.isposinf(result.maximum_error[0])
    assert np.isposinf(result.mse[0])


def test_percentage_weighting_precedes_unrepresentable_ratio() -> None:
    """A tiny target and tiny weight leave a finite formula-based percentage error."""
    result = regression_metrics([1e-308, 0.0], [1e308, 0.0], sample_weights=[1e-310, 1.0])
    np.testing.assert_allclose(result.mape, [1e308], rtol=5e-14, atol=0.0)
    np.testing.assert_allclose(result.smape, [2e-308], rtol=5e-14, atol=0.0)


def test_unrepresentable_constant_bias_preserves_zero_centered_error() -> None:
    """A constant oversized residual has zero spread despite infinite bias."""
    with pytest.warns(RuntimeWarning, match="MSLE"):
        result = regression_metrics([1e308, 1e308], [-1e308, -1e308])
    assert np.isposinf(result.mean_bias_error[0])
    np.testing.assert_allclose(result.mean_absolute_deviation, [0.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result.standard_deviation_residuals, [0.0], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("scale, expected", [(1.0, -1.0), (1e-20, -2e40), (1e-100, -2e200)])
def test_quality_metrics_preserve_independent_target_variation(
    scale: float, expected: float
) -> None:
    """A low-mass extreme error retains finite quality against tiny target variance."""
    result = regression_metrics(
        [0.0, scale, 2 * scale],
        [1e308, scale, 2 * scale],
        sample_weights=[1e-308, 1e308, 1e308],
    )
    np.testing.assert_allclose(result.rmse, [np.sqrt(0.5)], rtol=5e-14, atol=0.0)
    np.testing.assert_allclose(result.r_squared, [expected], rtol=5e-14, atol=0.0)
    np.testing.assert_allclose(result.explained_variance, [expected], rtol=5e-14, atol=0.0)


def test_split_median_halves_oversized_error_before_restoration() -> None:
    """Verify the median of zero and twice 1e308 is the finite value 1e308."""
    with pytest.warns(RuntimeWarning, match="MSLE"):
        result = regression_metrics([1e308, 0.0], [-1e308, 0.0])
    np.testing.assert_allclose(result.median_absolute_error, [1e308], rtol=3e-14, atol=0.0)


def test_median_orders_oversized_and_finite_errors_by_mathematical_magnitude() -> None:
    """The middle error is 1.5e308 between zero and twice 1e308."""
    with pytest.warns(RuntimeWarning, match="MSLE"):
        result = regression_metrics([1e308, 1.5e308, 0.0], [-1e308, 0.0, 0.0])
    np.testing.assert_allclose(result.median_absolute_error, [1.5e308], rtol=3e-14, atol=0.0)


@pytest.mark.parametrize("weight_scale", [1e-200, 1.0, 1e200])
def test_weighted_median_preserves_ordinary_exact_split(weight_scale: float) -> None:
    """Errors zero, two and four with weights one, one, and two have median three."""
    result = regression_metrics(
        [0.0, 2.0, 4.0], [0.0, 0.0, 0.0], sample_weights=weight_scale * np.array([1, 1, 2])
    )
    np.testing.assert_allclose(result.median_absolute_error, [3.0], rtol=0.0, atol=1e-12)


def test_weighted_median_resolves_repeated_mass_half_boundary() -> None:
    """Equal repeated weight groups put the median midway between two and three."""
    result = regression_metrics(
        [0, 1, 2, 3, 4, 5], np.zeros(6), sample_weights=[1, 1, 0.9, 1, 1, 0.9]
    )
    np.testing.assert_allclose(result.median_absolute_error, [2.5], rtol=0.0, atol=1e-12)
