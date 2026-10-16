"""Test regression metric values, observation weights, predictor counts, and domain signals.

Hand calculations on small fixtures give the expected metric values.
Zero-weight observations must not affect weighted statistics or logarithmic-domain checks.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import warnings

import numpy as np
import pytest

from designopt.surrogate.metrics import regression_metrics


def test_unweighted_metrics_match_hand_calculation() -> None:
    """Observations 1..4 against the constant prediction 2 give residuals -1, 0, 1, 2."""
    result = regression_metrics([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0], n_predictors=1)
    # Bias 0.5; centered residuals -1.5, -0.5, 0.5, 1.5 give variance 1.25.
    # The observations have mean 2.5 and variance 1.25.
    expected = {
        "mae": 1.0,
        "mse": 1.5,
        "rmse": np.sqrt(1.5),
        "mape": 100 * (1 + 0 + 1 / 3 + 2 / 4) / 4,
        "smape": 100 * (1 / 1.5 + 0 + 1 / 2.5 + 2 / 3) / 4,
        "median_absolute_error": 1.0,
        "mean_bias_error": 0.5,
        "mean_absolute_deviation": 1.0,
        "maximum_error": 2.0,
        "msle": (np.log(2 / 3) ** 2 + np.log(4 / 3) ** 2 + np.log(5 / 3) ** 2) / 4,
        "r_squared": 1 - 1.5 / 1.25,
        "adjusted_r_squared": 1 - (1.5 / 1.25) * 3 / 2,
        "explained_variance": 0.0,
        "standard_deviation_residuals": np.sqrt(1.25),
    }
    for name, value in expected.items():
        np.testing.assert_allclose(getattr(result, name), [value], rtol=1e-14, atol=1e-14)


def test_weighted_metrics_match_hand_calculation() -> None:
    """Weights 1, 1, 2 normalize to 1/4, 1/4, 1/2 for residuals 0, 1, 2."""
    result = regression_metrics([0.0, 1.0, 2.0], [0.0, 0.0, 0.0], sample_weights=[1, 1, 2])
    # Bias 1.25; centered residuals -1.25, -0.25, 0.75 give variance 0.6875.
    # The prediction is zero, so the observations have the same variance.
    np.testing.assert_allclose(result.mae, [1.25], rtol=1e-14)
    np.testing.assert_allclose(result.mse, [2.25], rtol=1e-14)
    np.testing.assert_allclose(result.mean_bias_error, [1.25], rtol=1e-14)
    np.testing.assert_allclose(result.mean_absolute_deviation, [0.75], rtol=1e-14)
    np.testing.assert_allclose(result.standard_deviation_residuals, [np.sqrt(0.6875)], rtol=1e-14)
    np.testing.assert_allclose(result.r_squared, [1 - 2.25 / 0.6875], rtol=1e-14)
    np.testing.assert_allclose(result.explained_variance, [0.0], atol=1e-14)
    # The cumulative weight 2 of residuals 0 and 1 is half of 4, so the median is 1.5.
    np.testing.assert_allclose(result.median_absolute_error, [1.5], rtol=1e-14)


def test_zero_target_and_zero_mass_outlier_keep_manual_percentage_errors() -> None:
    """Errors zero and minus one give mean square 0.5 and symmetric percentage error 100/3."""
    result = regression_metrics([0.0, 1.0, 1e6], [0.0, 2.0, -1e6], sample_weights=[1, 1, 0])
    # The zero target contributes zero error. The second row contributes 100% absolute
    # percentage error and 200/3% symmetric percentage error. Average both effective rows.
    np.testing.assert_allclose(result.mse, [0.5], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.rmse, [np.sqrt(0.5)], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.mape, [50.0], rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(result.smape, [100.0 / 3.0], rtol=1e-12, atol=1e-11)
    assert np.isnan(result.adjusted_r_squared[0])


@pytest.mark.parametrize("outlier", [1e3, 1e6])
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


def test_constant_target_has_undefined_quality_metrics() -> None:
    """Equal observations give SS_tot = 0, so R-squared and explained variance are NaN."""
    # The weighted mean of five copies of 0.1 has a rounding error. The computed SS_tot is
    # then about 2e-34 instead of zero, and must not give a finite R-squared.
    result = regression_metrics(np.full(5, 0.1), [0.0, 0.1, 0.2, 0.1, 0.1])
    assert np.isnan(result.r_squared[0])
    assert np.isnan(result.explained_variance[0])
    np.testing.assert_allclose(result.mse, [0.004], rtol=1e-14)


def test_all_zero_targets_give_infinite_percentage_error() -> None:
    """MAPE divides a nonzero residual by a zero observation; the other metrics stay finite."""
    result = regression_metrics([0.0, 0.0], [1.0, 0.0])
    assert np.isposinf(result.mape[0])
    np.testing.assert_allclose(result.smape, [100.0], rtol=1e-14)
    np.testing.assert_allclose(result.mae, [0.5], rtol=1e-14)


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


def test_squared_error_outside_the_numeric_domain_raises() -> None:
    """Residuals 1e200 and 2e200 have squares beyond the double-precision range."""
    with pytest.raises(ValueError, match="mse"):
        regression_metrics([1e200, 2e200], [0.0, 0.0])


@pytest.mark.parametrize("weight_scale", [1e-3, 1.0, 1e3])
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
