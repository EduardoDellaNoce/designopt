# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test regression metric values, observation weights, predictor counts, and domain signals.

Hand calculations on small fixtures give the expected metric values.
"""

import warnings

import numpy as np
import pytest

from designoptpy.surrogate import regression_metrics


def test_unweighted_metrics_match_hand_calculation() -> None:
    """Unweighted metrics match a hand calculation."""
    # Observations 1..4 against the constant prediction 2 give residuals -1, 0, 1, 2.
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
        "mean_error": 0.5,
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
    """Weighted metrics use normalized weights, weighted centering, and a weighted median."""
    # Weights 1, 1, 2 normalize to 1/4, 1/4, 1/2 for residuals 0, 1, 2.
    result = regression_metrics([0.0, 1.0, 2.0], [0.0, 0.0, 0.0], sample_weight=[1, 1, 2])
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
    """Zero targets and zero-weight outliers do not change the percentage errors."""
    result = regression_metrics([0.0, 1.0, 1e6], [0.0, 2.0, -1e6], sample_weight=[1, 1, 0])
    # The zero target contributes zero error. The second row contributes 100% absolute
    # percentage error and 200/3% symmetric percentage error. Average both effective rows.
    # The effective errors 0 and -1 give the mean square 0.5.
    np.testing.assert_allclose(result.mse, [0.5], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.rmse, [np.sqrt(0.5)], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.mape, [50.0], rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(result.smape, [100.0 / 3.0], rtol=1e-12, atol=1e-11)
    assert np.isnan(result.adjusted_r_squared[0])


@pytest.mark.parametrize("outlier", [1e3, 1e6])
def test_zero_mass_outlier_cannot_change_weighted_metrics(outlier: float) -> None:
    """Zero-weight outliers do not change weighted metrics but set the maximum error."""
    # The two effective observations have the known residuals -1 and 0.
    result = regression_metrics([1.0, 2.0, outlier], [2.0, 2.0, 0.0], sample_weight=[1, 1, 0])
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


def test_tiny_units_and_huge_zero_mass_outliers_keep_metric_quality() -> None:
    """Tiny response units and huge zero-weight outliers keep the statistical metrics."""
    scale = 1e-20
    tiny = regression_metrics(
        scale * np.array([1.0, 2.0, 3.0]),
        scale * np.array([2.0, 1.0, 3.0]),
    )
    np.testing.assert_allclose(tiny.mape, [50.0], rtol=1e-14)
    np.testing.assert_allclose(tiny.smape, [400.0 / 9.0], rtol=1e-14)
    np.testing.assert_allclose(tiny.r_squared, [0.0], atol=1e-12)
    zero_weight_outlier = regression_metrics(
        np.array([1e-20, 2e-20, 1e150]),
        np.array([1e-20, 2e-20, 0.0]),
        sample_weight=np.array([1.0, 1.0, 0.0]),
    )
    np.testing.assert_allclose(zero_weight_outlier.r_squared, [1.0])
    np.testing.assert_allclose(zero_weight_outlier.explained_variance, [1.0])


def test_adjusted_r_squared_requires_a_model_or_caller_count() -> None:
    """Adjusted R-squared is NaN unless the caller gives a predictor count."""
    unknown = regression_metrics([1, 2, 3, 4], [1, 2, 3, 3])
    known = regression_metrics([1, 2, 3, 4], [1, 2, 3, 3], n_predictors=1)
    np.testing.assert_allclose(unknown.r_squared, [0.8], atol=1e-12)
    assert np.isnan(unknown.adjusted_r_squared[0])
    np.testing.assert_allclose(known.adjusted_r_squared, [0.7], atol=1e-12)


def test_zero_mass_rows_do_not_supply_adjusted_sample_count() -> None:
    """Zero-weight rows do not raise the sample count for adjusted R-squared."""
    # Two effective rows are insufficient for one predictor.
    result = regression_metrics([1, 2, 100], [1, 2, 0], sample_weight=[1, 1, 0], n_predictors=1)
    np.testing.assert_allclose(result.r_squared, [1.0], atol=1e-12)
    assert np.isnan(result.adjusted_r_squared[0])


def test_constant_target_has_undefined_quality_metrics() -> None:
    """A constant target gives NaN R-squared and explained variance despite roundoff."""
    # The weighted mean of five copies of 0.1 has a rounding error. The computed SS_tot is
    # then about 2e-34 instead of zero, and must not give a finite R-squared.
    result = regression_metrics(np.full(5, 0.1), [0.0, 0.1, 0.2, 0.1, 0.1])
    assert np.isnan(result.r_squared[0])
    assert np.isnan(result.explained_variance[0])
    np.testing.assert_allclose(result.mse, [0.004], rtol=1e-14)


def test_all_zero_targets_give_infinite_percentage_error() -> None:
    """All-zero targets give an infinite mean absolute percentage error; others stay finite."""
    result = regression_metrics([0.0, 0.0], [1.0, 0.0])
    assert np.isposinf(result.mape[0])
    np.testing.assert_allclose(result.smape, [100.0], rtol=1e-14)
    np.testing.assert_allclose(result.mae, [0.5], rtol=1e-14)


def test_logarithmic_domain_is_defined_by_effective_observations() -> None:
    """A zero-weight negative row does not invalidate logarithmic metrics or warn."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = regression_metrics([1, 2, -10], [1, 2, -20], sample_weight=[1, 1, 0])
    assert not caught
    np.testing.assert_allclose(result.msle, [0.0], atol=1e-12)
    np.testing.assert_allclose(result.rmsle, [0.0], atol=1e-12)


def test_negative_output_warns_and_makes_only_its_logarithmic_metric_unavailable() -> None:
    """A negative output warns and makes only its own logarithmic metric unavailable."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        negative = regression_metrics(
            np.array([[-1.0, 1.0], [1.0, 2.0]]),
            np.array([[0.0, 1.0], [1.0, 3.0]]),
        )
    assert any(issubclass(item.category, RuntimeWarning) for item in caught)
    assert np.isnan(negative.msle[0])
    assert np.isfinite(negative.msle[1])


def test_extreme_data_and_weight_scales_keep_the_unscaled_metrics() -> None:
    """Data near 1e200 with weights 1e308 keep the metrics of the unscaled reference."""
    scale = 1e200
    truth = np.array([1.0, 3.0])
    prediction = np.array([1.5, 2.5])
    reference = regression_metrics(truth, prediction)
    scaled = regression_metrics(
        scale * truth, scale * prediction, sample_weight=np.array([1e308, 1e308])
    )
    # Scaled root mean squares and weights divided by their maximum keep these finite.
    for name in ("rmse", "mae", "standard_deviation_residuals", "median_absolute_error"):
        np.testing.assert_allclose(
            getattr(scaled, name) / scale, getattr(reference, name), rtol=1e-14
        )
    for name in ("r_squared", "explained_variance", "mape", "smape"):
        np.testing.assert_allclose(getattr(scaled, name), getattr(reference, name), rtol=1e-14)
    # Only the mean squared error, the square of a residual scale near 1e200, overflows.
    assert np.isposinf(scaled.mse[0])


def test_unrepresentable_residual_raises_a_named_error() -> None:
    """A residual beyond the float range raises a named error."""
    # Observations 1e308 and -1e308 against their negatives give residuals of 2e308.
    with pytest.raises(ValueError, match="residual y - p"):
        regression_metrics([1e308, -1e308], [-1e308, 1e308])


@pytest.mark.parametrize(
    "options,parameter",
    [({"n_predictors": 0.5}, "n_predictors"), ({"sample_weight": np.zeros(2)}, "sample_weight")],
)
def test_invalid_predictor_count_or_zero_weight_mass_is_rejected(
    options: dict[str, float | np.ndarray], parameter: str
) -> None:
    """Fractional predictor counts and all-zero weights are rejected."""
    with pytest.raises(ValueError, match=parameter):
        regression_metrics([1.0, 2.0], [1.0, 2.0], **options)  # type: ignore[arg-type]


@pytest.mark.parametrize("weight_scale", [1e-3, 1.0, 1e3])
def test_weighted_median_preserves_ordinary_exact_split(weight_scale: float) -> None:
    """Common weight scaling keeps the exact-half weighted-median interpolation."""
    # Errors 0, 2, 4 with weights 1, 1, 2 split the mass in half between 2 and 4.
    result = regression_metrics(
        [0.0, 2.0, 4.0], [0.0, 0.0, 0.0], sample_weight=weight_scale * np.array([1, 1, 2])
    )
    np.testing.assert_allclose(result.median_absolute_error, [3.0], rtol=0.0, atol=1e-12)


def test_zero_weight_middle_error_is_not_the_weighted_median() -> None:
    """A zero-weight residual does not become the weighted median."""
    # Errors 0 and 100 carry equal mass, so the median is 50, not the zero-weight 1.
    result = regression_metrics(
        [0.0, 1.0, 100.0], [0.0, 0.0, 0.0], sample_weight=np.array([1.0, 0.0, 1.0])
    )
    np.testing.assert_allclose(result.median_absolute_error, [50.0], rtol=0.0, atol=1e-12)


def test_weighted_median_resolves_repeated_mass_half_boundary() -> None:
    """Repeated fractional masses keep the half-mass weighted-median split."""
    # Errors 0..2 and 3..5 each carry the mass 2.9, so the median is midway at 2.5.
    result = regression_metrics(
        [0, 1, 2, 3, 4, 5], np.zeros(6), sample_weight=[1, 1, 0.9, 1, 1, 0.9]
    )
    np.testing.assert_allclose(result.median_absolute_error, [2.5], rtol=0.0, atol=1e-12)
