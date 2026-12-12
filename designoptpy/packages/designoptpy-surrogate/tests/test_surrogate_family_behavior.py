# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test fit, update, and prediction of the built-in surrogate families.

The families are linear, polynomial, nonlinear, cascade network, and scikit-learn estimator.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Literal, Never, Self

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult, check_grad
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from designoptpy.surrogate import (
    CascadeForwardSurrogate,
    FitMetadataPolicy,
    GaussianProcessSurrogate,
    LinearSurrogate,
    NonlinearSurrogate,
    PolynomialSurrogate,
    SklearnRegressorSurrogate,
    ensemble_tree_surrogate,
    kernel_surrogate,
    neural_network_surrogate,
    predict_measures,
    regression_tree_surrogate,
    stepwise_linear_surrogate,
    svm_regression_surrogate,
)
from designoptpy.surrogate.model_protocols import SurrogateModel
from designoptpy.surrogate.polynomial_models import polynomial_exponents, polynomial_features


def linear_model() -> LinearSurrogate:
    """Create the native least-squares affine model."""
    return LinearSurrogate()


def affine_polynomial() -> PolynomialSurrogate:
    """Create a degree-one polynomial, which spans the same affine responses."""
    return PolynomialSurrogate(degree=1)


AFFINE_FAMILIES = [
    pytest.param(linear_model, id="linear"),
    pytest.param(affine_polynomial, id="polynomial"),
]


def test_linear_multioutput_fit_and_update_recover_affine_responses() -> None:
    """Fit and update keep two exactly affine responses exact."""
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.column_stack((1 + 2 * x[:, 0] - x[:, 1], x[:, 0] + 3 * x[:, 1]))
    # Both responses lie in the affine span, so least squares leaves only rounding error.
    model = LinearSurrogate().fit(x[:3], y[:3]).update(x[3:], y[3:])
    assert_allclose(model.predict(x).mean, y, atol=1e-12)


def test_linear_fit_without_intercept_recovers_a_proportional_response() -> None:
    """A linear fit without an intercept keeps the slope of a proportional response."""
    # The response 3x lies in the span of a model without an intercept.
    strict = LinearSurrogate(include_intercept=False).fit(
        np.array([[-2.0], [-1.0], [1.0], [2.0]]),
        np.array([-6.0, -3.0, 3.0, 6.0]),
    )
    assert_allclose(strict.predict([[-0.5], [4.0]]).mean[:, 0], [-1.5, 12.0])


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_fit_excludes_nonfinite_rows(factory: Callable[[], SurrogateModel]) -> None:
    """Fit excludes nonfinite paired rows and fits the finite rows of 1 + 2x."""
    model = factory().fit(
        np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
        np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_update_appends_only_finite_new_rows(factory: Callable[[], SurrogateModel]) -> None:
    """Update appends only finite new pairs and keeps prior rows and output widths."""
    model = factory().fit(np.array([[0.0], [1.0]]), np.array([[1.0, 3.0], [3.0, 5.0]]))
    model.update(
        np.array([[2.0], [np.nan], [3.0]]),
        np.array([[5.0, 7.0], [8.0, 9.0], [np.inf, 10.0]]),
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], atol=1e-12)
    assert_allclose(model.measures, [[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]], atol=1e-12)


type BuiltInSurrogate = (
    LinearSurrogate
    | PolynomialSurrogate
    | NonlinearSurrogate
    | CascadeForwardSurrogate
    | GaussianProcessSurrogate
    | SklearnRegressorSurrogate
)

BUILT_IN_FAMILIES = [
    pytest.param(linear_model, id="linear"),
    pytest.param(affine_polynomial, id="polynomial"),
    pytest.param(NonlinearSurrogate, id="nonlinear"),
    pytest.param(
        lambda: CascadeForwardSurrogate(hidden_layer_sizes=(2,), maximum_iterations=20, rng=0),
        id="cascade",
    ),
    pytest.param(
        lambda: GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None),
        id="gaussian-process",
    ),
    pytest.param(lambda: SklearnRegressorSurrogate(LinearRegression()), id="sklearn"),
]


@pytest.mark.parametrize("factory", BUILT_IN_FAMILIES)
def test_update_requires_a_finite_new_observation(factory: Callable[[], SurrogateModel]) -> None:
    """Update raises when the new batch has no finite observation."""
    x = np.array([[0.0], [1.0], [2.0]])
    model = factory().fit(x, np.column_stack((1 + 2 * x[:, 0], 3 + 2 * x[:, 0])))
    with pytest.raises(ValueError, match="finite"):
        model.update(np.array([[np.nan]]), np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("factory", BUILT_IN_FAMILIES)
def test_fit_and_update_report_original_training_row_indices(
    factory: Callable[[], BuiltInSurrogate],
) -> None:
    """Fit and update report the original indices of kept rows and the dropped-row count."""
    model = factory()
    assert model.accepted_rows is None
    assert model.discarded_rows is None
    # Row 3 has a NaN design and row 4 an infinite response, so rows 0 to 2 remain.
    model.fit(
        np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
        np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
    )
    assert model.accepted_rows is not None
    assert model.accepted_rows.tolist() == [0, 1, 2]
    assert model.discarded_rows == 2
    new_designs = np.array([[np.nan], [2.0], [3.0]])
    new_measures = np.array([8.0, 5.0, np.inf])
    # Combined rows [0, 1, 2, NaN, 2, 3]: rows 3 and 5 drop, so [0, 1, 2, 4] remain.
    # Indices of the filtered new rows would give [0, 1, 2, 3] instead.
    model.update(new_designs, new_measures)
    assert model.accepted_rows is not None
    assert model.accepted_rows.tolist() == [0, 1, 2, 4]
    assert model.discarded_rows == 2
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0], [2.0]], rtol=0.0, atol=0.0)
    # A fresh model indexes only the rows passed to its update.
    fresh = factory().update(new_designs, new_measures)
    assert fresh.accepted_rows is not None
    assert fresh.accepted_rows.tolist() == [1]
    assert fresh.discarded_rows == 2


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
@pytest.mark.parametrize(
    "designs,measures,token",
    [
        pytest.param([[2.0, 2.0], [3.0, 3.0]], [[5.0, 6.0]], "matching rows", id="rows"),
        pytest.param([[2.0, 2.0, 2.0]], [[5.0, 6.0]], "dimensions", id="design-width"),
        pytest.param([[2.0, 2.0]], [[5.0]], "dimensions", id="output-width"),
    ],
)
def test_update_rejects_mismatched_rows_and_widths(
    factory: Callable[[], SurrogateModel],
    designs: list[list[float]],
    measures: list[list[float]],
    token: str,
) -> None:
    """Update rejects mismatched row counts, design widths, and output widths."""
    fitted = factory().fit(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )
    with pytest.raises(ValueError, match=token):
        fitted.update(np.array(designs), np.array(measures))


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_update_before_and_after_fit_preserves_linear_predictions(
    factory: Callable[[], SurrogateModel],
) -> None:
    """A first update fits the model, and a later update keeps the response 1 + 2x."""
    model = factory()
    model.update(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([5.0]))
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


@pytest.mark.parametrize("matrix", [False, True])
def test_linear_sample_weight_forms_give_the_known_weighted_fit(matrix: bool) -> None:
    """Vector weights and a diagonal weight matrix give the same known weighted fit."""
    weights = np.array([1.0, 1.0, 2.0])
    model = LinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]),
        np.array([[0.0], [1.0], [4.0]]),
        sample_weight=np.diag(weights) if matrix else weights,
    )
    # The weighted linear fit has intercept -4/11 and slope 23/11.
    assert_allclose(model.predict([[0.5], [1.5]]).mean, [[15.0 / 22.0], [61.0 / 22.0]], atol=1e-12)


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param(np.ones(2), id="short"),
        pytest.param(np.array([1.0, np.nan, 1.0]), id="nan-vector-on-discarded-row"),
        pytest.param(np.diag([1.0, np.nan, 1.0]), id="nan-matrix-on-discarded-row"),
    ],
)
def test_linear_rejects_invalid_sample_weights(weights: np.ndarray) -> None:
    """Weights are validated before invalid observation rows are removed."""
    with pytest.raises(ValueError, match="sample_weight"):
        LinearSurrogate().fit(
            np.array([[0.0], [np.nan], [1.0]]),
            np.array([[0.0], [2.0], [1.0]]),
            sample_weight=weights,
        )


def test_linear_rejects_a_matrix_weight_with_a_negative_direction() -> None:
    """A matrix weight with a materially negative direction fails the semidefinite check."""
    # The eigenvalue -5e-13 exceeds the n * eps rank tolerance, so it counts as negative.
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearSurrogate().fit(
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[0.0], [1.0], [4.0]]),
            sample_weight=np.diag([1.0, -5e-13, 1.0]),
        )


def test_linear_matrix_weight_fits_the_symmetric_part_of_a_roundoff_asymmetry() -> None:
    """A matrix weight with roundoff asymmetry gives the fit of its symmetric part."""
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[0.0], [1.0], [4.0]])
    weights = np.eye(3)
    # r.T @ W @ r equals the quadratic form of (W + W.T) / 2 for every real residual r.
    weights[0, 1] = 3e-13
    weighted = LinearSurrogate().fit(x, y, sample_weight=weights)
    unweighted = LinearSurrogate().fit(x, y)
    assert_allclose(weighted.predict(x).mean, unweighted.predict(x).mean, atol=1e-10)


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_positive_matrix_weight_scale_preserves_affine_predictions(scale: float) -> None:
    """A positive scale of a matrix weight does not change the affine predictions."""
    x = np.array([[0.0], [1.0], [2.0]])
    # A positive scale multiplies the whole objective, so the minimizer stays the same.
    model = LinearSurrogate().fit(x, 1.25 + 2 * x, sample_weight=scale * np.eye(3))
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.25]], atol=1e-12)


@pytest.mark.parametrize("matrix", [False, True])
def test_weighted_update_keeps_raw_observations_and_weights_associated(matrix: bool) -> None:
    """A filtered update row does not shift the weight of the next observation."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    # Removing the NaN row leaves weights 1, 1, and 2 for the designs 0, 1, and 2.
    weights = np.array([1.0, 1.0, 0.0, 2.0])
    model.update(
        np.array([[np.nan], [2.0]]),
        np.array([[9.0], [4.0]]),
        sample_weight=np.diag(weights) if matrix else weights,
    )
    # The retained weighted linear fit has intercept -4/11 and slope 23/11.
    assert_allclose(
        model.predict(np.array([[0.5], [1.5]])).mean,
        [[15.0 / 22.0], [61.0 / 22.0]],
        atol=1e-12,
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], atol=1e-12)
    assert_allclose(model.measures, [[0.0], [1.0], [4.0]], atol=1e-12)


def test_linear_update_forwards_combined_sample_weights() -> None:
    """Update weights for the combined observations can exclude an appended outlier."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([100.0]), sample_weight=np.array([1.0, 1.0, 0.0]))
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


def test_invalid_weighted_update_preserves_the_prior_linear_predictions() -> None:
    """A rejected weighted update leaves the prior linear fit unchanged."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    with pytest.raises(ValueError, match="sample_weight"):
        model.update(np.array([[2.0]]), np.array([[5.0]]), sample_weight=np.array([1.0, -1.0, 1.0]))
    assert_allclose(model.predict(np.array([[0.5], [1.5]])).mean, [[2.0], [4.0]], atol=1e-12)


def test_linear_pending_intercept_change_survives_a_failed_refit() -> None:
    """A pending intercept change does not alter predictions after a failed refit."""
    x = np.array([[0.0], [0.5], [1.0]])
    linear = LinearSurrogate().fit(x, x + 1)
    baseline = linear.predict(x).mean.copy()
    linear.include_intercept = False
    with pytest.raises(ValueError):
        linear.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(linear.predict(x).mean, baseline, atol=1e-12)


def test_polynomial_recovers_quadratic() -> None:
    """A degree-two polynomial recovers a sampled quadratic exactly."""
    x = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    y = 2 * x**2 - 3 * x + 4
    # Five distinct samples determine the three coefficients of the quadratic basis.
    model = PolynomialSurrogate(2).fit(x, y)
    assert_allclose(model.predict(x).mean, y, atol=1e-12)


def test_polynomial_rejects_invalid_degree_unfitted_queries_and_empty_data() -> None:
    """Invalid degrees, unfitted queries, and fits without finite data raise errors."""
    with pytest.raises(TypeError, match="nonnegative integer"):
        PolynomialSurrogate(1.5)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not been fitted"):
        PolynomialSurrogate().predict(np.array([[0.0]]))
    with pytest.raises(ValueError, match="no finite training"):
        PolynomialSurrogate(1).fit(np.array([[np.nan], [np.inf]]), np.array([1.0, 2.0]))


def test_polynomial_selection_returns_the_requested_response() -> None:
    """Polynomial output selection returns the requested response column."""
    polynomial = PolynomialSurrogate(2).fit(
        np.array([[-1.0], [0.0], [1.0]]),
        np.column_stack((np.array([1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]))),
    )
    selected = predict_measures(polynomial, np.array([[0.5]]), 1)
    assert_allclose(selected.mean, [[0.5]], atol=1e-12)


def test_high_dimension_linear_model_predicts_an_affine_coordinate_response() -> None:
    """A 600-coordinate affine fit keeps the effect of the first and last coordinates."""
    designs = np.zeros((3, 600))
    designs[1, 0] = 1.0
    designs[2, -1] = 1.0
    model = PolynomialSurrogate(degree=1).fit(designs, np.array([1.0, 3.0, 4.0]))
    # Only the first and last coordinates vary, so the query response is determined.
    query = np.zeros((1, 600))
    query[0, 0] = 2.0
    query[0, -1] = 3.0
    assert_allclose(model.predict(query).mean, [[14.0]], atol=1e-10)


def test_polynomial_model_applies_its_term_budget_before_fitting() -> None:
    """Polynomial fit rejects a basis larger than its term budget."""
    # Degree 3 in 20 coordinates gives comb(23, 3) = 1771 terms, above the budget.
    model = PolynomialSurrogate(degree=3, maximum_terms=1_000)
    with pytest.raises(ValueError, match="maximum_terms"):
        model.fit(np.zeros((2, 20)), np.zeros(2))


def test_polynomial_model_applies_its_feature_byte_budget_before_fitting() -> None:
    """Polynomial fit rejects a feature matrix larger than its byte budget."""
    design = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    # Six rows and six quadratic terms need 8 * 6 * 6 bytes, far above 8 bytes.
    model = PolynomialSurrogate(degree=2, maximum_feature_bytes=8)
    with pytest.raises(ValueError, match="maximum_feature_bytes"):
        model.fit(design, design.sum(axis=1))


def test_polynomial_feature_overflow_raises_an_owned_error_in_fit_and_predict() -> None:
    """Polynomial feature overflow raises a named error in fit and predict, without warnings."""
    # The square of 1e200 overflows float64.
    design = np.array([[0.0], [1.0], [2.0], [1e200]])
    with warnings.catch_warnings():
        # A NumPy RuntimeWarning would become an error and fail the ValueError checks.
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="polynomial features overflow"):
            PolynomialSurrogate(degree=2).fit(design, np.arange(4.0))
        model = PolynomialSurrogate(degree=2).fit(design[:3], np.array([1.0, 2.0, 5.0]))
        with pytest.raises(ValueError, match="polynomial features overflow"):
            model.predict(np.array([[1e200]]))


def test_linear_prediction_overflow_raises_an_owned_error() -> None:
    """Linear prediction overflow raises a named error, without NumPy warnings."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 2.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="prediction mean is not finite"):
            # Slope two at the largest double overflows the mean.
            model.predict(np.array([[np.finfo(np.float64).max]]))


def test_constant_and_linear_bases_preserve_affine_column_meaning() -> None:
    """Constant and linear bases keep the coefficient meaning of each column."""
    sample = np.array([[2.0, 3.0, 4.0]])
    constant = polynomial_features(sample, polynomial_exponents(3, 0))
    linear = polynomial_features(sample, polynomial_exponents(3, 1))
    assert_allclose(constant @ np.array([[5.0]]), [[5.0]], atol=1e-12)
    # The linear basis row is [1, 2, 3, 4], so the coefficients (1, 2, 3, 4) give 30.
    assert_allclose(linear @ np.array([[1.0], [2.0], [3.0], [4.0]]), [[30.0]], atol=1e-12)


def test_polynomial_exponents_group_terms_by_total_degree() -> None:
    """Quadratic exponents list total degree zero, then one, then two."""
    np.testing.assert_array_equal(
        polynomial_exponents(2, 2),
        [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]],
    )


def test_polynomial_exponents_cover_distinct_degree_three_monomials() -> None:
    """Cubic exponents in two variables include every monomial once."""
    exponents = polynomial_exponents(2, 3)
    assert np.unique(exponents, axis=0).shape == exponents.shape
    exact_degree = exponents[np.sum(exponents, axis=1) == 3]
    exact_degree = exact_degree[np.argsort(exact_degree[:, 0])]
    np.testing.assert_array_equal(exact_degree, [[0, 3], [1, 2], [2, 1], [3, 0]])


def test_high_dimension_basis_covers_monomials_with_bounded_total_degree() -> None:
    """A 20-dimensional cubic basis has comb(23, 3) = 1771 terms of degree at most three."""
    exponents = polynomial_exponents(20, 3)
    assert exponents.shape == (1771, 20)
    assert np.all(np.sum(exponents, axis=1) <= 3)


def test_term_budget_rejects_a_larger_basis_before_enumeration() -> None:
    """Exponent enumeration rejects a basis larger than its term budget."""
    # comb(3 + 1, 1) = 4 linear terms in three dimensions.
    assert polynomial_exponents(3, 1, maximum_terms=4).shape == (4, 3)
    with pytest.raises(ValueError, match="maximum_terms"):
        polynomial_exponents(3, 1, maximum_terms=3)
    # comb(20 + 3, 3) = 1771 cubic terms in twenty dimensions.
    with pytest.raises(ValueError, match="maximum_terms"):
        polynomial_exponents(20, 3, maximum_terms=1_000)


def test_features_spanning_several_tiles_match_the_monomial_definition() -> None:
    """Features of a 1771-term basis match the monomial definition across feature tiles."""
    samples = np.linspace(-1.5, 2.0, 60).reshape(3, 20)
    exponents = polynomial_exponents(20, 3)
    expected = np.prod(samples[:, None, :] ** exponents[None, :, :], axis=2)
    assert_allclose(polynomial_features(samples, exponents), expected, rtol=1e-12, atol=1e-12)


def test_features_preserve_calculated_monomial_values() -> None:
    """Quadratic features of two designs equal the hand-calculated values."""
    actual = polynomial_features(
        np.array([[2.0, 3.0], [-1.0, 4.0]]),
        np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]),
    )
    assert_allclose(
        actual,
        [[1.0, 2.0, 3.0, 4.0, 6.0, 9.0], [1.0, -1.0, 4.0, 1.0, -4.0, 16.0]],
        rtol=1e-12,
        atol=1e-12,
    )


def test_features_reject_complex_exponents() -> None:
    """Polynomial features reject complex exponents."""
    with pytest.raises(ValueError, match="exponents"):
        polynomial_features([[2.0]], np.array([[1.0 + 0j]]))


def test_nonlinear_default_recovers_independent_quadratic_outputs() -> None:
    """The default nonlinear model recovers two independent quadratic outputs."""
    x = np.linspace(-2.0, 2.0, 15)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0] + 3.0 * x[:, 0] ** 2, x[:, 0] ** 2))
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    assert_allclose(model.predict(x).mean, y, atol=1e-8)
    assert model.used_fallback == (False, False)


def test_nonlinear_default_fit_reaches_the_quadratic_least_squares_solution() -> None:
    """The default nonlinear fit reaches the linear least-squares solution within 1e-12."""
    x = np.column_stack((np.linspace(-2.0, 2.0, 30), np.cos(np.arange(30.0))))
    y = np.sin(x[:, 0]) + 0.3 * np.cos(3.0 * x[:, 1])
    design = np.column_stack((np.ones(30), x, x**2))
    # The model [1, x, x**2] @ beta is linear in beta, so its fit is this lstsq solution.
    expected = np.linalg.lstsq(design, y, rcond=None)[0]
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    # The exact Jacobian reaches 1e-12; a finite-difference Jacobian stops about 4e-10 away.
    assert_allclose(model.parameters[0], expected, rtol=0.0, atol=1e-12)


def test_nonlinear_numerical_failure_uses_an_explicit_linear_fallback() -> None:
    """A numerical failure falls back to the linear fit of the finite rows and records it."""
    x = np.array([[0.0], [1.0], [2.0], [np.nan]])
    y = np.array([1.0, 3.0, 5.0, 100.0])

    def broken_model(parameters: np.ndarray, designs: np.ndarray) -> Never:
        """Raise FloatingPointError to simulate a numerical response failure."""
        del parameters, designs
        raise FloatingPointError("controlled numerical failure")

    model = NonlinearSurrogate(
        model_function=broken_model,
        initial_parameters=np.array([0.0]),
    ).fit(x, y)
    assert model.used_fallback == (True,)
    assert model.fit_failures[0]
    assert model.fit_failure_kinds == ("numerical",)
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-12)


def test_default_nonlinear_seeds_and_fallbacks_use_each_outputs_linear_fit() -> None:
    """Each output takes its inferred seed and linear fallback from its own data."""
    x = np.linspace(-1.0, 2.0, 6)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0], 3.0 - x[:, 0]))
    seeds: list[np.ndarray] = []

    def failing_optimizer(
        residual: Callable[[np.ndarray], np.ndarray], initial: np.ndarray, **options: object
    ) -> SimpleNamespace:
        """Record the seed and report nonconvergence."""
        del residual, options
        seeds.append(initial.copy())
        return SimpleNamespace(success=False, x=initial.copy(), message="controlled stop")

    # The exactly linear outputs have least-squares fits [1, 2] and [3, -1].
    # The optimizer never converges, so both outputs use that linear fallback.
    model = NonlinearSurrogate(optimizer=failing_optimizer).fit(x, y)
    assert_allclose([seed[:2] for seed in seeds], [[1.0, 2.0], [3.0, -1.0]], atol=1e-12)
    assert model.used_fallback == (True, True)
    assert model.fit_failure_kinds == ("convergence", "convergence")
    assert_allclose(model.parameters, [[1.0, 2.0], [3.0, -1.0]], atol=1e-12)


def test_custom_nonlinear_model_requires_initial_parameters_at_construction() -> None:
    """A custom nonlinear model without initial parameters fails at construction."""
    with pytest.raises(ValueError, match="initial_parameters"):
        NonlinearSurrogate(model_function=lambda parameters, designs: parameters[0] * designs[:, 0])


def test_constant_nonlinear_model_with_explicit_parameters_fits_designs_without_columns() -> None:
    """A constant custom model with explicit parameters fits designs with zero columns."""
    model = NonlinearSurrogate(
        model_function=lambda parameters, designs: np.full(designs.shape[0], parameters[0]),
        initial_parameters=np.array([0.0]),
    ).fit(np.empty((3, 0)), np.array([2.0, 2.0, 2.0]))
    assert model.used_fallback == (False,)
    # The least-squares fit of the constant responses 2 gives the parameter 2.
    assert_allclose(model.predict(np.empty((1, 0))).mean, [[2.0]], atol=1e-9)


@pytest.mark.parametrize(
    "option,token",
    [
        ({"not_an_option": 1}, "least_squares_options"),
        ({"ftol": -1}, "least_squares_options"),
        ({"method": "typo"}, "method"),
    ],
)
def test_nonlinear_rejects_invalid_least_squares_options(
    option: dict[str, str | float], token: str
) -> None:
    """Invalid least-squares options raise instead of producing a fallback fit."""
    model = NonlinearSurrogate(fit_failure_action="fallback")
    with pytest.raises(ValueError, match=token):
        model.least_squares_options = option
        model.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    assert model.parameters == ()


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(lambda beta, x: beta[0], id="scalar"),
        pytest.param(lambda beta, x: np.array([beta[0]]), id="single-value"),
        pytest.param(lambda beta, x: x[:, 0] + 1j, id="complex"),
    ],
)
def test_nonlinear_rejects_invalid_model_function_responses(
    response: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> None:
    """A model response without one real value per row raises and never falls back."""
    with pytest.raises(ValueError, match="model_function"):
        NonlinearSurrogate(model_function=response, initial_parameters=np.array([1.0])).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
        )


def test_nonlinear_refit_failure_preserves_prior_predictions() -> None:
    """A later-output refit failure leaves the prior nonlinear model unchanged."""
    x = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    previous_prediction = model.predict(x).mean.copy()
    previous_designs = model.design_samples.copy()
    previous_measures = model.measures.copy()
    model.initial_parameters = (np.array([3.0, 1.0, 0.0]), np.array([4.0, -1.0, 0.0]))
    completed_responses: list[np.ndarray] = []

    def optimizer(
        residual: Callable[[np.ndarray], np.ndarray], initial: np.ndarray, **options: object
    ) -> SimpleNamespace:
        """Accept the first output and raise for the later output."""
        del options
        if initial[0] == 4.0:
            raise RuntimeError("later-output failure")
        completed_responses.append(residual(initial))
        return SimpleNamespace(success=True, x=initial.copy(), message="")

    model.optimizer = optimizer
    with pytest.raises(RuntimeError, match="later-output"):
        model.fit(x + 0.1, y + 0.1)
    # The first output's residual is (3 + x) - (1 + x) = 2 at its initial parameters.
    assert_allclose(completed_responses[0], 2.0, atol=1e-12)
    assert_allclose(model.design_samples, previous_designs, rtol=0.0, atol=1e-12)
    assert_allclose(model.measures, previous_measures, rtol=0.0, atol=1e-12)
    assert_allclose(model.predict(x).mean, previous_prediction, atol=1e-10)


def test_malformed_nonlinear_refit_response_preserves_prior_predictions() -> None:
    """A malformed refit response raises and leaves both prior outputs unchanged."""
    x = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    previous_prediction = model.predict(x).mean.copy()
    model.initial_parameters = np.ones(3)
    model.model_function = lambda parameters, samples: np.zeros(1)
    with pytest.raises(ValueError, match="model_function"):
        model.fit(x + 0.1, y + 0.1)
    assert_allclose(model.predict(x).mean, previous_prediction, atol=1e-10)


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("action", ["fallback", "error"])
def test_wrong_width_optimizer_result_preserves_prior_predictions(
    action: Literal["fallback", "error"], success: bool
) -> None:
    """A wrong-width optimizer result raises under both policies and keeps the prior fit."""
    x = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
    model = NonlinearSurrogate(fit_failure_action=action).fit(x, y)
    previous_prediction = model.predict(x).mean.copy()
    # The quadratic has three parameters. A fourth is a callback defect, not a numerical
    # failure, so neither policy installs it or falls back.
    model.optimizer = lambda residual, initial, **options: SimpleNamespace(
        success=success, x=np.zeros(initial.size + 1), message=""
    )
    with pytest.raises(ValueError, match="shape"):
        model.fit(x + 0.1, y + 0.1)
    assert_allclose(model.predict(x).mean, previous_prediction, atol=1e-10)


def test_custom_nonlinear_callback_exceptions_preserve_prior_fit_and_propagate() -> None:
    """An arbitrary callback error propagates and leaves the prior fit unchanged."""
    model = NonlinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean

    def invalid_callback(beta: np.ndarray, x: np.ndarray) -> Never:
        """Raise RuntimeError to simulate a callback defect."""
        raise RuntimeError("callback failure")

    model.model_function = invalid_callback
    model.initial_parameters = np.array([0.0])
    with pytest.raises(RuntimeError, match="callback"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-10)


def test_failed_initial_nonlinear_fit_remains_unfitted() -> None:
    """A failed first nonlinear fit leaves the model unfitted."""
    failed = SimpleNamespace(success=False, x=np.zeros(3), message="fit failed")
    model = NonlinearSurrogate(
        initial_parameters=np.ones(3),
        fit_failure_action="error",
        optimizer=lambda *args, **kwargs: failed,
    )
    with pytest.raises(RuntimeError, match="fit failed"):
        model.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(RuntimeError):
        model.predict([[0.5]])


def test_nonlinear_update_and_custom_response_reject_complex() -> None:
    """Nonlinear updates and custom responses reject complex values and keep the fit."""
    x = np.array([[-1.0], [0.0], [1.0]])
    model = NonlinearSurrogate().fit(x, [1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="real numeric"):
        model.update([[0.5 + 1j]], [0.25])
    assert_allclose(model.predict([[0.5]]).mean, [[0.25]], atol=1e-8)
    response_state = {"complex": False}

    def controlled_response(parameters: np.ndarray, designs: np.ndarray) -> np.ndarray:
        """Return a quadratic response, complex when the test selects it."""
        values = parameters[0] + parameters[1] * designs[:, 0] ** 2
        return values.astype(complex) if response_state["complex"] else values

    model = NonlinearSurrogate(
        model_function=controlled_response, initial_parameters=np.array([0.0, 1.0])
    ).fit(x, [1.0, 0.0, 1.0])
    response_state["complex"] = True
    with pytest.raises(ValueError, match="real numeric"):
        model.predict([[0.5]])


def test_native_cascade_forward_topology_fit_predict_and_update() -> None:
    """Cascade layers read the inputs and all earlier hidden features through fit and update."""
    x = np.linspace(-1.0, 1.0, 17)[:, None]
    y = np.column_stack((x[:, 0] ** 2, np.sin(2.0 * x[:, 0])))
    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(5, 3),
        maximum_iterations=600,
        rng=4,
    ).fit(x[:-1], y[:-1])
    # Layer two reads 1 input + 5 hidden; the output reads 1 + 5 + 3 features.
    assert model.hidden_weights[0].shape == (1, 5)
    assert model.hidden_weights[1].shape == (6, 3)
    assert model.output_weights is not None
    assert model.output_weights.shape == (9, 2)
    assert np.mean((model.predict(x[:-1]).mean - y[:-1]) ** 2) < 2e-3
    model.update(x[-1:], y[-1:])
    assert model.design_samples is not None
    assert model.design_samples.shape == (17, 1)
    # The default validation_fraction 0 holds out no row, so no validation diagnostic exists.
    assert model.validation_rows is None
    assert model.validation_losses is None
    assert model.best_validation_iteration is None
    assert model.best_validation_loss is None
    assert model.validation_stopped is None


def test_cascade_validation_division_returns_the_lowest_validation_loss() -> None:
    """A validation division returns the lowest-loss network and records why it stopped."""
    x = np.linspace(0.0, 1.0, 40)[:, None]
    y = np.sin(3.0 * x[:, 0]) + 0.3 * np.random.default_rng(1).standard_normal(40)

    def network() -> CascadeForwardSurrogate:
        """Create the validated cascade network of this test."""
        return CascadeForwardSurrogate(
            hidden_layer_sizes=(20,),
            standardize_outputs=False,
            validation_fraction=0.25,
            validation_patience=3,
            maximum_iterations=2000,
            rng=0,
        )

    model = network().fit(x, y)
    rows = model.validation_rows
    losses = model.validation_losses
    best = model.best_validation_iteration
    assert rows is not None and losses is not None and best is not None
    # The 40 rows hold out floor(0.25 * 40 + 0.5) = 10 rows.
    assert rows.size == 10
    assert np.all(np.diff(rows) > 0) and rows[0] >= 0 and rows[-1] < 40
    assert model.best_validation_loss == np.min(losses[np.isfinite(losses)])
    assert losses[best] == model.best_validation_loss
    # The noisy held-out loss stops rising to new minima within 12 of the 2000 iterations, so
    # patience 3 must stop the fit after 3 iterates without a new minimum. Such a stop is no
    # failure.
    assert model.validation_stopped
    assert losses.size - 1 - best == 3
    assert model.fit_failures == (None,)
    # Unstandardized outputs make the loss 0.5 * mean squared held-out error.
    prediction = model.predict(x[rows]).mean[:, 0]
    assert_allclose(
        0.5 * np.mean((prediction - y[rows]) ** 2), model.best_validation_loss, rtol=1e-10
    )
    # The seeded random source holds out the same rows on a second fit.
    second = network().fit(x, y)
    assert second.validation_rows is not None
    np.testing.assert_array_equal(second.validation_rows, rows)


def test_cascade_validation_fraction_needs_a_training_row() -> None:
    """A validation fraction that leaves no training row fails before the optimizer runs."""
    calls: list[int] = []

    def optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Record a call; the test expects none."""
        calls.append(1)
        return OptimizeResult(x=initial, fun=objective(initial)[0], success=True)

    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(2,), validation_fraction=0.8, optimizer=optimizer
    )
    # Two rows with fraction 0.8 hold out floor(0.8 * 2 + 0.5) = 2 rows, leaving none.
    with pytest.raises(ValueError, match="validation_fraction leaves no training row"):
        model.fit([[0.0], [1.0]], [0.0, 1.0])
    assert calls == []
    for fraction in (1.0, -0.1, np.nan):
        with pytest.raises(ValueError, match=r"validation_fraction must be finite and lie in"):
            CascadeForwardSurrogate(validation_fraction=fraction)
    with pytest.raises(TypeError, match="validation_fraction"):
        CascadeForwardSurrogate(validation_fraction=True)


def test_cascade_forward_training_is_seeded() -> None:
    """Equal options and seeds give equal cascade predictions."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = x**2
    first = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=100, rng=9).fit(
        x, y
    )
    second = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=100, rng=9).fit(
        x, y
    )
    assert_allclose(first.predict(x).mean, second.predict(x).mean)


def test_cascade_prediction_blocks_give_the_one_batch_prediction() -> None:
    """Prediction in row blocks equals one-batch prediction; a nonpositive block size fails."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = np.column_stack((x[:, 0] ** 2, np.sin(2.0 * x[:, 0])))
    model = CascadeForwardSurrogate(hidden_layer_sizes=(3, 2), maximum_iterations=50, rng=9).fit(
        x, y
    )
    query = np.linspace(-0.95, 0.95, 10)[:, None]
    one_batch = model.predict(query).mean
    # Ten rows give three full blocks and one partial block; each row is independent.
    model.prediction_block_rows = 3
    assert_allclose(model.predict(query).mean, one_batch, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="prediction_block_rows"):
        CascadeForwardSurrogate(prediction_block_rows=0)


@pytest.mark.parametrize("warm_start", [False, True])
def test_cascade_warm_start_begins_the_update_at_the_fitted_weights(warm_start: bool) -> None:
    """An update starts at the fitted weights only with the warm start."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = np.column_stack((x[:, 0] ** 2, np.sin(2.0 * x[:, 0])))
    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(3, 2), maximum_iterations=50, rng=9, warm_start=warm_start
    ).fit(x, y)
    fitted = (*model.hidden_weights, *model.hidden_biases)

    def unchanged_start(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        parameters: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Return the start parameters as an accepted optimizer result."""
        return OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)

    # The update returns its start, so its weights show where the update started.
    # Without the warm start, that is the seeded Glorot start, not the fitted weights.
    model.optimizer = unchanged_start
    model.update(np.array([[0.1]]), np.array([[0.01, np.sin(0.2)]]))
    updated = (*model.hidden_weights, *model.hidden_biases)
    same = all(np.array_equal(left, right) for left, right in zip(fitted, updated, strict=True))
    assert same is warm_start


def test_cascade_default_update_applies_an_overridden_subclass_fit() -> None:
    """The default cascade update refits through a subclass override of ``fit``."""

    def zero_weights(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        parameters: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Return the zero network as an accepted optimizer result."""
        zero = np.zeros_like(parameters)
        return OptimizeResult(x=zero, fun=objective(zero)[0], success=True)

    class ShiftedCascade(CascadeForwardSurrogate):
        """Cascade network whose ``fit`` adds 1 to the standardized output bias."""

        def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> Self:
            """Fit the base network, then shift its output bias by 1."""
            super().fit(design_samples, measures)
            assert self.output_bias is not None
            self.output_bias = self.output_bias + 1.0
            return self

    # Zero weights predict the response mean 0; the subclass shift makes it 1.
    model = ShiftedCascade(hidden_layer_sizes=(2,), optimizer=zero_weights).fit(
        np.array([[0.0], [1.0]]), np.array([[0.0], [0.0]])
    )
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[1.0]])
    model.update(np.array([[0.5]]), np.array([[0.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[1.0]])


def test_cascade_iteration_limit_keeps_finite_weights_and_records_the_stop() -> None:
    """An iteration-limit stop keeps the finite network and records a convergence failure."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    model = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=2, rng=9).fit(
        x, x**2
    )
    assert model.fit_failure_kinds == ("convergence",)
    assert model.fit_failures[0] is not None
    assert np.all(np.isfinite(model.predict(x).mean))


def test_cascade_iteration_limit_raises_under_the_error_policy() -> None:
    """The error policy rejects an iteration-limited refit and keeps the prior network."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = x**2
    model = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=100, rng=9).fit(
        x, y
    )
    previous_prediction = model.predict(x).mean.copy()
    model.maximum_iterations = 2
    model.nonconvergence = "error"
    with pytest.raises(RuntimeError, match="did not converge"):
        model.fit(x + 0.1, y + 0.1)
    assert_allclose(model.predict(x).mean, previous_prediction)


def test_cascade_abnormal_optimizer_stop_does_not_commit_partial_state() -> None:
    """An abnormal optimizer stop raises and keeps the prior cascade network."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = x**2
    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(3,),
        maximum_iterations=100,
        rng=9,
    ).fit(x, y)
    previous_prediction = model.predict(x).mean.copy()
    failed = SimpleNamespace(
        success=False,
        status=2,
        x=np.zeros(1),
        fun=1.0,
        message="abnormal termination in line search",
    )
    model.optimizer = lambda *args, **kwargs: failed
    model.activation = "relu"
    with pytest.raises(RuntimeError, match="did not converge"):
        model.fit(x + 0.1, y + 0.1)
    assert_allclose(model.predict(x).mean, previous_prediction)


def test_invalid_pending_cascade_configuration_preserves_prior_fit() -> None:
    """An invalid pending activation raises before a cascade refit replaces the fit."""
    model = CascadeForwardSurrogate(hidden_layer_sizes=(2,), activation="identity").fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean
    model.activation = "missing"
    with pytest.raises(ValueError, match="activation"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-12)


def test_cascade_passes_scoped_options_to_an_injected_optimizer() -> None:
    """An injected cascade optimizer receives the scoped optimizer_options."""

    def optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Return the all-zero network when the scoped option requests it."""
        if options["options"]["zero_parameters"] is not True:  # type: ignore[index]
            raise ValueError("zero_parameters")
        parameters = np.zeros_like(initial)
        return OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)

    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(2,), optimizer=optimizer, optimizer_options={"zero_parameters": True}
    ).fit([[0.0], [1.0]], [1.0, 1.0])
    # The zero network predicts the output mean, so the constant response 1 is exact.
    assert_allclose(model.predict([[0.25], [0.75]]).mean, [[1.0], [1.0]], atol=1e-12)


@pytest.mark.parametrize("hidden_layer_sizes,activation", [((3,), "tanh"), ((3, 2), "logistic")])
def test_cascade_analytic_gradient_matches_finite_differences(
    hidden_layer_sizes: tuple[int, ...], activation: Literal["tanh", "logistic"]
) -> None:
    """The analytic cascade loss gradient matches a finite-difference gradient."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-1.0, 1.0, size=(12, 2))
    y = np.column_stack((np.sin(2.0 * x[:, 0]) + x[:, 1], x[:, 0] * x[:, 1]))
    errors: list[float] = []

    def checking_optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Compare the analytic and finite-difference gradients, then accept the start."""
        point = rng.normal(scale=0.5, size=initial.shape)
        gradient = objective(point)[1]
        error = check_grad(
            lambda parameters: objective(parameters)[0],
            lambda parameters: objective(parameters)[1],
            point,
        )
        errors.append(error / np.linalg.norm(gradient))
        return OptimizeResult(x=initial, fun=objective(initial)[0], success=True)

    # The two-layer case checks the connection between the hidden layers.
    # The nonzero L2 penalty checks the weight-decay term of the gradient.
    CascadeForwardSurrogate(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        l2_regularization=0.01,
        optimizer=checking_optimizer,
    ).fit(x, y)
    assert len(errors) == 1
    # Forward differences with step 1.5e-8 leave a relative error near 1e-7.
    assert errors[0] < 1e-5


def test_cascade_without_penalty_accepts_a_weight_whose_square_overflows() -> None:
    """Zero L2 regularization accepts a weight of 1e200, whose square overflows."""
    evaluations: list[tuple[float, np.ndarray]] = []

    def large_weight_optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Evaluate the objective at a hidden input weight of 1e200."""
        del options
        parameters = np.zeros_like(initial)
        parameters[0] = 1e200
        loss, gradient = objective(parameters)
        evaluations.append((loss, gradient))
        return OptimizeResult(x=parameters, fun=loss, success=True)

    # Zero designs and responses make every residual zero, so the data loss is 0.
    model = CascadeForwardSurrogate(hidden_layer_sizes=(1,), optimizer=large_weight_optimizer).fit(
        np.zeros((2, 1)), np.zeros(2)
    )
    assert len(evaluations) == 1
    loss, gradient = evaluations[0]
    assert loss == 0.0
    assert np.all(np.isfinite(gradient))
    assert model.fit_failures == (None,)


def test_cascade_standardization_retains_affine_variation_in_tiny_coordinate_units() -> None:
    """Cascade standardization keeps a design column that varies only in tiny units."""
    x = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    model = CascadeForwardSurrogate(hidden_layer_sizes=(2,), activation="identity").fit(
        x * 1e-20, 1.0 + 2.0 * x
    )
    assert_allclose(
        model.predict(np.array([[-0.25], [0.75]]) * 1e-20).mean, [[0.5], [2.5]], atol=1e-4
    )


class QueryRejectingRegressor:
    """Accept fitting and reject any query sent to the estimator backend."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor settings for cloning."""
        del deep
        return {}

    def fit(self, designs: np.ndarray, measures: np.ndarray) -> QueryRejectingRegressor:
        """Accept observations without prediction work."""
        del designs, measures
        return self

    def predict(self, designs: np.ndarray) -> Never:
        """Raise AssertionError for any query."""
        del designs
        raise AssertionError("estimator query was not needed")


class UncertainQueryRejectingRegressor(QueryRejectingRegressor):
    """Advertise uncertainty support while rejecting any backend prediction."""

    def predict(  # type: ignore[override]
        self, designs: np.ndarray, *, return_std: bool = False
    ) -> Never:
        """Raise AssertionError for any query while declaring ``return_std``."""
        del designs, return_std
        raise AssertionError("uncertain estimator query was not needed")


class MeanOnlyRegressor:
    """Estimator with copyable constructor settings that provides means without uncertainty."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor settings for cloning."""
        del deep
        return {}

    def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> MeanOnlyRegressor:
        """Accept training data."""
        del design_samples, measures
        return self

    def predict(self, design_samples: np.ndarray) -> np.ndarray:
        """Return a zero mean per query row."""
        return np.zeros(design_samples.shape[0])


class BuggyUncertaintyRegressor(MeanOnlyRegressor):
    """Estimator with a deliberate error in its uncertainty calculation."""

    def predict(  # type: ignore[override]
        self, design_samples: np.ndarray, *, return_std: bool = False
    ) -> np.ndarray:
        """Raise TypeError only when uncertainty is requested."""
        if return_std:
            raise TypeError("estimator uncertainty bug")
        return np.zeros(design_samples.shape[0])


class WrongRowsRegressor(RegressorMixin, BaseEstimator):
    """Estimator with copyable settings and deliberately wrong prediction row counts."""

    def __init__(self, delta: int = -1) -> None:
        """Set the difference between returned prediction rows and query rows."""
        self.delta = delta

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        """Accept observations."""
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return zeros for the query row count plus ``delta`` rows."""
        return np.zeros(max(0, x.shape[0] + self.delta))


class OffsetRegressor(RegressorMixin, BaseEstimator):
    """Estimate the mean of responses adjusted by aligned fitting metadata."""

    def fit(self, x: np.ndarray, y: np.ndarray, offset: np.ndarray) -> Self:
        """Fit the mean of the responses plus their row offsets."""
        self.mean = float(np.mean(y + offset))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the fitted adjusted mean at every design."""
        return np.full(x.shape[0], self.mean)


def test_sklearn_adapter_handles_vector_updates() -> None:
    """Vector responses fit and update the estimator adapter to the exact response 2x + 1."""
    x = np.array([[0.0], [1.0], [2.0]])
    model = SklearnRegressorSurrogate(LinearRegression()).fit(x[:2], 2 * x[:2, 0] + 1)
    model.update(x[2:], 2 * x[2:, 0] + 1)
    assert_allclose(model.predict(x).mean[:, 0], 2 * x[:, 0] + 1)


@pytest.mark.parametrize(
    "factory,tolerance",
    [
        pytest.param(
            lambda: regression_tree_surrogate(parameter_space=None, max_depth=3, random_state=0),
            0.15,
            id="tree",
        ),
        pytest.param(
            lambda: ensemble_tree_surrogate(parameter_space=None, n_estimators=8, random_state=0),
            0.15,
            id="forest",
        ),
        pytest.param(
            # Random features explain the wider tolerance. These settings converge in about
            # 36,000 iterations; regularization 1e-8 or epsilon 1e-3 hit the iteration limit.
            lambda: kernel_surrogate(
                parameter_space=None,
                n_components=256,
                regularization=1e-3,
                epsilon=5e-3,
                max_iter=100_000,
            ),
            0.02,
            id="kernel",
        ),
        pytest.param(
            lambda: svm_regression_surrogate(parameter_space=None, C=10.0, epsilon=0.01),
            0.05,
            id="svm",
        ),
        pytest.param(
            lambda: neural_network_surrogate(
                parameter_space=None,
                hidden_layer_sizes=(8,),
                max_iter=400,
                solver="lbfgs",
                random_state=0,
            ),
            0.05,
            id="network",
        ),
    ],
)
def test_sklearn_factories_learn_a_quadratic_response(
    factory: Callable[[], SurrogateModel], tolerance: float
) -> None:
    """Each untuned factory predicts held-out values of x² from twenty samples."""
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    prediction = factory().fit(x, x**2).predict([[-0.75], [-0.25], [0.25], [0.75]]).mean
    assert_allclose(prediction, [[0.5625], [0.0625], [0.0625], [0.5625]], atol=tolerance, rtol=0.0)


def test_stepwise_linear_factory_recovers_affine_response() -> None:
    """Stepwise fitting adds the slope term and recovers the response 2x + 1."""
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    model = stepwise_linear_surrogate().fit(x, 2 * x + 1)
    assert model.fitted_models[0].selected_terms_ == ((0,),)
    assert_allclose(model.predict([[-0.25], [0.75]]).mean, [[0.5], [2.5]], atol=1e-12)


def test_stepwise_selection_reproduces_the_affine_fixture() -> None:
    """Stepwise selection keeps both true predictors of 1 + 2*x1 - 3*x2 on a 4-by-4 grid."""
    first, second = np.meshgrid(np.arange(4.0), np.arange(4.0))
    x = np.column_stack((first.ravel(), second.ravel()))
    y = 1.0 + 2.0 * x[:, 0] - 3.0 * x[:, 1]
    model = stepwise_linear_surrogate().fit(x, y)
    # Roundoff residuals can also admit x1:x2, so only the true terms are checked.
    terms = model.fitted_models[0].selected_terms_
    assert (0,) in terms and (1,) in terms
    assert_allclose(model.predict(x).mean[:, 0], y, rtol=0.0, atol=1e-10)


def test_stepwise_projection_screening_takes_the_refit_steps() -> None:
    """Projection screening takes the refit-screening steps with fewer least-squares fits."""
    rng = np.random.default_rng(4)
    x = rng.uniform(-1.0, 1.0, size=(60, 5))
    # Column 5 repeats column 1, so its orthogonal part vanishes after x1 enters.
    x[:, 4] = x[:, 0]
    y = 1 + 2 * x[:, 0] - x[:, 1] + 0.5 * x[:, 0] * x[:, 2] + 0.3 * x[:, 3]
    y = y + 0.1 * rng.normal(size=60)
    # The true terms differ from the others by many orders of magnitude in p-value,
    # so both screenings choose the same moves and refit them by the same solve.
    refit = stepwise_linear_surrogate().fit(x, y).fitted_models[0]
    projection = stepwise_linear_surrogate(screening="projection").fit(x, y).fitted_models[0]
    assert refit.selected_terms_ == projection.selected_terms_
    assert (4,) not in projection.selected_terms_
    assert refit.steps_ == projection.steps_
    np.testing.assert_array_equal(refit.coefficients_, projection.coefficients_)
    assert refit.screening_projections_ == 0
    assert projection.screening_projections_ > 0
    assert projection.least_squares_fits_ < refit.least_squares_fits_


@pytest.mark.parametrize(
    "options",
    [
        {"p_enter": 0.1, "p_remove": 0.05},
        {"p_enter": 0.0},
        {"upper": "quadratic"},
        {"screening": "exact"},
    ],
)
def test_stepwise_rejects_thresholds_and_models_outside_their_domains(
    options: dict[str, float | str],
) -> None:
    """Stepwise rejects invalid thresholds, largest models, and screening names."""
    with pytest.raises(ValueError, match=r"p_enter|upper|screening"):
        stepwise_linear_surrogate(**options)  # type: ignore[arg-type]


def test_default_learner_factory_tunes_the_automatic_set() -> None:
    """The default tree factory runs 50 randomized trials over its automatic leaf-size range."""
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    # Each tree fit draws its seed from the legacy global NumPy stream; restore the stream.
    stream = np.random.get_state()
    try:
        model = regression_tree_surrogate().fit(x, x**2)
    finally:
        np.random.set_state(stream)
    search = model.fitted_models[0]
    candidates = search.cv_results_["params"]
    assert len(candidates) == 50
    leaves = [candidate["min_samples_leaf"] for candidate in candidates]
    # The automatic range is 1 to max(2, n / 2), which is 1 to 10 for 20 rows.
    assert min(leaves) >= 1 and max(leaves) <= 10


def test_kernel_learner_fits_targets_within_its_epsilon_band() -> None:
    """The kernel learner keeps training residuals inside its default epsilon band."""
    x = np.linspace(0.0, 1.0, 9)[:, None]
    y = x[:, 0] ** 2
    model = kernel_surrogate(parameter_space=None, regularization=1e-8, max_iter=100_000).fit(x, y)
    learner = model.fitted_models[0]
    lower, upper = np.percentile(y, [25.0, 75.0], method="hazen")
    assert learner.epsilon_ == pytest.approx((upper - lower) / 13.49, rel=1e-12)
    residual = model.predict(x).mean[:, 0] - y
    # The loss is zero inside the band, so the weak 1e-8 regularization reaches it.
    # The 1e-3 margin covers the solver tolerance.
    assert np.max(np.abs(residual)) <= learner.epsilon_ + 1e-3


def test_kernel_learner_weights_are_normalized_and_zero_weights_drop_out() -> None:
    """A common weight factor and zero-weight rows leave the kernel fit unchanged."""
    x = np.arange(9.0)[:, None]
    y = (x[:, 0] / 8.0) ** 2
    plain = kernel_surrogate(parameter_space=None).fit(x, y)
    scaled = kernel_surrogate(parameter_space=None).fit(x, y, sample_weight=np.full(9, 3.0))
    padded = kernel_surrogate(parameter_space=None).fit(
        np.vstack((x, [[20.0], [30.0]])),
        np.concatenate((y, [100.0, 100.0])),
        sample_weight=np.concatenate((np.ones(9), [0.0, 0.0])),
    )
    query = np.array([[0.5], [4.5], [7.5]])
    reference = plain.predict(query).mean
    np.testing.assert_allclose(scaled.predict(query).mean, reference, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(padded.predict(query).mean, reference, rtol=0.0, atol=1e-12)
    learner = padded.fitted_models[0]
    # Zero-weight rows drop out: the designs 0 to 8 have mean 4 and sample variance 7.5.
    assert_allclose(learner.center_, [4.0], rtol=1e-12)
    assert_allclose(learner.scale_, [np.sqrt(7.5)], rtol=1e-12)
    assert learner.epsilon_ == pytest.approx(plain.fitted_models[0].epsilon_, rel=1e-15)


def test_kernel_learner_predicts_a_large_batch_like_its_slices() -> None:
    """A query batch over several feature blocks predicts like its separate slices."""
    x = np.linspace(0.0, 1.0, 9)[:, None]
    model = kernel_surrogate(parameter_space=None, n_components=32768).fit(x, x[:, 0] ** 2)
    query = np.linspace(-0.2, 1.2, 600)[:, None]
    # 32768 features give blocks of at most 256 rows, so 600 rows need three blocks.
    batch = model.predict(query).mean
    slices = np.vstack([model.predict(query[start : start + 200]).mean for start in (0, 200, 400)])
    assert batch.shape == (600, 1)
    np.testing.assert_allclose(batch, slices, rtol=0.0, atol=1e-12)


def test_sklearn_factory_can_search_hyperparameters() -> None:
    """A grid search selects and fits the best setting of the parameter grid."""
    x = np.linspace(-1.0, 1.0, 18)[:, None]
    y = (x[:, 0] ** 2)[:, None]
    model = regression_tree_surrogate(
        random_state=0,
        parameter_space={"max_depth": [1, 2, 3]},
        search_method="grid",
        search_options={"cv": 3},
    ).fit(x, y)
    assert len(model.fitted_models) == 1
    search = model.fitted_models[0]
    assert search.best_params_["max_depth"] in {1, 2, 3}
    scores = np.asarray(search.cv_results_["mean_test_score"])
    assert np.isfinite(scores).all()
    assert search.best_score_ == pytest.approx(float(np.max(scores)), abs=1e-12)
    assert search.best_params_ == search.cv_results_["params"][search.best_index_]
    prediction = model.predict(x).mean
    assert np.mean((prediction - y) ** 2) < 0.1 * np.var(y)


def test_sklearn_update_between_searches_refits_the_last_best_configuration() -> None:
    """An update between searches refits the last best setting on all rows."""
    from sklearn.tree import DecisionTreeRegressor

    x = np.linspace(-1.0, 1.0, 22)[:, None]
    y = (x[:, 0] ** 2)[:, None]
    order = np.r_[0:22:2, 1:22:2]
    model = regression_tree_surrogate(
        random_state=0,
        parameter_space={"max_depth": [1, 2, 3]},
        search_method="grid",
        search_options={"cv": 3},
        search_interval=2,
    ).fit(x[order[:18]], y[order[:18]])
    search = model.fitted_models[0]
    depth = search.best_params_["max_depth"]
    # With search_interval=2, the first update runs no search.
    model.update(x[order[18:20]], y[order[18:20]])
    assert not hasattr(model.fitted_models[0], "cv_results_")
    assert model.fitted_models[0].get_params()["max_depth"] == depth
    assert model.last_search_models == (search,)
    assert model.search_rows == 18
    reference = DecisionTreeRegressor(random_state=0, max_depth=depth).fit(
        x[order[:20]], y[order[:20], 0]
    )
    np.testing.assert_array_equal(model.predict(x).mean[:, 0], reference.predict(x))
    # The second update searches again on all 22 rows.
    model.update(x[order[20:]], y[order[20:]])
    assert hasattr(model.fitted_models[0], "cv_results_")
    assert model.last_search_models == model.fitted_models
    assert model.search_rows == 22


def test_sklearn_search_raises_when_a_candidate_setting_fails() -> None:
    """A grid search raises when a candidate setting fails instead of skipping it."""
    x = np.linspace(-1.0, 1.0, 18)[:, None]
    model = regression_tree_surrogate(
        random_state=0,
        parameter_space={"max_depth": [0, 1]},
        search_method="grid",
        search_options={"cv": 3},
    )
    # scikit-learn only warns by default; the wrapper sets error_score="raise".
    with pytest.raises(ValueError, match="max_depth"):
        model.fit(x, x**2)


@pytest.mark.parametrize(
    "estimator,has_uncertainty",
    [(QueryRejectingRegressor(), False), (UncertainQueryRejectingRegressor(), True)],
)
def test_adapter_empty_selection_and_query_bypass_backend(
    estimator: QueryRejectingRegressor | UncertainQueryRejectingRegressor, has_uncertainty: bool
) -> None:
    """Empty selections and queries keep their widths without backend predictions."""
    model = SklearnRegressorSurrogate(estimator).fit(
        np.array([[0.0], [1.0]]), np.array([[1.0, 3.0], [3.0, 2.0]])
    )
    empty_selection = predict_measures(model, np.array([[0.5], [0.75]]), [False, False])
    empty_query = predict_measures(model, np.empty((0, 1)), [1, 0, 1])
    assert empty_selection.mean.shape == (2, 0)
    assert empty_query.mean.shape == (0, 3)
    if has_uncertainty:
        assert empty_selection.standard_deviation is not None
        assert empty_query.standard_deviation is not None
        assert empty_selection.standard_deviation.shape == (2, 0)
        assert empty_query.standard_deviation.shape == (0, 3)
    else:
        assert empty_selection.standard_deviation is None
        assert empty_query.standard_deviation is None
    with pytest.raises(ValueError, match="dimension"):
        predict_measures(model, np.empty((0, 2)), [False, False])


def test_native_svm_selection_preserves_order_and_empty_widths() -> None:
    """The support-vector backend keeps output order, repeats, and empty selection widths."""
    model = svm_regression_surrogate(
        parameter_space=None, kernel="linear", C=1000.0, epsilon=1e-8, tol=1e-9
    ).fit(np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]]))
    query = np.array([[0.5], [1.5]])
    assert_allclose(
        predict_measures(model, query, [1, 0, 1]).mean,
        [[2.5, 2.0, 2.5], [1.5, 4.0, 1.5]],
        atol=1e-5,
    )
    assert_allclose(predict_measures(model, query, [True, False]).mean, [[2.0], [4.0]], atol=1e-5)
    assert predict_measures(model, query, [False, False]).mean.shape == (2, 0)
    assert predict_measures(model, np.empty((0, 1)), [True, False]).mean.shape == (0, 1)
    assert predict_measures(model, np.empty((0, 1)), []).mean.shape == (0, 2)


@pytest.mark.parametrize("delta", [-1, 1])
def test_estimator_predictions_reject_wrong_query_rows(delta: int) -> None:
    """Estimator predictions with too few or too many rows raise an error."""
    model = SklearnRegressorSurrogate(WrongRowsRegressor(delta)).fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="prediction_batch"):
        model.predict(np.array([[0.0], [0.5], [1.0]]))


@pytest.mark.parametrize("operation", ["fit", "update", "predict"])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_wrapped_regression_rejects_complex_without_losing_fit(
    operation: str, imaginary: float
) -> None:
    """Complex inputs to fit, update, and predict raise and keep the prior fit."""
    model = SklearnRegressorSurrogate(LinearRegression()).fit([[0.0], [1.0]], [1.0, 3.0])
    designs = np.array([[0.5 + imaginary * 1j]])
    with pytest.raises(ValueError, match="real numeric"):
        if operation == "predict":
            model.predict(designs)
        else:
            getattr(model, operation)(designs, [2.0])
    assert_allclose(model.predict([[0.5]]).mean, [[2.0]], atol=1e-12)


def test_sklearn_uncertainty_detection_does_not_mask_type_errors() -> None:
    """Absent uncertainty support gives no deviation; an estimator TypeError propagates."""
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 1.0])
    mean_only = SklearnRegressorSurrogate(MeanOnlyRegressor()).fit(x, y).predict(x)
    assert mean_only.standard_deviation is None
    buggy = SklearnRegressorSurrogate(BuggyUncertaintyRegressor()).fit(x, y)
    with pytest.raises(TypeError, match="uncertainty bug"):
        buggy.predict(x)


def test_weighted_estimator_filter_and_append_preserve_observation_weights() -> None:
    """Filtered and appended estimator rows keep their observation weights."""
    # A constant design predicts the weighted mean: 12/4 = 3, then 12/7, then 16/8 = 2.
    model = SklearnRegressorSurrogate(LinearRegression()).fit(
        [[0.0], [0.0], [np.nan]], [0.0, 4.0, 100.0], sample_weight=np.array([1.0, 3.0, 8.0])
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    model.update([[0.0]], [0.0], sample_weight=np.array([3.0]))
    assert_allclose(model.predict([[0.0]]).mean, [[12.0 / 7.0]], atol=1e-12)
    model.update([[0.0]], [4.0])
    assert_allclose(model.predict([[0.0]]).mean, [[2.0]], atol=1e-12)


def test_pipeline_sample_weights_change_the_fitted_prediction() -> None:
    """Pipeline adapters pass observation weights to the final estimator."""
    pipeline = SklearnRegressorSurrogate(make_pipeline(StandardScaler(), LinearRegression()))
    pipeline.fit([[0.0], [0.0]], [0.0, 4.0], sample_weight=np.array([1.0, 3.0]))
    assert_allclose(pipeline.predict([[0.0]]).mean, [[3.0]], atol=1e-12)


def test_fit_metadata_subsets_and_appends_actual_row_payloads() -> None:
    """Row metadata stays aligned through subset and append, and mismatches raise."""
    policy = FitMetadataPolicy(row_metadata={"offset": np.array([10.0, 20.0, 30.0])})
    selected = policy.subset(np.array([2, 0]), 3)
    appended = selected.appended(FitMetadataPolicy(row_metadata={"offset": np.array([40.0])}))
    assert_allclose(appended.row_metadata["offset"], [30.0, 10.0, 40.0], rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="row"):
        policy.subset(np.array([0]), 2)
    with pytest.raises(ValueError, match="keys"):
        selected.appended(FitMetadataPolicy())


def test_estimator_metadata_filters_and_appends_adjusted_responses() -> None:
    """Estimator metadata follows the filtered and appended rows into the fit."""
    model = SklearnRegressorSurrogate(OffsetRegressor()).fit(
        [[0.0], [np.nan], [0.0]],
        [1.0, 100.0, 1.0],
        fit_metadata=FitMetadataPolicy(row_metadata={"offset": [0.0, 100.0, 4.0]}),
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    model.update(
        [[0.0]],
        [1.0],
        fit_metadata=FitMetadataPolicy(row_metadata={"offset": [2.0]}),
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    with pytest.raises(ValueError, match="keys"):
        model.update([[0.0]], [1.0])


def test_requested_unsupported_fitting_metadata_raises_at_backend() -> None:
    """Unsupported explicit fitting metadata raises instead of being ignored."""
    model = SklearnRegressorSurrogate(LinearRegression())
    with pytest.raises(TypeError, match="unsupported_payload"):
        model.fit(
            [[0.0], [1.0]],
            [1.0, 3.0],
            fit_metadata=FitMetadataPolicy(static_options={"unsupported_payload": True}),
        )


def test_network_factory_base_standardizes_inputs_and_outputs() -> None:
    """The network factory base uses 10 tanh units, no L2 penalty, L-BFGS, and standardization."""
    target = neural_network_surrogate(parameter_space=None).estimator
    pipeline = target.regressor
    settings = pipeline.named_steps["mlpregressor"].get_params()
    assert settings["hidden_layer_sizes"] == (10,)
    assert settings["activation"] == "tanh"
    assert settings["alpha"] == 0.0
    assert settings["solver"] == "lbfgs"
    assert settings["max_iter"] == 1000
    assert "standardscaler" in pipeline.named_steps
    assert target.transformer is not None
    # The fitted prediction returns to physical output units.
    x = np.linspace(0.0, 1.0, 40)[:, None]
    y = 1e4 * np.sin(5.0 * x)
    fitted = neural_network_surrogate(parameter_space=None).fit(x, y)
    error = np.ravel(fitted.predict(x).mean) - y[:, 0]
    assert np.sqrt(np.mean(error**2)) < 0.05 * np.std(y)
    # Observation weights reach the network through the target wrapper.
    neural_network_surrogate(parameter_space=None).fit(x, y, sample_weight=np.ones(x.shape[0]))


def test_polynomial_sample_weights_give_the_weighted_fit() -> None:
    """Polynomial weights give the hand-solved weighted line through fit and update."""
    x = np.array([[0.0], [1.0], [2.0], [np.nan]])
    y = np.array([0.0, 1.0, 3.0, 5.0])
    # The NaN row is removed, so its weight 7 is ignored.
    weights = np.array([1.0, 1.0, 4.0, 7.0])
    # Normal equations [[6, 9], [9, 17]] @ (a, b) = (13, 25) give a = -4/21, b = 11/7.
    expected = np.array([[-4.0 / 21.0], [-4.0 / 21.0 + 11.0 / 7.0]])
    model = PolynomialSurrogate(degree=1).fit(x, y, sample_weight=weights)
    assert_allclose(model.predict(np.array([[0.0], [1.0]])).mean, expected, rtol=1e-12)
    assert model.sample_weight is not None
    assert_allclose(model.sample_weight, [1.0, 1.0, 4.0], atol=0.0)
    updated = PolynomialSurrogate(degree=1).fit(x[:2], y[:2], sample_weight=weights[:2])
    updated.update(x[2:3], y[2:3], sample_weight=weights[2:3])
    assert_allclose(updated.predict(np.array([[0.0], [1.0]])).mean, expected, rtol=1e-12)
    with pytest.raises(ValueError, match="nonnegative"):
        PolynomialSurrogate(degree=1).fit(x[:3], y[:3], sample_weight=np.array([1.0, -1.0, 1.0]))
    with pytest.raises(ValueError, match="positive weight"):
        PolynomialSurrogate(degree=1).fit(x[:3], y[:3], sample_weight=np.zeros(3))


def test_polynomial_equal_large_weights_give_the_unweighted_fit() -> None:
    """Equal weights give the unweighted fit, and large weights do not overflow."""
    x = np.array([[0.0], [0.5], [1.0], [2.0]])
    y = np.array([1.0, 0.2, 0.7, 3.0])
    plain = PolynomialSurrogate(degree=2).fit(x, y)
    # The row scale sqrt(w) / max(sqrt(w)) is exactly 1 for equal weights.
    weighted = PolynomialSurrogate(degree=2).fit(x, y, sample_weight=np.full(4, 1e300))
    np.testing.assert_array_equal(weighted.coefficients, plain.coefficients)
    # Unscaled root weights 1e150 would make the rows 1e350, beyond the float64 range.
    constant = PolynomialSurrogate(degree=0).fit(
        np.zeros((2, 1)), np.array([1e200, 2e200]), sample_weight=np.array([1e300, 1e300])
    )
    assert constant.predict(np.zeros((1, 1))).mean[0, 0] == pytest.approx(1.5e200, rel=1e-15)


def test_polynomial_fit_overflow_raises_nonfinite_coefficients() -> None:
    """A fit with overflowing coefficients raises at training, not at prediction."""
    # The line through -1.7e308 and 1.7e308 has the slope 3.4e308, above the float64 maximum.
    with pytest.raises(ValueError, match="coefficients are not finite"):
        PolynomialSurrogate(degree=1).fit(np.array([[0.0], [1.0]]), np.array([-1.7e308, 1.7e308]))
