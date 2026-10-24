"""Test linear, polynomial, nonlinear, cascade, and estimator-based surrogate families.

Formula-based affine and quadratic responses provide expected predictions.
Controlled estimators and optimizers expose row alignment, weights, and failure handling.
A failed replacement fit must leave the earlier fitted predictions usable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Literal, Self

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult, check_grad
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from designopt.surrogate import (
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
from designopt.surrogate.model_protocols import SurrogateModel
from designopt.surrogate.polynomial_models import polynomial_exponents, polynomial_features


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
    """Three rows determine 1 + 2a - b and a + 3b; the update keeps both exact."""
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.column_stack((1 + 2 * x[:, 0] - x[:, 1], x[:, 0] + 3 * x[:, 1]))
    model = LinearSurrogate().fit(x[:3], y[:3]).update(x[3:], y[3:])
    assert_allclose(model.predict(x).mean, y, atol=1e-12)


def test_linear_fit_without_intercept_recovers_a_proportional_response() -> None:
    """Disabling the intercept preserves a known slope on held-out queries."""
    strict = LinearSurrogate(include_intercept=False).fit(
        np.array([[-2.0], [-1.0], [1.0], [2.0]]),
        np.array([-6.0, -3.0, 3.0, 6.0]),
    )
    assert_allclose(strict.predict([[-0.5], [4.0]]).mean[:, 0], [-1.5, 12.0])


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_fit_excludes_nonfinite_rows(factory: Callable[[], SurrogateModel]) -> None:
    """Invalid paired rows are excluded, and the retained rows determine 1 + 2x."""
    model = factory().fit(
        np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
        np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_update_appends_only_finite_new_rows(factory: Callable[[], SurrogateModel]) -> None:
    """Only finite new pairs are appended, preserving previous rows and output widths."""
    model = factory().fit(np.array([[0.0], [1.0]]), np.array([[1.0, 3.0], [3.0, 5.0]]))
    model.update(
        np.array([[2.0], [np.nan], [3.0]]),
        np.array([[5.0, 7.0], [8.0, 9.0], [np.inf, 10.0]]),
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], atol=1e-12)
    assert_allclose(model.measures, [[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]], atol=1e-12)


@pytest.mark.parametrize(
    "factory",
    [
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
    ],
)
def test_update_requires_a_finite_new_observation(factory: Callable[[], SurrogateModel]) -> None:
    """Existing data does not turn an entirely invalid new batch into a successful update."""
    x = np.array([[0.0], [1.0], [2.0]])
    model = factory().fit(x, np.column_stack((1 + 2 * x[:, 0], 3 + 2 * x[:, 0])))
    with pytest.raises(ValueError, match="finite"):
        model.update(np.array([[np.nan]]), np.array([[1.0, 2.0]]))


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
    factory: Callable[[], SurrogateModel], designs: list[list[float]], measures: object, token: str
) -> None:
    """Paired-update row counts, design widths, and output widths must match the fit."""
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
    """The first update fits a model and later updates retain the response 1 + 2x."""
    model = factory()
    model.update(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([5.0]))
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


@pytest.mark.parametrize("matrix", [False, True])
def test_linear_sample_weight_forms_give_the_known_weighted_fit(matrix: bool) -> None:
    """Vector weights and a diagonal weight matrix give the same weighted linear fit."""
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
    """All supplied weights are validated before invalid observation rows are removed."""
    with pytest.raises(ValueError, match="sample_weight"):
        LinearSurrogate().fit(
            np.array([[0.0], [np.nan], [1.0]]),
            np.array([[0.0], [2.0], [1.0]]),
            sample_weight=weights,
        )


def test_linear_rejects_a_matrix_weight_with_a_negative_direction() -> None:
    """An eigenvalue of -5e-13 exceeds the n * eps rank tolerance, so it is a negative weight."""
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearSurrogate().fit(
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[0.0], [1.0], [4.0]]),
            sample_weight=np.diag([1.0, -5e-13, 1.0]),
        )


def test_linear_matrix_weight_fits_the_symmetric_part_of_a_roundoff_asymmetry() -> None:
    """An identity with one off-diagonal entry of 3e-13 gives the identity-weight fit."""
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[0.0], [1.0], [4.0]])
    weights = np.eye(3)
    weights[0, 1] = 3e-13
    weighted = LinearSurrogate().fit(x, y, sample_weight=weights)
    unweighted = LinearSurrogate().fit(x, y)
    assert_allclose(weighted.predict(x).mean, unweighted.predict(x).mean, atol=1e-10)


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_positive_matrix_weight_scale_preserves_affine_predictions(scale: float) -> None:
    """Any finite positive weight scale describes the same least-squares fit."""
    x = np.array([[0.0], [1.0], [2.0]])
    model = LinearSurrogate().fit(x, 1.25 + 2 * x, sample_weight=scale * np.eye(3))
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.25]], atol=1e-12)


@pytest.mark.parametrize("matrix", [False, True])
def test_weighted_update_keeps_raw_observations_and_weights_associated(matrix: bool) -> None:
    """Filtering an invalid new row cannot shift the next observation's weight."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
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
    """Weights for the combined observations can exclude an appended outlier."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([100.0]), sample_weight=np.array([1.0, 1.0, 0.0]))
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


def test_invalid_weighted_update_preserves_the_prior_linear_predictions() -> None:
    """A rejected combined weight vector never changes the existing fit."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    with pytest.raises(ValueError, match="sample_weight"):
        model.update(np.array([[2.0]]), np.array([[5.0]]), sample_weight=np.array([1.0, -1.0, 1.0]))
    assert_allclose(model.predict(np.array([[0.5], [1.5]])).mean, [[2.0], [4.0]], atol=1e-12)


def test_linear_pending_intercept_change_survives_a_failed_refit() -> None:
    """A pending intercept change cannot corrupt predictions when the refit has no data."""
    x = np.array([[0.0], [0.5], [1.0]])
    linear = LinearSurrogate().fit(x, x + 1)
    baseline = linear.predict(x).mean.copy()
    linear.include_intercept = False
    with pytest.raises(ValueError):
        linear.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(linear.predict(x).mean, baseline, atol=1e-12)


def test_polynomial_recovers_quadratic() -> None:
    """Five samples of 2x² - 3x + 4 determine the degree-two fit exactly."""
    x = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    y = 2 * x**2 - 3 * x + 4
    model = PolynomialSurrogate(2).fit(x, y)
    assert_allclose(model.predict(x).mean, y, atol=1e-12)


def test_polynomial_rejects_invalid_degree_unfitted_queries_and_empty_data() -> None:
    """Invalid degrees and unavailable finite training data fail explicitly."""
    with pytest.raises(TypeError, match="nonnegative integer"):
        PolynomialSurrogate(1.5)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not been fitted"):
        PolynomialSurrogate().predict(np.array([[0.0]]))
    with pytest.raises(ValueError, match="no finite training"):
        PolynomialSurrogate(1).fit(np.array([[np.nan], [np.inf]]), np.array([1.0, 2.0]))


def test_polynomial_selection_returns_the_requested_response() -> None:
    """A selected linear output remains distinct from the quadratic output."""
    polynomial = PolynomialSurrogate(2).fit(
        np.array([[-1.0], [0.0], [1.0]]),
        np.column_stack((np.array([1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]))),
    )
    selected = predict_measures(polynomial, np.array([[0.5]]), 1)
    assert_allclose(selected.mean, [[0.5]], atol=1e-12)


def test_high_dimension_linear_model_predicts_an_affine_coordinate_response() -> None:
    """A broad coordinate vector retains first and last coordinate meaning.

    Only two coordinates vary in this analytic response fixture.
    The remaining coordinates stay zero, so the query has a determined affine response.
    """
    designs = np.zeros((3, 600))
    designs[1, 0] = 1.0
    designs[2, -1] = 1.0
    model = PolynomialSurrogate(degree=1).fit(designs, np.array([1.0, 3.0, 4.0]))
    query = np.zeros((1, 600))
    query[0, 0] = 2.0
    query[0, -1] = 3.0
    assert_allclose(model.predict(query).mean, [[14.0]], atol=1e-10)


def test_polynomial_model_applies_its_term_budget_before_fitting() -> None:
    """Model fit uses its configured term budget before feature construction."""
    model = PolynomialSurrogate(degree=3, maximum_terms=1_000)
    with pytest.raises(ValueError, match="maximum_terms"):
        model.fit(np.zeros((2, 20)), np.zeros(2))


def test_polynomial_model_applies_its_feature_byte_budget_before_fitting() -> None:
    """A quadratic in two variables has six basis terms. Eight bytes cannot hold its features."""
    design = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    model = PolynomialSurrogate(degree=2, maximum_feature_bytes=8)
    with pytest.raises(ValueError, match="maximum_feature_bytes"):
        model.fit(design, design.sum(axis=1))


def test_polynomial_feature_overflow_raises_an_owned_error_in_fit_and_predict() -> None:
    """The square of 1e200 overflows float64; fit and predict name it without NumPy warnings."""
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
    """Slope two at the largest double overflows the mean; the owned error is the only signal."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 2.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="prediction mean is not finite"):
            model.predict(np.array([[np.finfo(np.float64).max]]))


def test_constant_and_linear_bases_preserve_affine_column_meaning() -> None:
    """Coefficients 5 and (1, 2, 3, 4) evaluate to 5 and 30 at the design (2, 3, 4)."""
    sample = np.array([[2.0, 3.0, 4.0]])
    constant = polynomial_features(sample, polynomial_exponents(3, 0))
    linear = polynomial_features(sample, polynomial_exponents(3, 1))
    assert_allclose(constant @ np.array([[5.0]]), [[5.0]], atol=1e-12)
    assert_allclose(linear @ np.array([[1.0], [2.0], [3.0], [4.0]]), [[30.0]], atol=1e-12)


def test_polynomial_exponents_group_terms_by_total_degree() -> None:
    """A two-variable quadratic basis lists degree zero, then one, then two.

    Total degree is the sum of a monomial's powers.
    A monomial multiplies coordinates raised to integer powers.
    """
    np.testing.assert_array_equal(
        polynomial_exponents(2, 2),
        [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]],
    )


def test_polynomial_exponents_cover_distinct_degree_three_monomials() -> None:
    """The basis contains every two-variable cubic monomial without duplicates."""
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
    """A basis of comb(n + p, p) terms passes only within its enumeration budget."""
    # comb(3 + 1, 1) = 4 linear terms in three dimensions.
    assert polynomial_exponents(3, 1, maximum_terms=4).shape == (4, 3)
    with pytest.raises(ValueError, match="maximum_terms"):
        polynomial_exponents(3, 1, maximum_terms=3)
    # comb(20 + 3, 3) = 1771 cubic terms in twenty dimensions.
    with pytest.raises(ValueError, match="maximum_terms"):
        polynomial_exponents(20, 3, maximum_terms=1_000)


def test_features_spanning_several_tiles_match_the_monomial_definition() -> None:
    """A 1771-term basis spans several feature tiles and keeps every monomial value.

    Each feature is the product of the coordinates raised to the exponent row.
    """
    samples = np.linspace(-1.5, 2.0, 60).reshape(3, 20)
    exponents = polynomial_exponents(20, 3)
    expected = np.prod(samples[:, None, :] ** exponents[None, :, :], axis=2)
    assert_allclose(polynomial_features(samples, exponents), expected, rtol=1e-12, atol=1e-12)


def test_features_preserve_calculated_monomial_values() -> None:
    """Return the hand-calculated quadratic features of two designs."""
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
    """Exponents must be real integer powers."""
    with pytest.raises(ValueError, match="exponents"):
        polynomial_features([[2.0]], np.array([[1.0 + 0j]]))


def test_nonlinear_default_recovers_independent_quadratic_outputs() -> None:
    """The default nonlinear model recovers independent quadratic output curves."""
    x = np.linspace(-2.0, 2.0, 15)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0] + 3.0 * x[:, 0] ** 2, x[:, 0] ** 2))
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    assert_allclose(model.predict(x).mean, y, atol=1e-8)
    assert model.used_fallback == (False, False)


def test_nonlinear_numerical_failure_uses_an_explicit_linear_fallback() -> None:
    """Invalid rows are ignored, and a numerical failure falls back to 1 + 2x with a record."""
    x = np.array([[0.0], [1.0], [2.0], [np.nan]])
    y = np.array([1.0, 3.0, 5.0, 100.0])

    def broken_model(parameters: np.ndarray, designs: np.ndarray) -> np.ndarray:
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


def test_custom_nonlinear_model_requires_initial_parameters_at_construction() -> None:
    """The automatic seed describes only the default quadratic model, so construction fails.

    Construction raises the error before any fit.
    """
    with pytest.raises(ValueError, match="initial_parameters"):
        NonlinearSurrogate(model_function=lambda parameters, designs: parameters[0] * designs[:, 0])


@pytest.mark.parametrize(
    "option,token",
    [
        ({"not_an_option": 1}, "least_squares_options"),
        ({"ftol": -1}, "least_squares_options"),
        ({"method": "typo"}, "method"),
    ],
)
def test_nonlinear_rejects_invalid_least_squares_options(
    option: dict[str, object], token: str
) -> None:
    """Malformed optimizer configuration fails instead of fitting a fallback family.

    The model checks option names and tolerances, which SciPy accepts silently. SciPy
    itself rejects an invalid method, tr_solver, or loss when the fit calls it.
    """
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
    response: Callable[..., np.ndarray],
) -> None:
    """A model response must carry one real value per training row; it never falls back."""
    with pytest.raises(ValueError, match="model_function"):
        NonlinearSurrogate(model_function=response, initial_parameters=np.array([1.0])).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
        )


def test_nonlinear_refit_failure_preserves_prior_predictions() -> None:
    """A later-output failure cannot partially commit a replacement fit."""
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
    ) -> object:
        """Accept the first controlled response and reject the later output."""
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
    """Invalid callback shapes reject a refit without losing either prior output."""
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
    """An optimizer that returns four parameters for a three-parameter model is rejected.

    The default quadratic model in one dimension has three parameters. A wrong-width
    result is a callback defect, not a numerical failure, so neither failure policy
    installs it or replaces it with the linear fallback, whatever its success flag.
    """
    x = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.column_stack((1.0 + x[:, 0], 2.0 - x[:, 0]))
    model = NonlinearSurrogate(fit_failure_action=action).fit(x, y)
    previous_prediction = model.predict(x).mean.copy()
    model.optimizer = lambda residual, initial, **options: SimpleNamespace(
        success=success, x=np.zeros(initial.size + 1), message=""
    )
    with pytest.raises(ValueError, match="shape"):
        model.fit(x + 0.1, y + 0.1)
    assert_allclose(model.predict(x).mean, previous_prediction, atol=1e-10)


def test_custom_nonlinear_callback_exceptions_preserve_prior_fit_and_propagate() -> None:
    """An arbitrary collaborator RuntimeError cannot be labeled numerical fallback."""
    model = NonlinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean

    def invalid_callback(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
        raise RuntimeError("callback failure")

    model.model_function = invalid_callback
    model.initial_parameters = np.array([0.0])
    with pytest.raises(RuntimeError, match="callback"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-10)


def test_failed_initial_nonlinear_fit_remains_unfitted() -> None:
    """All-or-nothing fitting also protects the initially empty state."""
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
    """Nonlinear updates and fitted prediction functions require real inputs and results."""
    x = np.array([[-1.0], [0.0], [1.0]])
    model = NonlinearSurrogate().fit(x, [1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="real numeric"):
        model.update([[0.5 + 1j]], [0.25])
    assert_allclose(model.predict([[0.5]]).mean, [[0.25]], atol=1e-8)
    response_state = {"complex": False}

    def controlled_response(parameters: np.ndarray, designs: np.ndarray) -> np.ndarray:
        """Return a formula-based quadratic using the numeric storage type selected by the test."""
        values = parameters[0] + parameters[1] * designs[:, 0] ** 2
        return values.astype(complex) if response_state["complex"] else values

    model = NonlinearSurrogate(
        model_function=controlled_response, initial_parameters=np.array([0.0, 1.0])
    ).fit(x, [1.0, 0.0, 1.0])
    response_state["complex"] = True
    with pytest.raises(ValueError, match="real numeric"):
        model.predict([[0.5]])


def test_native_cascade_forward_topology_fit_predict_and_update() -> None:
    """Every layer receives original and preceding hidden features."""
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


def test_cascade_forward_training_is_seeded() -> None:
    """Equal options, including the seed, produce equal trained predictions."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = x**2
    first = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=100, rng=9).fit(
        x, y
    )
    second = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=100, rng=9).fit(
        x, y
    )
    assert_allclose(first.predict(x).mean, second.predict(x).mean)


def test_cascade_iteration_limit_keeps_finite_weights_and_records_the_stop() -> None:
    """Two L-BFGS-B iterations stop at the limit; the default policy keeps that network."""
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    model = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=2, rng=9).fit(
        x, x**2
    )
    assert model.fit_failure_kinds == ("convergence",)
    assert model.fit_failures[0] is not None
    assert np.all(np.isfinite(model.predict(x).mean))


def test_cascade_iteration_limit_raises_under_the_error_policy() -> None:
    """The error policy rejects a limit-stopped refit and keeps the prior network."""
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
    """An abnormal optimizer stop raises and preserves a prior network."""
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
    """Activation validation runs before a cascade refit can commit."""
    model = CascadeForwardSurrogate(hidden_layer_sizes=(2,), activation="identity").fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean
    model.activation = "missing"
    with pytest.raises(ValueError, match="activation"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-12)


def test_cascade_passes_scoped_options_to_an_injected_optimizer() -> None:
    """An injected optimizer receives optimizer_options and can select the zero network.

    With all weights zero, the network predicts the standardized mean, so a constant
    response of 1 is reproduced exactly.
    """

    def optimizer(objective: Callable, initial: np.ndarray, **options: object) -> OptimizeResult:
        """Select the all-zero formula-based network using the explicit caller control."""
        if options["options"]["zero_parameters"] is not True:  # type: ignore[index]
            raise ValueError("zero_parameters")
        parameters = np.zeros_like(initial)
        return OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)

    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(2,), optimizer=optimizer, optimizer_options={"zero_parameters": True}
    ).fit([[0.0], [1.0]], [1.0, 1.0])
    assert_allclose(model.predict([[0.25], [0.75]]).mean, [[1.0], [1.0]], atol=1e-12)


@pytest.mark.parametrize("hidden_layer_sizes,activation", [((3,), "tanh"), ((3, 2), "logistic")])
def test_cascade_analytic_gradient_matches_finite_differences(
    hidden_layer_sizes: tuple[int, ...], activation: Literal["tanh", "logistic"]
) -> None:
    """The backpropagated gradient of the training loss matches a finite-difference gradient.

    The fit passes its loss and analytic gradient to the optimizer. SciPy's ``check_grad``
    compares that gradient with forward differences at a random parameter vector. The
    two-layer case checks the cascading connections from the first hidden layer to the
    second. A nonzero L2 penalty also checks the weight-decay term of the gradient.
    """
    rng = np.random.default_rng(3)
    x = rng.uniform(-1.0, 1.0, size=(12, 2))
    y = np.column_stack((np.sin(2.0 * x[:, 0]) + x[:, 1], x[:, 0] * x[:, 1]))
    errors: list[float] = []

    def checking_optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Compare the analytic gradient with finite differences, then accept the start."""
        point = rng.normal(scale=0.5, size=initial.shape)
        gradient = objective(point)[1]
        error = check_grad(
            lambda parameters: objective(parameters)[0],
            lambda parameters: objective(parameters)[1],
            point,
        )
        errors.append(error / np.linalg.norm(gradient))
        return OptimizeResult(x=initial, fun=objective(initial)[0], success=True)

    CascadeForwardSurrogate(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        l2_regularization=0.01,
        optimizer=checking_optimizer,
    ).fit(x, y)
    assert len(errors) == 1
    # Forward differences with step 1.5e-8 leave a relative error near 1e-7.
    assert errors[0] < 1e-5


def test_cascade_standardization_retains_affine_variation_in_tiny_coordinate_units() -> None:
    """A nonconstant feature of the cascade network remains informative in tiny units.

    The cascade network divides each design column by its standard deviation, however small.
    The Gaussian process does not: it leaves a column with sample standard deviation below
    ``sqrt(eps)`` unscaled.
    ``test_design_standardization_uses_the_sample_standard_deviation`` checks that rule.
    """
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
        """Return cloneable estimator constructor settings."""
        del deep
        return {}

    def fit(self, designs: np.ndarray, measures: np.ndarray) -> QueryRejectingRegressor:
        """Accept observations without requiring prediction work."""
        del designs, measures
        return self

    def predict(self, designs: np.ndarray) -> np.ndarray:
        """Expose any unexpected query through an observable failure."""
        del designs
        raise AssertionError("estimator query was not needed")


class UncertainQueryRejectingRegressor(QueryRejectingRegressor):
    """Advertise uncertainty support while rejecting any backend prediction."""

    def predict(  # type: ignore[override]
        self, designs: np.ndarray, *, return_std: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Expose prediction work while declaring the supported uncertainty option."""
        del designs, return_std
        raise AssertionError("uncertain estimator query was not needed")


class MeanOnlyRegressor:
    """Estimator with copyable constructor settings that provides means without uncertainty."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor parameter set required for cloning."""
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
        """Raise TypeError only while computing requested uncertainty."""
        if return_std:
            raise TypeError("estimator uncertainty bug")
        return np.zeros(design_samples.shape[0])


class WrongRowsRegressor(RegressorMixin, BaseEstimator):
    """Estimator with copyable settings and deliberately wrong prediction row counts."""

    def __init__(self, delta: int = -1) -> None:
        self.delta = delta

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        """Accept observations; prediction deliberately violates row alignment."""
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return too few or too many rows under the test-controlled delta."""
        return np.zeros(max(0, x.shape[0] + self.delta))


class OffsetRegressor(RegressorMixin, BaseEstimator):
    """Estimate the mean of responses adjusted by aligned fitting metadata."""

    def fit(self, x: np.ndarray, y: np.ndarray, offset: np.ndarray) -> Self:
        """Fit a scalar adjusted mean with one offset per accepted observation."""
        self.mean = float(np.mean(y + offset))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the fitted adjusted mean at every requested design."""
        return np.full(x.shape[0], self.mean)


def test_sklearn_adapter_handles_vector_updates() -> None:
    """Vector responses fit and update the adapter to the exact response 2x + 1."""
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
            lambda: kernel_surrogate(
                parameter_space=None,
                n_components=256,
                regularization=1e-8,
                epsilon=1e-3,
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
    """Each untuned factory resolves held-out values of x² from twenty samples on [-1, 1].

    ``parameter_space=None`` fits each estimator once with the given settings. The
    random-feature kernel learner uses 256 features and weak regularization; its
    random-feature approximation explains the larger tolerance than that of an exact
    kernel solve.
    """
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    prediction = factory().fit(x, x**2).predict([[-0.75], [-0.25], [0.25], [0.75]]).mean
    assert_allclose(prediction, [[0.5625], [0.0625], [0.0625], [0.5625]], atol=tolerance, rtol=0.0)


def test_stepwise_linear_factory_recovers_affine_response() -> None:
    """The F-test adds the slope term, so the fit keeps the slope 2 and the intercept 1."""
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    model = stepwise_linear_surrogate().fit(x, 2 * x + 1)
    assert model.fitted_models[0].selected_terms_ == ((0,),)
    assert_allclose(model.predict([[-0.25], [0.75]]).mean, [[0.5], [2.5]], atol=1e-12)


def test_stepwise_selection_reproduces_the_affine_fixture() -> None:
    """Partial F-tests keep both true predictors of 1 + 2*x1 - 3*x2 on the 4-by-4 grid.

    The residuals are roundoff, so the F-statistics can also admit the interaction
    ``x1:x2`` with a roundoff-level coefficient; the training predictions stay exact
    either way.
    """
    first, second = np.meshgrid(np.arange(4.0), np.arange(4.0))
    x = np.column_stack((first.ravel(), second.ravel()))
    y = 1.0 + 2.0 * x[:, 0] - 3.0 * x[:, 1]
    model = stepwise_linear_surrogate().fit(x, y)
    terms = model.fitted_models[0].selected_terms_
    assert (0,) in terms and (1,) in terms
    assert_allclose(model.predict(x).mean[:, 0], y, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize(
    "options",
    [{"p_enter": 0.1, "p_remove": 0.05}, {"p_enter": 0.0}, {"upper": "quadratic"}],
)
def test_stepwise_rejects_thresholds_and_models_outside_their_domains(
    options: dict[str, object],
) -> None:
    """Entry must be stricter than removal, and the largest model must be supported."""
    with pytest.raises(ValueError, match=r"p_enter|upper"):
        stepwise_linear_surrogate(**options)  # type: ignore[arg-type]


def test_default_learner_factory_tunes_the_automatic_set() -> None:
    """The default tree factory runs 50 randomized 5-fold trials over ``min_samples_leaf``.

    The automatic range of ``min_samples_leaf`` is 1 to max(2, n / 2),
    which is 1 to 10 for 20 rows.
    """
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    model = regression_tree_surrogate().fit(x, x**2)
    search = model.fitted_models[0]
    candidates = search.cv_results_["params"]
    assert len(candidates) == 50
    leaves = [candidate["min_samples_leaf"] for candidate in candidates]
    assert min(leaves) >= 1 and max(leaves) <= 10
    assert search.best_params_ in candidates


def test_kernel_learner_fits_targets_within_its_epsilon_band() -> None:
    """The random-feature kernel learner keeps training residuals inside +-epsilon.

    The fixture fits
    9 values of x² on [0, 1] with the weak regularization 1e-8. The default epsilon is
    iqr(y) / 13.49. The epsilon-insensitive loss is zero inside the
    band, so a nearly unregularized fit reaches every target within it; 1e-3 covers the
    solver tolerance.
    """
    x = np.linspace(0.0, 1.0, 9)[:, None]
    y = x[:, 0] ** 2
    model = kernel_surrogate(parameter_space=None, regularization=1e-8, max_iter=100_000).fit(x, y)
    learner = model.fitted_models[0]
    lower, upper = np.percentile(y, [25.0, 75.0], method="hazen")
    assert learner.epsilon_ == pytest.approx((upper - lower) / 13.49, rel=1e-12)
    residual = model.predict(x).mean[:, 0] - y
    assert np.max(np.abs(residual)) <= learner.epsilon_ + 1e-3


def test_kernel_learner_weights_are_normalized_and_zero_weights_drop_out() -> None:
    """A common weight factor leaves the kernel fit unchanged, and zero-weight rows drop out.

    The kernel learner normalizes its observation weights to sum one and removes zero-weight
    rows before it resolves its defaults. Weights of 3 on every row therefore give the
    unweighted fit. Two extra rows with weight zero and the far response 100 change
    neither the standardization nor the default epsilon iqr(y) / 13.49. The designs
    0, 1, ..., 8 have the sample standard deviation sqrt(7.5), the standardization
    scale (divisor n - 1).
    """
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
    assert_allclose(learner.center_, [4.0], rtol=1e-12)
    assert_allclose(learner.scale_, [np.sqrt(7.5)], rtol=1e-12)
    assert learner.epsilon_ == pytest.approx(plain.fitted_models[0].epsilon_, rel=1e-15)


def test_sklearn_factory_can_search_hyperparameters() -> None:
    """Cross-validation selects a fitted model from the requested parameter grid."""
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


def test_sklearn_search_raises_when_a_candidate_setting_fails() -> None:
    """A tree depth of 0 is invalid, so the grid search raises instead of skipping it.

    scikit-learn's own default records the failed setting only as a warning and returns
    a fitted model. The wrapper sets error_score="raise" so the invalid setting is visible.
    """
    x = np.linspace(-1.0, 1.0, 18)[:, None]
    model = regression_tree_surrogate(
        random_state=0,
        parameter_space={"max_depth": [0, 1]},
        search_method="grid",
        search_options={"cv": 3},
    )
    with pytest.raises(ValueError, match="max_depth"):
        model.fit(x, x**2)


@pytest.mark.parametrize(
    "estimator,has_uncertainty",
    [(QueryRejectingRegressor(), False), (UncertainQueryRejectingRegressor(), True)],
)
def test_adapter_empty_selection_and_query_bypass_backend(
    estimator: object, has_uncertainty: bool
) -> None:
    """Zero columns and zero rows preserve their widths without estimator queries."""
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
    """The real support-vector machine backend predicts only selected output columns."""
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
    """Per-output implementations cannot truncate or enlarge a query batch."""
    model = SklearnRegressorSurrogate(WrongRowsRegressor(delta)).fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="prediction_batch"):
        model.predict(np.array([[0.0], [0.5], [1.0]]))


@pytest.mark.parametrize("operation", ["fit", "update", "predict"])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_wrapped_regression_rejects_complex_without_losing_fit(
    operation: str, imaginary: float
) -> None:
    """Complex observations are rejected before conversion and fitted state survives."""
    model = SklearnRegressorSurrogate(LinearRegression()).fit([[0.0], [1.0]], [1.0, 3.0])
    designs = np.array([[0.5 + imaginary * 1j]])
    with pytest.raises(ValueError, match="real numeric"):
        if operation == "predict":
            model.predict(designs)
        else:
            getattr(model, operation)(designs, [2.0])
    assert_allclose(model.predict([[0.5]]).mean, [[2.0]], atol=1e-12)


def test_sklearn_uncertainty_detection_does_not_mask_type_errors() -> None:
    """If uncertainty support is absent, return no deviation. Propagate estimator errors."""
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 1.0])
    mean_only = SklearnRegressorSurrogate(MeanOnlyRegressor()).fit(x, y).predict(x)
    assert mean_only.standard_deviation is None
    buggy = SklearnRegressorSurrogate(BuggyUncertaintyRegressor()).fit(x, y)
    with pytest.raises(TypeError, match="uncertainty bug"):
        buggy.predict(x)


def test_weighted_estimator_filter_and_append_preserve_observation_weights() -> None:
    """Filtered rows and appended observations share a manually calculated weighted mean."""
    model = SklearnRegressorSurrogate(LinearRegression()).fit(
        [[0.0], [0.0], [np.nan]], [0.0, 4.0, 100.0], sample_weight=np.array([1.0, 3.0, 8.0])
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    model.update([[0.0]], [0.0], sample_weight=np.array([3.0]))
    assert_allclose(model.predict([[0.0]]).mean, [[12.0 / 7.0]], atol=1e-12)
    model.update([[0.0]], [4.0])
    assert_allclose(model.predict([[0.0]]).mean, [[2.0]], atol=1e-12)


def test_pipeline_sample_weights_change_the_fitted_prediction() -> None:
    """Weights 1 and 3 on responses 0 and 4 reach the final pipeline step as mean 3."""
    pipeline = SklearnRegressorSurrogate(make_pipeline(StandardScaler(), LinearRegression()))
    pipeline.fit([[0.0], [0.0]], [0.0, 4.0], sample_weight=np.array([1.0, 3.0]))
    assert_allclose(pipeline.predict([[0.0]]).mean, [[3.0]], atol=1e-12)


def test_fit_metadata_subsets_and_appends_actual_row_payloads() -> None:
    """Row metadata remains aligned through selection and immutable concatenation."""
    policy = FitMetadataPolicy(row_metadata={"offset": np.array([10.0, 20.0, 30.0])})
    selected = policy.subset(np.array([2, 0]), 3)
    appended = selected.appended(FitMetadataPolicy(row_metadata={"offset": np.array([40.0])}))
    assert_allclose(appended.row_metadata["offset"], [30.0, 10.0, 40.0], rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="row"):
        policy.subset(np.array([0]), 2)
    with pytest.raises(ValueError, match="keys"):
        selected.appended(FitMetadataPolicy())


def test_estimator_metadata_filters_and_appends_adjusted_responses() -> None:
    """Fitting outcomes reflect metadata from the same filtered/appended rows."""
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
    """Unsupported explicit metadata is rejected instead of silently ignored."""
    model = SklearnRegressorSurrogate(LinearRegression())
    with pytest.raises(TypeError, match="unsupported_payload"):
        model.fit(
            [[0.0], [1.0]],
            [1.0, 3.0],
            fit_metadata=FitMetadataPolicy(static_options={"unsupported_payload": True}),
        )
