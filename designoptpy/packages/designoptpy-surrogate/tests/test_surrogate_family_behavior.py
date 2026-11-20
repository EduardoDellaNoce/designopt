# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test linear, polynomial, nonlinear, cascade, and estimator-based surrogate families.

Formula-based affine and quadratic responses provide expected predictions.
Controlled estimators and optimizers expose row alignment, weights, and failure handling.
A failed replacement fit must leave the earlier fitted predictions usable.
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
    """Create the native least-squares affine model.

    No inputs.

    Returns
    -------
    LinearSurrogate
        ``LinearSurrogate()``.
    """
    return LinearSurrogate()


def affine_polynomial() -> PolynomialSurrogate:
    """Create a degree-one polynomial, which spans the same affine responses.

    No inputs.

    Returns
    -------
    PolynomialSurrogate
        ``PolynomialSurrogate(degree=1)``.
    """
    return PolynomialSurrogate(degree=1)


AFFINE_FAMILIES = [
    pytest.param(linear_model, id="linear"),
    pytest.param(affine_polynomial, id="polynomial"),
]


def test_linear_multioutput_fit_and_update_recover_affine_responses() -> None:
    """Three rows determine 1 + 2a - b and a + 3b; the update keeps both exact.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent affine multioutput fitting and updates from changing exact retained
    responses.

    The design matrix spans the intercept and two coordinate terms. Both responses lie exactly in
    that span, so least squares leaves only rounding error.
    """
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.column_stack((1 + 2 * x[:, 0] - x[:, 1], x[:, 0] + 3 * x[:, 1]))
    model = LinearSurrogate().fit(x[:3], y[:3]).update(x[3:], y[3:])
    assert_allclose(model.predict(x).mean, y, atol=1e-12)


def test_linear_fit_without_intercept_recovers_a_proportional_response() -> None:
    """Disabling the intercept preserves a known slope on held-out queries.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an intercept-disabled linear model from losing its proportional-response
    slope.

    The response equals three times its coordinate. A model without an intercept contains this
    response exactly and maps zero to zero.
    """
    strict = LinearSurrogate(include_intercept=False).fit(
        np.array([[-2.0], [-1.0], [1.0], [2.0]]),
        np.array([-6.0, -3.0, 3.0, 6.0]),
    )
    assert_allclose(strict.predict([[-0.5], [4.0]]).mean[:, 0], [-1.5, 12.0])


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_fit_excludes_nonfinite_rows(factory: Callable[[], SurrogateModel]) -> None:
    """Invalid paired rows are excluded, and the retained rows determine 1 + 2x.

    Parameters
    ----------
    factory : Callable[[], SurrogateModel]
        Zero-argument constructor for the surrogate family selected by the parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent nonfinite paired rows from entering retained data or changing a finite
    affine fit.
    """
    model = factory().fit(
        np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
        np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
    )
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


@pytest.mark.parametrize("factory", AFFINE_FAMILIES)
def test_update_appends_only_finite_new_rows(factory: Callable[[], SurrogateModel]) -> None:
    """Only finite new pairs are appended, preserving previous rows and output widths.

    Parameters
    ----------
    factory : Callable[[], SurrogateModel]
        Zero-argument constructor for the surrogate family selected by the parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent updates from appending invalid rows or losing prior output association.
    """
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
    """Existing data does not turn an entirely invalid new batch into a successful update.

    Parameters
    ----------
    factory : Callable[[], SurrogateModel]
        Zero-argument constructor for the surrogate family selected by the parameter table. The
        pytest parameter table defines the paired case values.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an entirely invalid new batch from appearing to complete an update.
    """
    x = np.array([[0.0], [1.0], [2.0]])
    model = factory().fit(x, np.column_stack((1 + 2 * x[:, 0], 3 + 2 * x[:, 0])))
    with pytest.raises(ValueError, match="finite"):
        model.update(np.array([[np.nan]]), np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("factory", BUILT_IN_FAMILIES)
def test_fit_and_update_report_original_training_row_indices(
    factory: Callable[[], BuiltInSurrogate],
) -> None:
    """A fit and an update report the input rows that they kept and dropped.

    Parameters
    ----------
    factory : Callable[[], BuiltInSurrogate]
        Zero-argument constructor for the surrogate family selected by the parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fit rows ``x = [0, 1, 2, NaN, 4]`` with ``y = [1, 3, 5, 7, inf]`` keep rows 0 to 2:
    row 3 has a NaN design and row 4 an infinite response. The update rows
    ``x = [NaN, 2, 3]`` with ``y = [8, 5, inf]`` form the combined matrix
    ``[0, 1, 2, NaN, 2, 3]`` with the three retained rows. Its rows 3 and 5 are dropped, so
    the update keeps ``[0, 1, 2, 4]``. The dropped new row comes before the kept new row,
    so a record of the filtered new rows would report ``[0, 1, 2, 3]`` instead. A fresh
    model's update uses the coordinates of the rows passed to it and keeps row 1 only.

    Regression: a fitted model must say which original rows it used and which it dropped,
    also after an update.
    """
    model = factory()
    assert model.accepted_rows is None
    assert model.discarded_rows is None
    model.fit(
        np.array([[0.0], [1.0], [2.0], [np.nan], [4.0]]),
        np.array([1.0, 3.0, 5.0, 7.0, np.inf]),
    )
    assert model.accepted_rows is not None
    assert model.accepted_rows.tolist() == [0, 1, 2]
    assert model.discarded_rows == 2
    new_designs = np.array([[np.nan], [2.0], [3.0]])
    new_measures = np.array([8.0, 5.0, np.inf])
    model.update(new_designs, new_measures)
    assert model.accepted_rows is not None
    assert model.accepted_rows.tolist() == [0, 1, 2, 4]
    assert model.discarded_rows == 2
    assert_allclose(model.design_samples, [[0.0], [1.0], [2.0], [2.0]], rtol=0.0, atol=0.0)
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
    """Paired-update row counts, design widths, and output widths must match the fit.

    Parameters
    ----------
    factory : Callable[[], SurrogateModel]
        Zero-argument constructor for the surrogate family selected by the parameter table.
    designs : list[list[float]]
        Case value: ``[[2.0, 2.0], [3.0, 3.0]]``, ``[[2.0, 2.0, 2.0]]``, ``[[2.0, 2.0]]``.
    measures : list[list[float]]
        Case value: ``[[5.0, 6.0]]``, ``[[5.0]]``.
    token : str
        Case value: ``'matching rows'``, ``'dimensions'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent mismatched update rows or widths from entering an existing fit.
    """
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
    """The first update fits a model and later updates retain the response 1 + 2x.

    Parameters
    ----------
    factory : Callable[[], SurrogateModel]
        Zero-argument constructor for the surrogate family selected by the parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent first-update fitting and later appends from changing exact affine
    predictions.
    """
    model = factory()
    model.update(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([5.0]))
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


@pytest.mark.parametrize("matrix", [False, True])
def test_linear_sample_weight_forms_give_the_known_weighted_fit(matrix: bool) -> None:
    """Vector weights and a diagonal weight matrix give the same weighted linear fit.

    Parameters
    ----------
    matrix : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent vector and diagonal-matrix observation weights from producing different
    weighted fits.

    The weighted normal equations give intercept -4/11 and slope 23/11 for observations (0, 0),
    (1, 1), and (2, 4). Evaluation at 0.5 and 1.5 gives 15/22 and 61/22. A diagonal weight matrix
    defines the same squared-error objective as its weight vector.
    """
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
    """All supplied weights are validated before invalid observation rows are removed.

    Parameters
    ----------
    weights : np.ndarray
        Observation weights aligned with the current response rows. The pytest parameter table
        defines the paired case values.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid weights from disappearing during observation filtering.
    """
    with pytest.raises(ValueError, match="sample_weight"):
        LinearSurrogate().fit(
            np.array([[0.0], [np.nan], [1.0]]),
            np.array([[0.0], [2.0], [1.0]]),
            sample_weight=weights,
        )


def test_linear_rejects_a_matrix_weight_with_a_negative_direction() -> None:
    """An eigenvalue of -5e-13 exceeds the n * eps rank tolerance, so it is a negative weight.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a materially negative weight direction from passing the
    positive-semidefinite check.
    """
    with pytest.raises(ValueError, match="positive semidefinite"):
        LinearSurrogate().fit(
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[0.0], [1.0], [4.0]]),
            sample_weight=np.diag([1.0, -5e-13, 1.0]),
        )


def test_linear_matrix_weight_fits_the_symmetric_part_of_a_roundoff_asymmetry() -> None:
    """An identity with one off-diagonal entry of 3e-13 gives the identity-weight fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent harmless matrix roundoff asymmetry from changing the symmetric weighted fit.

    For every real residual vector r, r.T @ W @ r equals the quadratic form of (W + W.T)/2. Tiny
    accepted asymmetry must not change that objective.
    """
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[0.0], [1.0], [4.0]])
    weights = np.eye(3)
    weights[0, 1] = 3e-13
    weighted = LinearSurrogate().fit(x, y, sample_weight=weights)
    unweighted = LinearSurrogate().fit(x, y)
    assert_allclose(weighted.predict(x).mean, unweighted.predict(x).mean, atol=1e-10)


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_positive_matrix_weight_scale_preserves_affine_predictions(scale: float) -> None:
    """Any finite positive weight scale describes the same least-squares fit.

    Parameters
    ----------
    scale : float
        Case value: ``1e-30``, ``1.0``, ``1e+30``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent positive matrix-weight rescaling from changing affine predictions.

    Multiplying every weight by one positive constant multiplies the entire squared-error
    objective. Its minimizing coefficients therefore stay unchanged.
    """
    x = np.array([[0.0], [1.0], [2.0]])
    model = LinearSurrogate().fit(x, 1.25 + 2 * x, sample_weight=scale * np.eye(3))
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.25]], atol=1e-12)


@pytest.mark.parametrize("matrix", [False, True])
def test_weighted_update_keeps_raw_observations_and_weights_associated(matrix: bool) -> None:
    """Filtering an invalid new row cannot shift the next observation's weight.

    Parameters
    ----------
    matrix : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent filtered update rows from shifting another observation's weight.

    Removing the invalid row leaves weights 1, 1, and 2 for the observations at 0, 1, and 2.
    Their fitted intercept is -4/11 and slope is 23/11.
    """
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
    """Weights for the combined observations can exclude an appended outlier.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent combined update weights from failing to exclude a zero-weight outlier.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
    model.update(np.array([[2.0]]), np.array([100.0]), sample_weight=np.array([1.0, 1.0, 0.0]))
    assert_allclose(model.predict(np.array([[3.0]])).mean, [[7.0]], atol=1e-10)


def test_invalid_weighted_update_preserves_the_prior_linear_predictions() -> None:
    """A rejected combined weight vector never changes the existing fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a rejected weighted update from changing the prior linear fit.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    with pytest.raises(ValueError, match="sample_weight"):
        model.update(np.array([[2.0]]), np.array([[5.0]]), sample_weight=np.array([1.0, -1.0, 1.0]))
    assert_allclose(model.predict(np.array([[0.5], [1.5]])).mean, [[2.0], [4.0]], atol=1e-12)


def test_linear_pending_intercept_change_survives_a_failed_refit() -> None:
    """A pending intercept change cannot corrupt predictions when the refit has no data.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent pending intercept settings from changing predictions after an unsuccessful
    refit.
    """
    x = np.array([[0.0], [0.5], [1.0]])
    linear = LinearSurrogate().fit(x, x + 1)
    baseline = linear.predict(x).mean.copy()
    linear.include_intercept = False
    with pytest.raises(ValueError):
        linear.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(linear.predict(x).mean, baseline, atol=1e-12)


def test_polynomial_recovers_quadratic() -> None:
    """Five samples of 2x² - 3x + 4 determine the degree-two fit exactly.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent degree-two polynomial fitting from losing a determined quadratic response.

    The degree-two basis contains the constant, linear, and squared terms of the sampled
    response. Five distinct samples determine those three coefficients.
    """
    x = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
    y = 2 * x**2 - 3 * x + 4
    model = PolynomialSurrogate(2).fit(x, y)
    assert_allclose(model.predict(x).mean, y, atol=1e-12)


def test_polynomial_rejects_invalid_degree_unfitted_queries_and_empty_data() -> None:
    """Invalid degrees and unavailable finite training data fail explicitly.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid degrees or unavailable finite data from producing an apparently
    fitted polynomial.
    """
    with pytest.raises(TypeError, match="nonnegative integer"):
        PolynomialSurrogate(1.5)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not been fitted"):
        PolynomialSurrogate().predict(np.array([[0.0]]))
    with pytest.raises(ValueError, match="no finite training"):
        PolynomialSurrogate(1).fit(np.array([[np.nan], [np.inf]]), np.array([1.0, 2.0]))


def test_polynomial_selection_returns_the_requested_response() -> None:
    """A selected linear output remains distinct from the quadratic output.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent polynomial output selection from returning the wrong response column.
    """
    polynomial = PolynomialSurrogate(2).fit(
        np.array([[-1.0], [0.0], [1.0]]),
        np.column_stack((np.array([1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]))),
    )
    selected = predict_measures(polynomial, np.array([[0.5]]), 1)
    assert_allclose(selected.mean, [[0.5]], atol=1e-12)


def test_high_dimension_linear_model_predicts_an_affine_coordinate_response() -> None:
    """A broad coordinate vector retains first and last coordinate meaning.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Only two coordinates vary in this analytic response fixture. The remaining coordinates stay
    zero, so the query has a determined affine response.

    Regression: Prevent broad design vectors from losing the first and last coordinate's affine
    contribution.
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
    """Model fit uses its configured term budget before feature construction.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent polynomial fitting from allocating terms above its configured term budget.

    A total-degree polynomial in d coordinates and degree p has comb(d + p, p) terms. The budget
    bounds that count before enumeration.
    """
    model = PolynomialSurrogate(degree=3, maximum_terms=1_000)
    with pytest.raises(ValueError, match="maximum_terms"):
        model.fit(np.zeros((2, 20)), np.zeros(2))


def test_polynomial_model_applies_its_feature_byte_budget_before_fitting() -> None:
    """A quadratic in two variables has six basis terms. Eight bytes cannot hold its features.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent polynomial fitting from allocating features above its configured byte
    budget.

    Each double-precision feature requires eight bytes. A feature matrix with n samples and t
    terms therefore requires 8*n*t bytes.
    """
    design = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    model = PolynomialSurrogate(degree=2, maximum_feature_bytes=8)
    with pytest.raises(ValueError, match="maximum_feature_bytes"):
        model.fit(design, design.sum(axis=1))


def test_polynomial_feature_overflow_raises_an_owned_error_in_fit_and_predict() -> None:
    """The square of 1e200 overflows float64; fit and predict name it without NumPy warnings.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent polynomial feature overflow from escaping as warnings or nonfinite fit and
    query values.
    """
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
    """Slope two at the largest double overflows the mean; the owned error is the only signal.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent linear prediction overflow from escaping without the model's named error.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 2.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="prediction mean is not finite"):
            model.predict(np.array([[np.finfo(np.float64).max]]))


def test_constant_and_linear_bases_preserve_affine_column_meaning() -> None:
    """Coefficients 5 and (1, 2, 3, 4) evaluate to 5 and 30 at the design (2, 3, 4).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent constant or linear basis columns from changing their coefficient meaning.

    A constant basis contributes its coefficient once. A linear basis prepends that constant
    before the original coordinate columns.
    """
    sample = np.array([[2.0, 3.0, 4.0]])
    constant = polynomial_features(sample, polynomial_exponents(3, 0))
    linear = polynomial_features(sample, polynomial_exponents(3, 1))
    assert_allclose(constant @ np.array([[5.0]]), [[5.0]], atol=1e-12)
    assert_allclose(linear @ np.array([[1.0], [2.0], [3.0], [4.0]]), [[30.0]], atol=1e-12)


def test_polynomial_exponents_group_terms_by_total_degree() -> None:
    """A two-variable quadratic basis lists degree zero, then one, then two.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Total degree is the sum of a monomial's powers. A monomial multiplies coordinates raised to
    integer powers.

    Regression: Prevent quadratic exponent enumeration from changing total-degree order.
    """
    np.testing.assert_array_equal(
        polynomial_exponents(2, 2),
        [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]],
    )


def test_polynomial_exponents_cover_distinct_degree_three_monomials() -> None:
    """The basis contains every two-variable cubic monomial without duplicates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent cubic exponent enumeration from omitting or duplicating monomials.
    """
    exponents = polynomial_exponents(2, 3)
    assert np.unique(exponents, axis=0).shape == exponents.shape
    exact_degree = exponents[np.sum(exponents, axis=1) == 3]
    exact_degree = exact_degree[np.argsort(exact_degree[:, 0])]
    np.testing.assert_array_equal(exact_degree, [[0, 3], [1, 2], [2, 1], [3, 0]])


def test_high_dimension_basis_covers_monomials_with_bounded_total_degree() -> None:
    """A 20-dimensional cubic basis has comb(23, 3) = 1771 terms of degree at most three.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent high-dimensional exponent enumeration from omitting bounded-total-degree
    terms.
    """
    exponents = polynomial_exponents(20, 3)
    assert exponents.shape == (1771, 20)
    assert np.all(np.sum(exponents, axis=1) <= 3)


def test_term_budget_rejects_a_larger_basis_before_enumeration() -> None:
    """A basis of comb(n + p, p) terms passes only within its enumeration budget.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent oversized polynomial bases from being enumerated before the term-budget
    check.
    """
    # comb(3 + 1, 1) = 4 linear terms in three dimensions.
    assert polynomial_exponents(3, 1, maximum_terms=4).shape == (4, 3)
    with pytest.raises(ValueError, match="maximum_terms"):
        polynomial_exponents(3, 1, maximum_terms=3)
    # comb(20 + 3, 3) = 1771 cubic terms in twenty dimensions.
    with pytest.raises(ValueError, match="maximum_terms"):
        polynomial_exponents(20, 3, maximum_terms=1_000)


def test_features_spanning_several_tiles_match_the_monomial_definition() -> None:
    """A 1771-term basis spans several feature tiles and keeps every monomial value.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each feature is the product of the coordinates raised to the exponent row.

    Regression: Prevent feature tiling from changing monomial values.
    """
    samples = np.linspace(-1.5, 2.0, 60).reshape(3, 20)
    exponents = polynomial_exponents(20, 3)
    expected = np.prod(samples[:, None, :] ** exponents[None, :, :], axis=2)
    assert_allclose(polynomial_features(samples, exponents), expected, rtol=1e-12, atol=1e-12)


def test_features_preserve_calculated_monomial_values() -> None:
    """Return the hand-calculated quadratic features of two designs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent quadratic feature construction from changing products, powers, or signs.
    """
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
    """Exponents must be real integer powers.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex exponents from being silently converted to real powers.
    """
    with pytest.raises(ValueError, match="exponents"):
        polynomial_features([[2.0]], np.array([[1.0 + 0j]]))


def test_nonlinear_default_recovers_independent_quadratic_outputs() -> None:
    """The default nonlinear model recovers independent quadratic output curves.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the default nonlinear model from coupling independent quadratic outputs.
    """
    x = np.linspace(-2.0, 2.0, 15)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0] + 3.0 * x[:, 0] ** 2, x[:, 0] ** 2))
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    assert_allclose(model.predict(x).mean, y, atol=1e-8)
    assert model.used_fallback == (False, False)


def test_nonlinear_default_fit_reaches_the_quadratic_least_squares_solution() -> None:
    """The default quadratic fit equals the linear least-squares solution to rounding accuracy.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The default model ``[1, x, x**2] @ beta`` is linear in ``beta``, so the squared-residual
    minimizer is the least-squares solution of that design matrix. The response is not
    quadratic, so the residuals do not vanish. The fit gives the optimizer the exact constant
    Jacobian, so it reaches the solution within 1e-12. A finite-difference Jacobian stops about
    4e-10 away on these data.

    Regression: Prevent the default nonlinear fit from losing its exact Jacobian and stopping at
    the finite-difference accuracy.
    """
    x = np.column_stack((np.linspace(-2.0, 2.0, 30), np.cos(np.arange(30.0))))
    y = np.sin(x[:, 0]) + 0.3 * np.cos(3.0 * x[:, 1])
    design = np.column_stack((np.ones(30), x, x**2))
    expected = np.linalg.lstsq(design, y, rcond=None)[0]
    model = NonlinearSurrogate(fit_failure_action="error").fit(x, y)
    assert_allclose(model.parameters[0], expected, rtol=0.0, atol=1e-12)


def test_nonlinear_numerical_failure_uses_an_explicit_linear_fallback() -> None:
    """Invalid rows are ignored, and a numerical failure falls back to 1 + 2x with a record.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent recognized nonlinear numerical failures from losing explicit linear-fallback
    evidence.
    """
    x = np.array([[0.0], [1.0], [2.0], [np.nan]])
    y = np.array([1.0, 3.0, 5.0, 100.0])

    def broken_model(parameters: np.ndarray, designs: np.ndarray) -> Never:
        """Raise FloatingPointError to simulate a recognized numerical response failure.

        Parameters
        ----------
        parameters : np.ndarray
            Real parameter vector accepted by the controlled nonlinear response callback.
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Never
            Does not return. Raises FloatingPointError when invoked.

        Raises
        ------
        FloatingPointError
            The deliberate failure occurs whenever this callback is invoked.
        """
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
    """Each output's inferred seed and linear fallback come from that output's own data.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The outputs ``1 + 2x`` and ``3 - x`` are exactly linear, so their intercept-plus-linear
    least-squares fits are ``[1, 2]`` and ``[3, -1]``. The inferred seed starts with these
    coefficients. The optimizer never converges, so both outputs use the linear fallback, which
    is the same fit.

    Regression: Prevent the shared multi-output seed solve from giving an output the seed or the
    fallback of another output.
    """
    x = np.linspace(-1.0, 2.0, 6)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0], 3.0 - x[:, 0]))
    seeds: list[np.ndarray] = []

    def failing_optimizer(
        residual: Callable[[np.ndarray], np.ndarray], initial: np.ndarray, **options: object
    ) -> SimpleNamespace:
        """Record the seed and report nonconvergence.

        Parameters
        ----------
        residual : Callable[[np.ndarray], np.ndarray]
            Residual callback of one output; not evaluated.
        initial : np.ndarray
            Inferred seed of the output, recorded in ``seeds``.
        **options : object
            Least-squares options; unused.

        Returns
        -------
        SimpleNamespace
            ``SimpleNamespace(success=False, x=initial.copy(), message='controlled stop')``.
        """
        del residual, options
        seeds.append(initial.copy())
        return SimpleNamespace(success=False, x=initial.copy(), message="controlled stop")

    model = NonlinearSurrogate(optimizer=failing_optimizer).fit(x, y)
    assert_allclose([seed[:2] for seed in seeds], [[1.0, 2.0], [3.0, -1.0]], atol=1e-12)
    assert model.used_fallback == (True, True)
    assert model.fit_failure_kinds == ("convergence", "convergence")
    assert_allclose(model.parameters, [[1.0, 2.0], [3.0, -1.0]], atol=1e-12)


def test_custom_nonlinear_model_requires_initial_parameters_at_construction() -> None:
    """The automatic seed describes only the default quadratic model, so construction fails.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The constructor raises ``ValueError`` for this configuration, before any fit.

    Regression: Prevent custom nonlinear responses from using an unrelated automatic quadratic
    parameter seed.
    """
    with pytest.raises(ValueError, match="initial_parameters"):
        NonlinearSurrogate(model_function=lambda parameters, designs: parameters[0] * designs[:, 0])


def test_constant_nonlinear_model_with_explicit_parameters_fits_designs_without_columns() -> None:
    """A constant custom model with explicit parameters fits a design matrix of shape (3, 0).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The model returns its single parameter for every design, so it needs no design column.
    The least-squares fit of the constant responses 2 gives the parameter 2.

    Regression: The fit computed the design spread of the inferred seed also for explicit
    initial parameters, and the spread of zero columns raised ``ValueError``.
    """
    model = NonlinearSurrogate(
        model_function=lambda parameters, designs: np.full(designs.shape[0], parameters[0]),
        initial_parameters=np.array([0.0]),
    ).fit(np.empty((3, 0)), np.array([2.0, 2.0, 2.0]))
    assert model.used_fallback == (False,)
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
    """Malformed optimizer configuration fails instead of fitting a fallback family.

    Parameters
    ----------
    option : dict[str, str | float]
        Case value: ``{'not_an_option': 1}``, ``{'ftol': -1}``, ``{'method': 'typo'}``.
    token : str
        Case value: ``'least_squares_options'``, ``'method'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The model checks option names and tolerances, which SciPy accepts silently. SciPy itself rejects
    an invalid method, tr_solver, or loss when the fit calls it.

    Regression: Prevent malformed least-squares settings from being concealed by a fallback fit.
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
    response: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> None:
    """A model response must carry one real value per training row; it never falls back.

    Parameters
    ----------
    response : Callable[[np.ndarray, np.ndarray], np.ndarray]
        Callback returning complex, nonnumeric, or wrongly shaped response values.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed nonlinear callback responses from becoming accepted fits or
    fallback models.
    """
    with pytest.raises(ValueError, match="model_function"):
        NonlinearSurrogate(model_function=response, initial_parameters=np.array([1.0])).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
        )


def test_nonlinear_refit_failure_preserves_prior_predictions() -> None:
    """A later-output failure cannot partially commit a replacement fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a later-output refit failure from partially replacing the previous nonlinear
    model.
    """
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
        """Accept the first controlled response and reject the later output.

        Parameters
        ----------
        residual : Callable[[np.ndarray], np.ndarray]
            Callback returning the response residual vector at a nonlinear parameter vector.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        SimpleNamespace
            ``SimpleNamespace(success=True, x=initial.copy(), message='')``, using the controlled
            values described above.
        """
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
    """Invalid callback shapes reject a refit without losing either prior output.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed nonlinear refit shapes from replacing either previous output.
    """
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

    Parameters
    ----------
    action : Literal['fallback', 'error']
        Case value: ``'fallback'``, ``'error'``.
    success : bool
        Case value: ``True``, ``False``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The default quadratic model in one dimension has three parameters. A wrong-width result is a
    callback defect, not a numerical failure, so neither failure policy installs it or replaces it
    with the linear fallback, whatever its success flag.

    Regression: Prevent wrong-width optimizer results from installing invalid parameters or
    triggering numerical fallback.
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
    """An arbitrary collaborator RuntimeError cannot be labeled numerical fallback.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent arbitrary nonlinear callback errors from being hidden or replacing a
    previous fit.
    """
    model = NonlinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0], [3.0], [5.0]])
    )
    before = model.predict(np.array([[0.5]])).mean

    def invalid_callback(beta: np.ndarray, x: np.ndarray) -> Never:
        """Raise RuntimeError to simulate a callback defect outside numerical recovery.

        Parameters
        ----------
        beta : np.ndarray
            Real nonlinear parameter vector; the deliberate failure callback does not inspect it.
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.

        Returns
        -------
        Never
            Does not return. Raises RuntimeError when invoked.

        Raises
        ------
        RuntimeError
            The deliberate failure occurs whenever this callback is invoked.
        """
        raise RuntimeError("callback failure")

    model.model_function = invalid_callback
    model.initial_parameters = np.array([0.0])
    with pytest.raises(RuntimeError, match="callback"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, before, atol=1e-10)


def test_failed_initial_nonlinear_fit_remains_unfitted() -> None:
    """All-or-nothing fitting also protects the initially empty state.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent failed initial nonlinear fitting from leaving an apparently fitted model.
    """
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
    """Nonlinear updates and fitted prediction functions require real inputs and results.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex nonlinear updates or predictions from being silently converted while
    preserving the prior fit.
    """
    x = np.array([[-1.0], [0.0], [1.0]])
    model = NonlinearSurrogate().fit(x, [1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="real numeric"):
        model.update([[0.5 + 1j]], [0.25])
    assert_allclose(model.predict([[0.5]]).mean, [[0.25]], atol=1e-8)
    response_state = {"complex": False}

    def controlled_response(parameters: np.ndarray, designs: np.ndarray) -> np.ndarray:
        """Return a formula-based quadratic using the numeric storage type selected by the test.

        Parameters
        ----------
        parameters : np.ndarray
            Real parameter vector accepted by the controlled nonlinear response callback.
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``values.astype(complex) if response_state['complex'] else values``, using the
            controlled values described above.
        """
        values = parameters[0] + parameters[1] * designs[:, 0] ** 2
        return values.astype(complex) if response_state["complex"] else values

    model = NonlinearSurrogate(
        model_function=controlled_response, initial_parameters=np.array([0.0, 1.0])
    ).fit(x, [1.0, 0.0, 1.0])
    response_state["complex"] = True
    with pytest.raises(ValueError, match="real numeric"):
        model.predict([[0.5]])


def test_native_cascade_forward_topology_fit_predict_and_update() -> None:
    """Every layer receives original and preceding hidden features.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent cascade connections, output widths, or updates from losing the trained
    response.
    """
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
    """A validation division returns the network of the lowest validation loss.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The 40 noisy rows of ``sin(3 x)`` hold out ``floor(0.25 * 40 + 0.5) = 10`` rows. With
    ``standardize_outputs=False``, the validation loss ``0.5 * sum(r**2) / 10`` is in response
    units, so it equals half the mean squared prediction error of the returned network on
    the held-out rows. The patience rule stops after 3 recorded iterates without a new
    lowest loss, so the last 3 losses follow the best one. Such a stop is regular, so it
    records no fit failure. The division comes from the seeded random source, so a second
    fit holds out the same rows.

    Regression: validation early stopping must return the best-validation network and report
    why it stopped.
    """
    x = np.linspace(0.0, 1.0, 40)[:, None]
    y = np.sin(3.0 * x[:, 0]) + 0.3 * np.random.default_rng(1).standard_normal(40)

    def network() -> CascadeForwardSurrogate:
        """Create the validated cascade network of this test.

        No inputs.

        Returns
        -------
        CascadeForwardSurrogate
            Twenty hidden units, unstandardized outputs, a quarter of the rows held out, and
            patience 3.
        """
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
    assert rows.size == 10
    assert np.all(np.diff(rows) > 0) and rows[0] >= 0 and rows[-1] < 40
    assert model.best_validation_loss == np.min(losses[np.isfinite(losses)])
    assert losses[best] == model.best_validation_loss
    if model.validation_stopped:
        assert losses.size - 1 - best == 3
        assert model.fit_failures == (None,)
    prediction = model.predict(x[rows]).mean[:, 0]
    assert_allclose(
        0.5 * np.mean((prediction - y[rows]) ** 2), model.best_validation_loss, rtol=1e-10
    )
    second = network().fit(x, y)
    assert second.validation_rows is not None
    np.testing.assert_array_equal(second.validation_rows, rows)


def test_cascade_validation_fraction_needs_a_training_row() -> None:
    """A division without a training row fails before the optimizer runs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two accepted rows with the fraction 0.8 hold out ``floor(0.8 * 2 + 0.5) = 2`` rows, so no
    row is left to train. The fraction 0.6 would hold out ``floor(1.7) = 1`` row and is valid.
    Fractions outside ``[0, 1)`` and NaN are rejected at construction, and a Boolean is not
    a fraction.

    Regression: a division without training rows must fail before work.
    """
    calls: list[int] = []

    def optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Record a call; the test expects none.

        Parameters
        ----------
        objective : Callable[[np.ndarray], tuple[float, np.ndarray]]
            Training loss and gradient.
        initial : np.ndarray
            Start vector.
        **options : object
            Optimizer keywords.

        Returns
        -------
        OptimizeResult
            The start vector as a successful result.
        """
        calls.append(1)
        return OptimizeResult(x=initial, fun=objective(initial)[0], success=True)

    model = CascadeForwardSurrogate(
        hidden_layer_sizes=(2,), validation_fraction=0.8, optimizer=optimizer
    )
    with pytest.raises(ValueError, match="validation_fraction leaves no training row"):
        model.fit([[0.0], [1.0]], [0.0, 1.0])
    assert calls == []
    for fraction in (1.0, -0.1, np.nan):
        with pytest.raises(ValueError, match=r"validation_fraction must be finite and lie in"):
            CascadeForwardSurrogate(validation_fraction=fraction)
    with pytest.raises(TypeError, match="validation_fraction"):
        CascadeForwardSurrogate(validation_fraction=True)


def test_cascade_forward_training_is_seeded() -> None:
    """Equal options, including the seed, produce equal trained predictions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent identical cascade seeds and options from producing different predictions.
    """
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
    """Row blocks of three rows predict the one-batch values within rounding.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: A block-wise prediction lost, reordered, or misaligned rows of the last
    partial block, or a nonpositive block size was accepted.

    Ten query rows give three full blocks and one partial block. Each row is predicted
    independently, so only the rounding of the block matrix products can differ.
    """
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    y = np.column_stack((x[:, 0] ** 2, np.sin(2.0 * x[:, 0])))
    model = CascadeForwardSurrogate(hidden_layer_sizes=(3, 2), maximum_iterations=50, rng=9).fit(
        x, y
    )
    query = np.linspace(-0.95, 0.95, 10)[:, None]
    one_batch = model.predict(query).mean
    model.prediction_block_rows = 3
    assert_allclose(model.predict(query).mean, one_batch, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="prediction_block_rows"):
        CascadeForwardSurrogate(prediction_block_rows=0)


@pytest.mark.parametrize("warm_start", [False, True])
def test_cascade_warm_start_begins_the_update_at_the_fitted_weights(warm_start: bool) -> None:
    """An update that cannot move keeps the fitted weights only with the warm start.

    Parameters
    ----------
    warm_start : bool
        Case value: ``False`` (random start) or ``True`` (fitted weights).

    Returns
    -------
    None
        No return value.

    Notes
    -----
    After a real fit, the update optimizer returns its start unchanged. The updated
    weights therefore equal the start of the update: the fitted weights with the warm
    start, and the seeded Glorot start without it, which differs from a fitted network.

    Regression: Prevent the warm start from ignoring the fitted weights, or the default
    update from leaving its documented random start.
    """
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
        """Return the start parameters as an accepted optimizer result.

        Parameters
        ----------
        objective : callable
            Loss and gradient of the network parameters.
        parameters : np.ndarray
            Start parameter vector of the fit.
        **options : object
            Ignored SciPy controls.

        Returns
        -------
        OptimizeResult
            ``OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)``.
        """
        return OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)

    model.optimizer = unchanged_start
    model.update(np.array([[0.1]]), np.array([[0.01, np.sin(0.2)]]))
    updated = (*model.hidden_weights, *model.hidden_biases)
    same = all(np.array_equal(left, right) for left, right in zip(fitted, updated, strict=True))
    assert same is warm_start


def test_cascade_default_update_applies_an_overridden_subclass_fit() -> None:
    """The default update refits through a subclass override of ``fit``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The injected optimizer returns zero weights, so the base network predicts the
    response mean 0. The subclass ``fit`` adds 1 to the standardized output bias, so its
    network predicts 1. The update must keep that subclass calibration.

    Regression: Prevent the default ``update`` from bypassing an overridden ``fit``.
    """

    def zero_weights(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        parameters: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Return the zero network as an accepted optimizer result.

        Parameters
        ----------
        objective : callable
            Loss and gradient of the network parameters.
        parameters : np.ndarray
            Start parameter vector of the fit.
        **options : object
            Ignored SciPy controls.

        Returns
        -------
        OptimizeResult
            ``OptimizeResult(x=0, fun=objective(0)[0], success=True)``.
        """
        zero = np.zeros_like(parameters)
        return OptimizeResult(x=zero, fun=objective(zero)[0], success=True)

    class ShiftedCascade(CascadeForwardSurrogate):
        """Cascade network whose ``fit`` adds 1 to the standardized output bias."""

        def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> Self:
            """Fit the base network, then shift its output bias by 1.

            Parameters
            ----------
            design_samples : np.ndarray
                Training designs with one row per sample.
            measures : np.ndarray
                Training responses with one row per sample.

            Returns
            -------
            Self
                This fitted, shifted network.
            """
            super().fit(design_samples, measures)
            assert self.output_bias is not None
            self.output_bias = self.output_bias + 1.0
            return self

    model = ShiftedCascade(hidden_layer_sizes=(2,), optimizer=zero_weights).fit(
        np.array([[0.0], [1.0]]), np.array([[0.0], [0.0]])
    )
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[1.0]])
    model.update(np.array([[0.5]]), np.array([[0.0]]))
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[1.0]])


def test_cascade_iteration_limit_keeps_finite_weights_and_records_the_stop() -> None:
    """Two L-BFGS-B iterations stop at the limit; the default policy keeps that network.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent accepted cascade iteration limits from losing finite weights or convergence
    diagnostics.
    """
    x = np.linspace(-1.0, 1.0, 9)[:, None]
    model = CascadeForwardSurrogate(hidden_layer_sizes=(3,), maximum_iterations=2, rng=9).fit(
        x, x**2
    )
    assert model.fit_failure_kinds == ("convergence",)
    assert model.fit_failures[0] is not None
    assert np.all(np.isfinite(model.predict(x).mean))


def test_cascade_iteration_limit_raises_under_the_error_policy() -> None:
    """The error policy rejects a limit-stopped refit and keeps the prior network.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the strict cascade policy from replacing the prior model after an iteration
    limit.
    """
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
    """An abnormal optimizer stop raises and preserves a prior network.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an abnormal cascade optimizer stop from committing partial model state.
    """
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
    """Activation validation runs before a cascade refit can commit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid pending activation settings from replacing a usable cascade model.
    """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With all weights zero, the network predicts the standardized mean, so a constant response of 1
    is reproduced exactly.

    Regression: Prevent scoped cascade optimizer options from being dropped or changing the
    controlled zero network.
    """

    def optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Select the all-zero formula-based network using the explicit caller control.

        Parameters
        ----------
        objective : Callable[[np.ndarray], tuple[float, np.ndarray]]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        OptimizeResult
            ``OptimizeResult(x=parameters, fun=objective(parameters)[0], success=True)``, using the
            controlled values described above.
        """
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

    Parameters
    ----------
    hidden_layer_sizes : tuple[int, ...]
        Case value: ``(3,)``, ``(3, 2)``.
    activation : Literal['tanh', 'logistic']
        Case value: ``'tanh'``, ``'logistic'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fit passes its loss and analytic gradient to the optimizer. SciPy's ``check_grad`` compares
    that gradient with forward differences at a random parameter vector. The two-layer case checks
    the cascading connections from the first hidden layer to the second. A nonzero L2 penalty also
    checks the weight-decay term of the gradient.

    Regression: Prevent cascade backpropagation or regularization gradients from differing from
    finite differences.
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
        """Compare the analytic gradient with finite differences, then accept the start.

        Parameters
        ----------
        objective : Callable[[np.ndarray], tuple[float, np.ndarray]]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        OptimizeResult
            ``OptimizeResult(x=initial, fun=objective(initial)[0], success=True)``, using the
            controlled values described above.
        """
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


def test_cascade_without_penalty_accepts_a_weight_whose_square_overflows() -> None:
    """With zero L2 regularization, a weight of 1e200 gives the finite data loss.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The training objective formed the squared-weight penalty also at zero
    regularization. The square of 1e200 overflows, ``0 * inf`` is NaN, and the fit failed.

    Two zero designs and zero responses make every prediction and residual zero. The
    parameter vector of one hidden unit holds only the hidden input weight 1e200, so the
    data loss is 0 and every gradient entry is finite.
    """
    evaluations: list[tuple[float, np.ndarray]] = []

    def large_weight_optimizer(
        objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
        initial: np.ndarray,
        **options: object,
    ) -> OptimizeResult:
        """Return a parameter vector whose first entry, the hidden input weight, is 1e200.

        Parameters
        ----------
        objective : Callable[[np.ndarray], tuple[float, np.ndarray]]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector; only its shape is used.
        **options : object
            Keyword settings of the fit; ignored.

        Returns
        -------
        OptimizeResult
            ``OptimizeResult(x=parameters, fun=loss, success=True)`` at the large weight.
        """
        del options
        parameters = np.zeros_like(initial)
        parameters[0] = 1e200
        loss, gradient = objective(parameters)
        evaluations.append((loss, gradient))
        return OptimizeResult(x=parameters, fun=loss, success=True)

    model = CascadeForwardSurrogate(hidden_layer_sizes=(1,), optimizer=large_weight_optimizer).fit(
        np.zeros((2, 1)), np.zeros(2)
    )
    assert len(evaluations) == 1
    loss, gradient = evaluations[0]
    assert loss == 0.0
    assert np.all(np.isfinite(gradient))
    assert model.fit_failures == (None,)


def test_cascade_standardization_retains_affine_variation_in_tiny_coordinate_units() -> None:
    """A nonconstant feature of the cascade network remains informative in tiny units.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cascade network divides each design column by its standard deviation, however small. The
    Gaussian process does not: it leaves a column with sample standard deviation below
    ``sqrt(eps)`` unscaled.
    ``test_design_standardization_uses_the_sample_standard_deviation`` checks that rule.

    Regression: Prevent tiny but varying coordinate units from being treated as constant cascade
    inputs.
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
        """Return cloneable estimator constructor settings.

        Parameters
        ----------
        deep : bool, default=True
            Estimator clone-protocol flag; these parameter-free fixtures ignore it.

        Returns
        -------
        dict[str, object]
            ``{}``.
        """
        del deep
        return {}

    def fit(self, designs: np.ndarray, measures: np.ndarray) -> QueryRejectingRegressor:
        """Accept observations without requiring prediction work.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.
        measures : np.ndarray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        QueryRejectingRegressor
            This instance after accepting the supplied observations.
        """
        del designs, measures
        return self

    def predict(self, designs: np.ndarray) -> Never:
        """Expose any unexpected query through an observable failure.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Never
            Does not return. Raises AssertionError when invoked.

        Raises
        ------
        AssertionError
            The deliberate failure occurs whenever this callback is invoked.
        """
        del designs
        raise AssertionError("estimator query was not needed")


class UncertainQueryRejectingRegressor(QueryRejectingRegressor):
    """Advertise uncertainty support while rejecting any backend prediction."""

    def predict(  # type: ignore[override]
        self, designs: np.ndarray, *, return_std: bool = False
    ) -> Never:
        """Expose prediction work while declaring the supported uncertainty option.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.
        return_std : bool, default=False
            Whether the estimator caller requests predictive standard deviations.

        Returns
        -------
        Never
            Does not return. Raises AssertionError when invoked.

        Raises
        ------
        AssertionError
            The deliberate failure occurs whenever this callback is invoked.
        """
        del designs, return_std
        raise AssertionError("uncertain estimator query was not needed")


class MeanOnlyRegressor:
    """Estimator with copyable constructor settings that provides means without uncertainty."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the empty constructor parameter set required for cloning.

        Parameters
        ----------
        deep : bool, default=True
            Estimator clone-protocol flag; these parameter-free fixtures ignore it.

        Returns
        -------
        dict[str, object]
            ``{}``.
        """
        del deep
        return {}

    def fit(self, design_samples: np.ndarray, measures: np.ndarray) -> MeanOnlyRegressor:
        """Accept training data.

        Parameters
        ----------
        design_samples : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.
        measures : np.ndarray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        MeanOnlyRegressor
            This instance after accepting the supplied observations.
        """
        del design_samples, measures
        return self

    def predict(self, design_samples: np.ndarray) -> np.ndarray:
        """Return a zero mean per query row.

        Parameters
        ----------
        design_samples : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``np.zeros(design_samples.shape[0])``.
        """
        return np.zeros(design_samples.shape[0])


class BuggyUncertaintyRegressor(MeanOnlyRegressor):
    """Estimator with a deliberate error in its uncertainty calculation."""

    def predict(  # type: ignore[override]
        self, design_samples: np.ndarray, *, return_std: bool = False
    ) -> np.ndarray:
        """Raise TypeError only while computing requested uncertainty.

        Parameters
        ----------
        design_samples : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.
        return_std : bool, default=False
            Whether the estimator caller requests predictive standard deviations.

        Returns
        -------
        np.ndarray
            ``np.zeros(design_samples.shape[0])``.
        """
        if return_std:
            raise TypeError("estimator uncertainty bug")
        return np.zeros(design_samples.shape[0])


class WrongRowsRegressor(RegressorMixin, BaseEstimator):
    """Estimator with copyable settings and deliberately wrong prediction row counts."""

    def __init__(self, delta: int = -1) -> None:
        """Set the deliberate difference between query rows and returned prediction rows.

        Parameters
        ----------
        delta : int, default=-1
            Integer difference between the requested and deliberately returned prediction row count.

        Returns
        -------
        None
            No return value.
        """
        self.delta = delta

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        """Accept observations; prediction deliberately violates row alignment.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.
        y : np.ndarray
            Real response values aligned with the design rows.

        Returns
        -------
        Self
            This instance after accepting the supplied observations.
        """
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return too few or too many rows under the test-controlled delta.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.

        Returns
        -------
        np.ndarray
            ``np.zeros(max(0, x.shape[0] + self.delta))``.
        """
        return np.zeros(max(0, x.shape[0] + self.delta))


class OffsetRegressor(RegressorMixin, BaseEstimator):
    """Estimate the mean of responses adjusted by aligned fitting metadata."""

    def fit(self, x: np.ndarray, y: np.ndarray, offset: np.ndarray) -> Self:
        """Fit a scalar adjusted mean with one offset per accepted observation.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.
        y : np.ndarray
            Real response values aligned with the design rows.
        offset : np.ndarray
            Real additive response offset for each accepted observation.

        Returns
        -------
        Self
            This instance after accepting the supplied observations.
        """
        self.mean = float(np.mean(y + offset))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the fitted adjusted mean at every requested design.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.

        Returns
        -------
        np.ndarray
            ``np.full(x.shape[0], self.mean)``.
        """
        return np.full(x.shape[0], self.mean)


def test_sklearn_adapter_handles_vector_updates() -> None:
    """Vector responses fit and update the adapter to the exact response 2x + 1.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the estimator adapter from mishandling vector-response updates.
    """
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
    """Each untuned factory resolves held-out values of x² from twenty samples on [-1, 1].

    Parameters
    ----------
    factory : Callable[[], SurrogateModel]
        Zero-argument constructor for the surrogate family selected by the parameter table. The
        pytest parameter table defines the paired case values.
    tolerance : float
        Case value: ``0.15``, ``0.02``, ``0.05``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``parameter_space=None`` fits each estimator once with the given settings. The random-feature
    kernel learner uses 256 features, weak regularization (1e-3), and a 0.005 insensitive band;
    its random-feature approximation explains the larger tolerance than that of an exact kernel
    solve. Its linear support-vector solver converges for these settings (in about 36,000 of the
    100,000 iterations), so the fit raises no convergence warning. A weaker regularization (1e-8
    gives the solver weight C = 5e6) or a narrower band (1e-3) stops the solver at its iteration
    limit before convergence.

    Regression: Prevent untuned estimator factories from losing their documented held-out
    quadratic accuracy.
    """
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    prediction = factory().fit(x, x**2).predict([[-0.75], [-0.25], [0.25], [0.75]]).mean
    assert_allclose(prediction, [[0.5625], [0.0625], [0.0625], [0.5625]], atol=tolerance, rtol=0.0)


def test_stepwise_linear_factory_recovers_affine_response() -> None:
    """The F-test adds the slope term, so the fit keeps the slope 2 and the intercept 1.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent stepwise fitting from omitting a significant affine slope.
    """
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    model = stepwise_linear_surrogate().fit(x, 2 * x + 1)
    assert model.fitted_models[0].selected_terms_ == ((0,),)
    assert_allclose(model.predict([[-0.25], [0.75]]).mean, [[0.5], [2.5]], atol=1e-12)


def test_stepwise_selection_reproduces_the_affine_fixture() -> None:
    """Partial F-tests keep both true predictors of 1 + 2*x1 - 3*x2 on the 4-by-4 grid.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixture is an affine target on a 4 x 4 grid. The residuals are roundoff, so the
    F-statistics can also admit the interaction ``x1:x2`` with a roundoff-level
    coefficient. The training predictions stay exact either way.

    Regression: Prevent stepwise selection from dropping true predictors in the shared affine
    fixture.
    """
    first, second = np.meshgrid(np.arange(4.0), np.arange(4.0))
    x = np.column_stack((first.ravel(), second.ravel()))
    y = 1.0 + 2.0 * x[:, 0] - 3.0 * x[:, 1]
    model = stepwise_linear_surrogate().fit(x, y)
    terms = model.fitted_models[0].selected_terms_
    assert (0,) in terms and (1,) in terms
    assert_allclose(model.predict(x).mean[:, 0], y, rtol=0.0, atol=1e-10)


def test_stepwise_projection_screening_takes_the_refit_steps() -> None:
    """Projection screening takes the steps of refit screening with fewer least-squares fits.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The response ``1 + 2 x1 - x2 + 0.5 x1 x3 + 0.3 x4`` with noise standard deviation 0.1 separates
    the true terms from the others by many orders of magnitude in p-value, so both screenings
    choose the same moves. Each chosen move is refitted by the same least-squares solve, so the
    steps, their p-values, and the coefficients agree exactly. The fifth column repeats the first,
    so its orthogonal part vanishes after ``x1`` enters: it gets a least-squares refit, its rank
    does not grow, and it never enters.

    Regression: Prevent projection screening from taking another step than its refit, from
    admitting a dependent column, or from losing its saving in least-squares fits.
    """
    rng = np.random.default_rng(4)
    x = rng.uniform(-1.0, 1.0, size=(60, 5))
    x[:, 4] = x[:, 0]
    y = 1 + 2 * x[:, 0] - x[:, 1] + 0.5 * x[:, 0] * x[:, 2] + 0.3 * x[:, 3]
    y = y + 0.1 * rng.normal(size=60)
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
    """Entry must be stricter than removal, and the largest model and screening must exist.

    Parameters
    ----------
    options : dict[str, float | str]
        Case value: ``{'p_enter': 0.1, 'p_remove': 0.05}``, ``{'p_enter': 0.0}``, ``{'upper':
        'quadratic'}``, ``{'screening': 'exact'}``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid stepwise thresholds, unsupported largest models, or unknown
    screenings from reaching fitting.
    """
    with pytest.raises(ValueError, match=r"p_enter|upper|screening"):
        stepwise_linear_surrogate(**options)  # type: ignore[arg-type]


def test_default_learner_factory_tunes_the_automatic_set() -> None:
    """The default tree factory runs 50 randomized 5-fold trials over ``min_samples_leaf``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The automatic range of ``min_samples_leaf`` is 1 to max(2, n / 2), which is 1 to 10 for 20
    rows.

    Regression: Prevent automatic tree search from changing its trial count or leaf-size range.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixture holds 9 values of x² on [0, 1] with the weak regularization 1e-8. The default
    epsilon is iqr(y) / 13.49. The epsilon-insensitive loss is zero inside the band, so a nearly
    unregularized fit reaches every target within it; 1e-3 covers the solver tolerance.

    Regression: Prevent the random-feature kernel learner from violating its default
    epsilon-insensitive training band.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The kernel learner normalizes its observation weights to sum one and removes zero-weight rows
    before it resolves its defaults. Weights of 3 on every row therefore give the unweighted fit.
    Two extra rows with weight zero and the far response 100 change neither the standardization nor
    the default epsilon iqr(y) / 13.49. The designs 0, 1, ..., 8 have the mean 4 and the sample
    standard deviation sqrt(60 / 8) = sqrt(7.5), the standardization scale (divisor n - 1).

    Regression: Prevent weight rescaling or zero-weight outliers from changing kernel
    normalization and defaults.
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


def test_kernel_learner_predicts_a_large_batch_like_its_slices() -> None:
    """A query batch that spans several feature blocks predicts like its separate slices.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With 32768 random features, the learner maps at most 256 query rows to features at a time,
    so 600 rows need three blocks. The prediction of a row does not depend on the other rows, so
    the slices of 200 rows, each inside one block, give the same values up to the rounding of
    the matrix-vector product.

    Regression: Prevent row-block prediction from dropping, repeating, or shifting rows at a block
    boundary.
    """
    x = np.linspace(0.0, 1.0, 9)[:, None]
    model = kernel_surrogate(parameter_space=None, n_components=32768).fit(x, x[:, 0] ** 2)
    query = np.linspace(-0.2, 1.2, 600)[:, None]
    batch = model.predict(query).mean
    slices = np.vstack([model.predict(query[start : start + 200]).mean for start in (0, 200, 400)])
    assert batch.shape == (600, 1)
    np.testing.assert_allclose(batch, slices, rtol=0.0, atol=1e-12)


def test_sklearn_factory_can_search_hyperparameters() -> None:
    """Cross-validation selects a fitted model from the requested parameter grid.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent parameter-grid searches from returning a nonwinning or unfitted estimator.
    """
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
    """An update between searches refits the best setting of the last search on all rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With ``search_interval=2``, the first update runs no search. Its model is a tree with the
    last best depth, fitted on all 20 rows, so it predicts like a tree with that depth fitted
    directly. The last search and its row count stay available. The second update searches
    again on all 22 rows, so its fitted model is a search wrapper again.

    Regression: Prevent an update without a search from searching, from using another setting,
    or from hiding the diagnostics of the last search.
    """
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
    model.update(x[order[18:20]], y[order[18:20]])
    assert not hasattr(model.fitted_models[0], "cv_results_")
    assert model.fitted_models[0].get_params()["max_depth"] == depth
    assert model.last_search_models == (search,)
    assert model.search_rows == 18
    reference = DecisionTreeRegressor(random_state=0, max_depth=depth).fit(
        x[order[:20]], y[order[:20], 0]
    )
    np.testing.assert_array_equal(model.predict(x).mean[:, 0], reference.predict(x))
    model.update(x[order[20:]], y[order[20:]])
    assert hasattr(model.fitted_models[0], "cv_results_")
    assert model.last_search_models == model.fitted_models
    assert model.search_rows == 22


def test_sklearn_search_raises_when_a_candidate_setting_fails() -> None:
    """A tree depth of 0 is invalid, so the grid search raises instead of skipping it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    scikit-learn's own default records the failed setting only as a warning and returns a fitted
    model. The wrapper sets error_score="raise" so the invalid setting is visible.

    Regression: Prevent invalid search candidates from being silently skipped.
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
    estimator: QueryRejectingRegressor | UncertainQueryRejectingRegressor, has_uncertainty: bool
) -> None:
    """Zero columns and zero rows preserve their widths without estimator queries.

    Parameters
    ----------
    estimator : QueryRejectingRegressor | UncertainQueryRejectingRegressor
        Case value: ``QueryRejectingRegressor()``, ``UncertainQueryRejectingRegressor()``.
    has_uncertainty : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent empty adapter queries or selections from issuing backend predictions or
    losing uncertainty widths.
    """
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
    """The real support-vector machine backend predicts only selected output columns.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent native support-vector selection from changing repeated output order or empty
    widths.

    Independent per-output fits permit requested ordering and repeated columns. Empty queries or
    masks retain the selected output width without numerical prediction work.
    """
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
    """Per-output implementations cannot truncate or enlarge a query batch.

    Parameters
    ----------
    delta : int
        Case value: ``-1``, ``1``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent backend predictions from truncating or enlarging query batches.
    """
    model = SklearnRegressorSurrogate(WrongRowsRegressor(delta)).fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="prediction_batch"):
        model.predict(np.array([[0.0], [0.5], [1.0]]))


@pytest.mark.parametrize("operation", ["fit", "update", "predict"])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_wrapped_regression_rejects_complex_without_losing_fit(
    operation: str, imaginary: float
) -> None:
    """Complex observations are rejected before conversion and fitted state survives.

    Parameters
    ----------
    operation : str
        Case value: ``'fit'``, ``'update'``, ``'predict'``.
    imaginary : float
        Case value: ``0.0``, ``1.0``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex wrapped-regression inputs from being silently converted or
    destroying the prior fit.
    """
    model = SklearnRegressorSurrogate(LinearRegression()).fit([[0.0], [1.0]], [1.0, 3.0])
    designs = np.array([[0.5 + imaginary * 1j]])
    with pytest.raises(ValueError, match="real numeric"):
        if operation == "predict":
            model.predict(designs)
        else:
            getattr(model, operation)(designs, [2.0])
    assert_allclose(model.predict([[0.5]]).mean, [[2.0]], atol=1e-12)


def test_sklearn_uncertainty_detection_does_not_mask_type_errors() -> None:
    """If uncertainty support is absent, return no deviation. Propagate estimator errors.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent estimator uncertainty TypeErrors from being mistaken for absent uncertainty
    support.
    """
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 1.0])
    mean_only = SklearnRegressorSurrogate(MeanOnlyRegressor()).fit(x, y).predict(x)
    assert mean_only.standard_deviation is None
    buggy = SklearnRegressorSurrogate(BuggyUncertaintyRegressor()).fit(x, y)
    with pytest.raises(TypeError, match="uncertainty bug"):
        buggy.predict(x)


def test_weighted_estimator_filter_and_append_preserve_observation_weights() -> None:
    """Filtered rows and appended observations share a manually calculated weighted mean.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent filtered and appended estimator observations from losing their original
    weights.

    A constant-design fit predicts the weighted response mean. The first mean is 12/4 = 3.
    Appending weight three on response zero gives 12/7; the final unit-weight response four gives
    16/8 = 2.
    """
    model = SklearnRegressorSurrogate(LinearRegression()).fit(
        [[0.0], [0.0], [np.nan]], [0.0, 4.0, 100.0], sample_weight=np.array([1.0, 3.0, 8.0])
    )
    assert_allclose(model.predict([[0.0]]).mean, [[3.0]], atol=1e-12)
    model.update([[0.0]], [0.0], sample_weight=np.array([3.0]))
    assert_allclose(model.predict([[0.0]]).mean, [[12.0 / 7.0]], atol=1e-12)
    model.update([[0.0]], [4.0])
    assert_allclose(model.predict([[0.0]]).mean, [[2.0]], atol=1e-12)


def test_pipeline_sample_weights_change_the_fitted_prediction() -> None:
    """Weights 1 and 3 on responses 0 and 4 reach the final pipeline step as mean 3.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent pipeline adapters from dropping observation weights before the final
    estimator.
    """
    pipeline = SklearnRegressorSurrogate(make_pipeline(StandardScaler(), LinearRegression()))
    pipeline.fit([[0.0], [0.0]], [0.0, 4.0], sample_weight=np.array([1.0, 3.0]))
    assert_allclose(pipeline.predict([[0.0]]).mean, [[3.0]], atol=1e-12)


def test_fit_metadata_subsets_and_appends_actual_row_payloads() -> None:
    """Row metadata remains aligned through selection and immutable concatenation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent fitting metadata selection or append from changing row payload order or
    accepting incompatible keys.
    """
    policy = FitMetadataPolicy(row_metadata={"offset": np.array([10.0, 20.0, 30.0])})
    selected = policy.subset(np.array([2, 0]), 3)
    appended = selected.appended(FitMetadataPolicy(row_metadata={"offset": np.array([40.0])}))
    assert_allclose(appended.row_metadata["offset"], [30.0, 10.0, 40.0], rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="row"):
        policy.subset(np.array([0]), 2)
    with pytest.raises(ValueError, match="keys"):
        selected.appended(FitMetadataPolicy())


def test_estimator_metadata_filters_and_appends_adjusted_responses() -> None:
    """Fitting outcomes reflect metadata from the same filtered/appended rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent estimator metadata filtering and append from changing the adjusted-mean fit.
    """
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
    """Unsupported explicit metadata is rejected instead of silently ignored.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent explicitly requested unsupported fitting metadata from being silently
    ignored.
    """
    model = SklearnRegressorSurrogate(LinearRegression())
    with pytest.raises(TypeError, match="unsupported_payload"):
        model.fit(
            [[0.0], [1.0]],
            [1.0, 3.0],
            fit_metadata=FitMetadataPolicy(static_options={"unsupported_payload": True}),
        )


def test_network_factory_base_standardizes_inputs_and_outputs() -> None:
    """The factory base has 10 tanh units, no L2 penalty, L-BFGS, and standardized outputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: The unexamined scikit-learn defaults of 100 units, ReLU, and the Adam solver
    defined the base network, which fits smooth responses worse than this base.
    """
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
    """Polynomial observation weights give the hand-solved weighted least-squares line.

    No inputs. The test returns None after a weighted fit and a weighted update.

    Notes
    -----
    For x = (0, 1, 2), y = (0, 1, 3), and weights (1, 1, 4), the normal equations
    ``[[6, 9], [9, 17]] @ (a, b) = (13, 25)`` give a = -4/21 and b = 11/7. A fourth row with a
    NaN design is removed, so its weight 7 is ignored. Fitting the first two rows and then
    updating with the third row and its weight 4 gives the same weighted fit.

    Regression: Prevent ignored weights, a weight attached to the wrong row, or an update that
    drops the stored weights.
    """
    x = np.array([[0.0], [1.0], [2.0], [np.nan]])
    y = np.array([0.0, 1.0, 3.0, 5.0])
    weights = np.array([1.0, 1.0, 4.0, 7.0])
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
    """Equal weights reproduce the unweighted fit, and large weights cannot overflow.

    No inputs. The test returns None after two comparisons.

    Notes
    -----
    The row scale is ``sqrt(w) / max(sqrt(w))``, exactly 1 for equal weights, so equal weights
    of 1e300 give the unweighted coefficients bit for bit. For a constant model of the responses
    1e200 and 2e200 with weights 1e300, unscaled root weights would multiply the rows to 1e350,
    beyond the float64 range; the scaled fit returns the mean 1.5e200.

    Regression: Prevent weight normalization from changing an unweighted fit or overflowing.
    """
    x = np.array([[0.0], [0.5], [1.0], [2.0]])
    y = np.array([1.0, 0.2, 0.7, 3.0])
    plain = PolynomialSurrogate(degree=2).fit(x, y)
    weighted = PolynomialSurrogate(degree=2).fit(x, y, sample_weight=np.full(4, 1e300))
    np.testing.assert_array_equal(weighted.coefficients, plain.coefficients)
    constant = PolynomialSurrogate(degree=0).fit(
        np.zeros((2, 1)), np.array([1e200, 2e200]), sample_weight=np.array([1e300, 1e300])
    )
    assert constant.predict(np.zeros((1, 1))).mean[0, 0] == pytest.approx(1.5e200, rel=1e-15)


def test_polynomial_fit_overflow_raises_nonfinite_coefficients() -> None:
    """A fit whose coefficients overflow raises at training instead of at prediction.

    No inputs. The test returns None after the expected error.

    Notes
    -----
    The line through the responses -1.7e308 and 1.7e308 at the designs 0 and 1 has the slope
    3.4e308, above the largest float64 value.

    Regression: Prevent a nonfinite coefficient from hiding in a fitted model until prediction.
    """
    with pytest.raises(ValueError, match="coefficients are not finite"):
        PolynomialSurrogate(degree=1).fit(np.array([[0.0], [1.0]]), np.array([-1.7e308, 1.7e308]))
