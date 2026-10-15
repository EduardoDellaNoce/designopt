"""Test selected predictions and bounded Gaussian-process numerical recovery.

Boolean masks select output columns. Empty numeric selections retain all outputs.
Rejected estimators and kernels expose unwanted work on empty prediction batches.
An indefinite covariance tests recovery with the actual SciPy factorization backend.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.surrogate import (
    GaussianProcessSurrogate,
    Prediction,
    SklearnRegressorSurrogate,
    predict_measures,
    select_prediction,
    svm_regression_surrogate,
)


def _oscillating_quadratic() -> tuple[np.ndarray, np.ndarray]:
    """Return nine samples of x**2 + 0.1*sin(8x) on [-1, 1]."""
    samples = np.linspace(-1.0, 1.0, 9)[:, None]
    return samples, (samples[:, 0] ** 2 + 0.1 * np.sin(8 * samples[:, 0]))[:, None]


def test_single_optimizer_start_stops_at_the_lower_length_scale_bound() -> None:
    """From the default start, the likelihood optimum is the lower bound exp(-8)."""
    samples, measures = _oscillating_quadratic()
    model = GaussianProcessSurrogate(optimizer_starts=1).fit(samples, measures)
    assert_allclose(model.fitted_length_scale, [np.exp(-8.0)], rtol=1e-6)
    assert model.hyperparameters_at_bounds


def test_several_optimizer_starts_find_the_interior_likelihood_optimum() -> None:
    """A start at a shorter length scale reaches the better optimum near 0.49."""
    samples, measures = _oscillating_quadratic()
    model = GaussianProcessSurrogate().fit(samples, measures)
    assert_allclose(model.fitted_length_scale, [0.49], atol=0.02)
    assert not model.hyperparameters_at_bounds


class _QueryRejectingRegressor:
    """Accept fitting and reject any query sent to the estimator backend."""

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return cloneable estimator constructor settings."""
        del deep
        return {}

    def fit(self, designs: np.ndarray, measures: np.ndarray) -> _QueryRejectingRegressor:
        """Accept observations without requiring prediction work."""
        del designs, measures
        return self

    def predict(self, designs: np.ndarray) -> np.ndarray:
        """Expose any unexpected query through an observable failure."""
        del designs
        raise AssertionError("estimator query was not needed")


class _UncertainQueryRejectingRegressor(_QueryRejectingRegressor):
    """Advertise uncertainty support while rejecting any backend prediction."""

    def predict(
        self, designs: np.ndarray, *, return_std: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Expose prediction work while declaring the supported uncertainty option."""
        del designs, return_std
        raise AssertionError("uncertain estimator query was not needed")


def test_prediction_masks_keep_available_uncertainty_and_default_selection() -> None:
    """Boolean masks select columns while empty numeric selections keep all columns."""
    prediction = Prediction(
        np.array([[1.0, 10.0], [2.0, 20.0]]),
        np.array([[0.1, 1.0], [0.2, 2.0]]),
        "latent",
    )
    empty = select_prediction(prediction, [False, False])
    assert empty.mean.shape == (2, 0)
    assert empty.standard_deviation is not None
    assert empty.standard_deviation.shape == (2, 0)
    assert empty.uncertainty_kind == "latent"
    selected = select_prediction(prediction, [False, True])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)
    assert_allclose(selected.standard_deviation, [[1.0], [2.0]], atol=1e-12)
    ordered = select_prediction(prediction, [1, 0, 1])
    assert_allclose(ordered.mean, [[10.0, 1.0, 10.0], [20.0, 2.0, 20.0]], atol=1e-12)
    assert_allclose(ordered.standard_deviation, [[1.0, 0.1, 1.0], [2.0, 0.2, 2.0]], atol=1e-12)
    for default in (None, []):
        assert_allclose(select_prediction(prediction, default).mean, [[1.0, 10.0], [2.0, 20.0]])


@pytest.mark.parametrize("mask", [True, [False], [[False, False]]])
def test_prediction_masks_require_one_boolean_per_output(mask: object) -> None:
    """Scalar, short, and matrix masks cannot silently select unintended outputs."""
    with pytest.raises(ValueError, match="measure_index"):
        select_prediction(Prediction(np.array([[1.0, 2.0]])), mask)


@pytest.mark.parametrize(
    "estimator,has_uncertainty",
    [(_QueryRejectingRegressor(), False), (_UncertainQueryRejectingRegressor(), True)],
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
    model = svm_regression_surrogate(kernel="linear", C=1000.0, epsilon=1e-8, tol=1e-9).fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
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


def test_gp_empty_selection_and_query_bypass_covariance() -> None:
    """Zero-row and zero-column predictions do not invoke the retained covariance kernel."""
    control = {"reject_queries": False}

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Provide a valid covariance until prediction becomes forbidden."""
        if control["reject_queries"]:
            raise AssertionError("covariance query was not needed")
        distance = (left[:, None, :] - right[None, :, :]) / length
        return np.exp(-0.5 * np.sum(distance**2, axis=2))

    model = GaussianProcessSurrogate(
        kernel=covariance, basis="linear", optimize_hyperparameters=False
    ).fit(np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]]))
    control["reject_queries"] = True
    empty_selection = predict_measures(model, np.array([[0.5], [1.5]]), [False, False])
    empty_query = predict_measures(model, np.empty((0, 1)), [1, 0, 1])
    assert empty_selection.mean.shape == (2, 0)
    assert empty_query.mean.shape == (0, 3)
    assert empty_selection.standard_deviation is not None
    assert empty_query.standard_deviation is not None
    assert empty_selection.standard_deviation.shape == (2, 0)
    assert empty_query.standard_deviation.shape == (0, 3)
    with pytest.raises(ValueError, match="dimension"):
        predict_measures(model, np.empty((0, 2)), [False, False])


def test_gp_selection_preserves_output_order_and_uncertainty() -> None:
    """Analytic affine responses retain requested means and output deviation scales."""
    model = GaussianProcessSurrogate(basis="linear", optimize_hyperparameters=False).fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
    prediction = predict_measures(model, np.array([[0.5], [1.5]]), [1, 0, 1])
    assert_allclose(prediction.mean, [[2.5, 2.0, 2.5], [1.5, 4.0, 1.5]], atol=1e-9)
    assert prediction.standard_deviation is not None
    assert_allclose(
        prediction.standard_deviation[:, 1], 2 * prediction.standard_deviation[:, 0], atol=1e-10
    )
    assert_allclose(
        prediction.standard_deviation[:, 2], prediction.standard_deviation[:, 0], atol=1e-10
    )
    assert_allclose(predict_measures(model, np.array([[0.5]]), []).mean, [[2.0, 2.5]], atol=1e-9)


def test_actual_covariance_failure_recovers_same_finite_rows_and_noise() -> None:
    """Reduced fitting handles SciPy factorization failure without changing observations or noise.

    Two repeated observations have covariance 1 and noise variance 0.25.
    Their posterior mean multiplier is 2 / 2.25 = 8 / 9.
    Response variance is 1 - 2 / 2.25 + 0.25 = 13 / 36.
    """

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return an indefinite training covariance that the real factorizer rejects."""
        del length
        return 2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0], right.shape[0])

    model = GaussianProcessSurrogate(
        kernel=indefinite_covariance,
        basis="zero",
        noise=0.25,
        standardize=False,
        optimize_hyperparameters=False,
    ).fit(
        np.array([[np.nan], [0.0], [0.0], [1.0]]),
        np.array([[10.0, 20.0], [2.0, 4.0], [2.0, 4.0], [np.inf, 30.0]]),
    )
    assert_allclose(model.design_samples, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(model.measures, [[2.0, 4.0], [2.0, 4.0]], atol=1e-12)
    assert all(model.used_fallback)
    assert all(kind == "numerical" for kind in model.fit_failure_kinds)
    assert all(reason for reason in model.fit_failures)
    response = model.predict(np.array([[0.0]]))
    assert_allclose(response.mean, [[1.77777777778, 3.55555555556]], atol=1e-10)
    assert_allclose(response.standard_deviation, [[0.60092521258, 0.60092521258]], atol=1e-10)
    latent = model.predict(np.array([[0.0]]), uncertainty_kind="latent")
    assert_allclose(latent.standard_deviation, [[0.33333333333, 0.33333333333]], atol=1e-10)


@pytest.mark.parametrize("failure", [RuntimeError, ZeroDivisionError])
@pytest.mark.parametrize("search", [False, True])
def test_gp_unrelated_callback_errors_propagate(failure: type[Exception], search: bool) -> None:
    """Programming failures cannot become a reduced fit or a discarded search candidate."""

    def invalid_covariance(*_: object) -> np.ndarray:
        """Report a callback defect that is unrelated to numerical covariance failure."""
        raise failure("controlled callback defect")

    model = GaussianProcessSurrogate(
        kernel=invalid_covariance,
        optimize_hyperparameters=False,
        basis_candidates=("constant", "linear") if search else None,
        model_selection_folds=2,
    )
    with pytest.raises(failure, match="controlled callback defect"):
        model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0.0, 1.0, 2.0, 3.0]))


def test_gp_strict_numerical_failure_keeps_primary_cause_and_prior_fit() -> None:
    """A rejected numerical refit retains the original cause and earlier predictions."""
    model = GaussianProcessSurrogate(
        basis="linear", optimize_hyperparameters=False, fit_failure_action="error"
    ).fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))

    def rejected_covariance(*_: object) -> np.ndarray:
        """Inject a recognized numerical failure into the replacement fit."""
        raise np.linalg.LinAlgError("controlled covariance failure")

    model.kernel = rejected_covariance
    with pytest.raises(RuntimeError, match="Gaussian-process fitting") as caught:
        model.fit(np.array([[0.0], [1.0]]), np.array([10.0, 20.0]))
    assert isinstance(caught.value.__cause__, np.linalg.LinAlgError)
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-10)
    assert_allclose(model.measures, [[1.0], [3.0]], atol=1e-12)


def test_gp_failed_recovery_keeps_both_failures_and_prior_fit() -> None:
    """A numerical reduced-fit failure preserves its primary exception and the previous fit.

    Raising underflow errors makes the reduced kernel reject distant designs.
    The NumPy error-state context restores the earlier numeric policy on exit.
    """
    model = GaussianProcessSurrogate(
        basis="linear", standardize=False, optimize_hyperparameters=False
    ).fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))

    def rejected_covariance(*_: object) -> np.ndarray:
        """Reject the primary fit before its reduced covariance attempt."""
        raise np.linalg.LinAlgError("controlled primary covariance failure")

    model.kernel = rejected_covariance
    with np.errstate(under="raise"), pytest.raises(FloatingPointError, match="underflow") as caught:
        model.fit(np.array([[0.0], [100.0]]), np.array([1.0, 201.0]))
    assert isinstance(caught.value.__context__, np.linalg.LinAlgError)
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-10)
    assert_allclose(model.measures, [[1.0], [3.0]], atol=1e-12)


def test_minimal_prediction_protocol_still_supports_boolean_selection() -> None:
    """Third-party predictors need only their existing positional prediction method."""

    class AffinePredictor:
        """Return manually defined affine outputs through the minimal protocol."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Pair each query with two analytic outputs."""
            return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))

    prediction = predict_measures(AffinePredictor(), np.array([[0.5], [1.5]]), [False, True])
    assert_allclose(prediction.mean, [[2.5], [1.5]], atol=1e-12)
    assert prediction.standard_deviation is None


def test_positional_selection_parameter_keeps_minimal_prediction_protocol() -> None:
    """An unrelated positional-only parameter does not require a keyword prediction interface."""

    class PositionalPredictor:
        """Keep an optional positional selection parameter outside the shared keyword protocol."""

        def predict(self, designs: np.ndarray, measure_index: object = None, /) -> Prediction:
            """Return both affine outputs using the existing positional method."""
            del measure_index
            return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))

    prediction = predict_measures(PositionalPredictor(), np.array([[0.5]]), [False, True])
    assert_allclose(prediction.mean, [[2.5]], atol=1e-12)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
        lambda: svm_regression_surrogate(kernel="linear"),
    ],
)
def test_empty_selection_does_not_hide_unfitted_models(factory: Callable[[], object]) -> None:
    """Selecting zero outputs still requires an available fitted model."""
    with pytest.raises(RuntimeError, match="fitted"):
        predict_measures(factory(), np.empty((0, 1)), [False, False])
