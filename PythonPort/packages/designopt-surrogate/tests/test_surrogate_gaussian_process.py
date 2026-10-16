"""Test Gaussian process (GP) kernels, uncertainty, hyperparameters, and numerical recovery.

Kernel fixtures check interpolation and analytic prior limits far from the data.
Small two-point fits give closed-form posterior means and variances.
Injected kernels and optimizers expose numerical failures and configuration errors.
A failed replacement fit must leave the earlier fitted predictions usable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.surrogate import (
    GaussianProcessSurrogate,
    gaussian_process_search_surrogate,
    predict_measures,
)

NATIVE_KERNELS = (
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
)


def fixed_gp(**options: object) -> GaussianProcessSurrogate:
    """Create a GP test model with fixed covariance settings."""
    return GaussianProcessSurrogate(optimize_hyperparameters=False, **options)  # type: ignore[arg-type]


def oscillating_quadratic() -> tuple[np.ndarray, np.ndarray]:
    """Return nine samples of x**2 + 0.1*sin(8x) on [-1, 1]."""
    samples = np.linspace(-1.0, 1.0, 9)[:, None]
    return samples, (samples[:, 0] ** 2 + 0.1 * np.sin(8 * samples[:, 0]))[:, None]


def test_gaussian_process_interpolates_and_exposes_uncertainty() -> None:
    """A low-noise GP nearly reproduces observations with small uncertainty.

    Conditioning the covariance model on observations constrains predictions at their designs.
    Small observation noise permits near interpolation. It leaves nonzero response uncertainty.
    """
    x = np.linspace(-1, 1, 7)[:, None]
    y = np.sin(x)
    model = GaussianProcessSurrogate(length_scale=0.5, optimize_hyperparameters=False).fit(x, y)
    prediction = model.predict(x)
    assert_allclose(prediction.mean, y, atol=1e-5)
    assert prediction.standard_deviation is not None
    assert np.all(prediction.standard_deviation < 2e-4)


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_native_kernels_interpolate_multi_output_training_observations(kernel: str) -> None:
    """Each built-in kernel reproduces two three-dimensional responses at its training designs."""
    samples = np.linspace(-1.0, 1.0, 36).reshape(12, 3)
    measures = np.column_stack(
        (np.sin(samples[:, 0]) + samples[:, 1], samples[:, 0] * samples[:, 2])
    )
    model = fixed_gp(kernel=kernel, noise=1e-10).fit(samples, measures)
    prediction = model.predict(samples)
    assert np.all(np.isfinite(prediction.mean))
    assert_allclose(prediction.mean, measures, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_native_kernels_keep_a_fixed_length_scale_and_selected_outputs(kernel: str) -> None:
    """A linear basis with length scale 0.4 interpolates 2x + 1 and x² for each kernel."""
    x = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.column_stack((2.0 * x[:, 0] + 1.0, x[:, 0] ** 2))
    model = fixed_gp(kernel=kernel, basis="linear", length_scale=[0.4]).fit(x, y)
    assert model.used_fallback == (False, False)
    assert_allclose(model.fitted_length_scale, [0.4])
    selected = predict_measures(model, x[:2], 1)
    assert selected.mean.shape == (2, 1)
    assert_allclose(selected.mean[:, 0], [1.0, 4.0 / 9.0], atol=1e-5)
    assert selected.standard_deviation is not None
    assert selected.standard_deviation.shape == (2, 1)
    assert_allclose(predict_measures(model, [[0.2]], 0).mean, [[1.4]], atol=1e-5)


def test_constant_response_preserves_mean_outside_training_range() -> None:
    """Response centering leaves zero residuals, so the predicted mean stays at 5."""
    model = fixed_gp().fit(np.array([[-1.0], [0.0], [1.0]]), np.array([5.0, 5.0, 5.0]))
    prediction = model.predict(np.array([[-2.0], [-0.5], [2.0]]))
    assert_allclose(prediction.mean, np.full((3, 1), 5.0), rtol=1e-12, atol=1e-12)
    assert prediction.standard_deviation is not None
    assert np.all(np.isfinite(prediction.standard_deviation))
    assert np.all(prediction.standard_deviation >= 0.0)


def test_callable_kernel_returns_its_prior_variance_far_from_training() -> None:
    """Far from the data, the posterior returns the callable kernel's prior.

    The kernel 2.5 * exp(-d**2 / 2) has prior variance 2.5. At distance 1000 the
    cross-covariance underflows to zero, so the zero-basis mean is 0, the latent
    deviation is sqrt(2.5), and the response deviation adds noise 0.1.
    """

    def kernel(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
        squared = np.sum(((left[:, None, :] - right[None, :, :]) / scale) ** 2, axis=2)
        return 2.5 * np.exp(-0.5 * squared)

    model = fixed_gp(
        kernel=kernel, basis="zero", standardize=False, noise=0.1, length_scale=1.0
    ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [2.0]]))
    query = np.array([[1000.0], [-1000.0]])
    latent = model.predict(query, uncertainty_kind="latent")
    response = model.predict(query, uncertainty_kind="response")
    assert_allclose(latent.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(latent.standard_deviation, np.sqrt([[2.5], [2.5]]), rtol=1e-12)
    assert_allclose(response.standard_deviation, np.sqrt([[2.6], [2.6]]), rtol=1e-12)


def test_callable_kernel_uses_its_nonstationary_self_diagonal() -> None:
    """At x = 20 the far-field variance equals the kernel diagonal 4 + 20² = 404.

    The kernel depends on absolute position, not only coordinate separation;
    this is nonstationarity. Its diagonal scale is 4 + x².
    """

    def scaled_kernel(left: np.ndarray, right: np.ndarray, length_scale: np.ndarray) -> np.ndarray:
        distance = (left[:, None, :] - right[None, :, :]) / length_scale
        correlation = np.exp(-0.5 * np.sum(distance**2, axis=2))
        left_scale = np.sqrt(4.0 + left[:, 0] ** 2)
        right_scale = np.sqrt(4.0 + right[:, 0] ** 2)
        return left_scale[:, None] * correlation * right_scale[None, :]

    model = fixed_gp(
        kernel=scaled_kernel,
        basis="zero",
        length_scale=0.25,
        noise=1e-10,
        standardize=False,
        fit_failure_action="error",
    ).fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    prediction = model.predict(np.array([[20.0]]))
    assert prediction.standard_deviation is not None
    assert prediction.standard_deviation[0, 0] ** 2 == pytest.approx(404.0, abs=1e-8)


def test_response_variance_adds_modeled_noise_to_latent_variance() -> None:
    """Response variance exceeds latent variance by the observation-noise variance of 0.25.

    Latent uncertainty describes the underlying modeled response.
    Independent observation noise adds its variance to latent variance.
    At the single observation, the manual latent posterior variance is 1 - 1 / 1.25 = 0.2.
    """
    model = fixed_gp(basis="zero", standardize=False, length_scale=1.0, noise=0.25).fit(
        np.array([[0.0]]), np.array([[0.0]])
    )
    response = model.predict(np.array([[0.0], [1.0]]))
    latent = model.predict(np.array([[0.0], [1.0]]), uncertainty_kind="latent")
    assert response.uncertainty_kind == "response"
    assert latent.uncertainty_kind == "latent"
    assert_allclose(response.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(response.standard_deviation**2 - latent.standard_deviation**2, 0.25, atol=1e-12)
    assert_allclose(latent.standard_deviation[0] ** 2, 0.2, atol=1e-12)


@pytest.mark.parametrize("kernel", ["matern32", "matern52"])
@pytest.mark.parametrize("length_scale", [1.0, 1e-100])
def test_matern_far_finite_query_reaches_the_prior_limit(kernel: str, length_scale: float) -> None:
    """Vanishing far covariance gives a finite prior mean and uncertainty."""
    model = fixed_gp(kernel=kernel, length_scale=length_scale).fit(
        np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])
    )
    prediction = model.predict(np.array([[1e200]]))
    assert_allclose(prediction.mean, [[0.5]], atol=1e-12)
    assert_allclose(prediction.standard_deviation, [[0.5]], atol=1e-7)


@pytest.mark.parametrize("alpha", [1e20, 1e308])
def test_rational_quadratic_large_shape_has_the_squared_exponential_limit(alpha: float) -> None:
    """Large positive shape retains ordinary distances and the analytic limit predictions."""
    model = fixed_gp(
        kernel="rational_quadratic",
        rational_quadratic_alpha=alpha,
        standardize=False,
        basis="zero",
        noise=0.1,
    ).fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[0.0], [1.0], [2.0]]))
    assert_allclose(
        prediction.mean[:, 0],
        [0.07202420762133577, 0.8693773725783194, 0.6947921184514325],
        rtol=1e-10,
        atol=1e-12,
    )


def test_rational_quadratic_extreme_distance_preserves_the_heavy_tail() -> None:
    """A small shape can retain covariance even when squared distance cannot be stored."""
    model = fixed_gp(
        kernel="rational_quadratic",
        rational_quadratic_alpha=1e-6,
        standardize=False,
        basis="zero",
        length_scale=1.0,
        noise=0.1,
    ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [1.0]]))
    prediction = model.predict(np.array([[1e200]]))
    # The closed-form mean is 2*k_far/(1.1+k_between_observations).
    assert_allclose(prediction.mean, [[0.9514976406633994]], rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(prediction.standard_deviation))


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_tiny_length_scale_preserves_coincident_covariance(kernel: str) -> None:
    """Uncorrelated observations keep unit self covariance, so the mean at y = 1 is 1/1.1."""
    model = fixed_gp(
        kernel=kernel, standardize=False, basis="zero", length_scale=1e-320, noise=0.1
    ).fit(np.array([[1.0], [2.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[1.0], [2.0]]))
    assert_allclose(prediction.mean, [[0.0], [0.9090909090909091]], rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(prediction.standard_deviation))


def test_single_optimizer_start_stops_at_the_lower_length_scale_bound() -> None:
    """From the default start, the likelihood optimum is the lower bound exp(-8)."""
    samples, measures = oscillating_quadratic()
    model = GaussianProcessSurrogate(optimizer_starts=1).fit(samples, measures)
    assert_allclose(model.fitted_length_scale, [np.exp(-8.0)], rtol=1e-6)
    assert model.hyperparameters_at_bounds


def test_several_optimizer_starts_find_the_interior_likelihood_optimum() -> None:
    """A start at a shorter length scale reaches the better optimum near 0.49."""
    samples, measures = oscillating_quadratic()
    model = GaussianProcessSurrogate().fit(samples, measures)
    assert_allclose(model.fitted_length_scale, [0.49], atol=0.02)
    assert not model.hyperparameters_at_bounds


@pytest.mark.parametrize("value", ["basisfunction", "KernelFunction", ("noise", "basis_function")])
def test_optimization_rejects_discrete_choice_names(value: object) -> None:
    """Likelihood optimization changes only length scales and noise.

    The names ``basisfunction`` and ``kernelfunction`` select discrete families,
    so the option rejects them instead of accepting a request that optimizes nothing.
    """
    with pytest.raises(ValueError, match="optimize_hyperparameters"):
        GaussianProcessSurrogate(optimize_hyperparameters=value)  # type: ignore[arg-type]


def test_invalid_optimizer_configuration_is_rejected_at_construction() -> None:
    """An unknown SciPy method and a non-mapping option set fail before any fit."""
    with pytest.raises(ValueError, match="optimizer_method"):
        GaussianProcessSurrogate(optimizer_method="not-a-scipy-method")
    with pytest.raises(TypeError, match="optimizer_options"):
        GaussianProcessSurrogate(optimizer_options=[])  # type: ignore[arg-type]


def test_optimizer_nonconvergence_uses_explicit_fallback_metadata() -> None:
    """A completed optimizer failure keeps a usable fit and records a convergence failure."""
    failed = SimpleNamespace(
        success=False, x=np.zeros(2), fun=1.0, message="iteration limit reached"
    )
    model = GaussianProcessSurrogate(optimizer=lambda *args, **kwargs: failed).fit(
        np.arange(5, dtype=float)[:, None], np.arange(5, dtype=float)
    )
    assert model.used_fallback == (True,)
    assert model.fit_failure_kinds == ("convergence",)
    assert model.fit_failures[0] is not None
    assert "did not converge" in model.fit_failures[0]
    assert np.all(np.isfinite(model.predict([[2.5]]).mean))


def test_native_gaussian_process_searches_discrete_families() -> None:
    """GP search reports the kernel and basis with the lowest cross-validated score.

    Cross-validation assesses predictions on observation groups withheld from the
    corresponding fits.
    """
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    y = np.sin(2.0 * x)
    model = gaussian_process_search_surrogate(
        kernel_candidates=("squared_exponential", "matern32"),
        basis_candidates=("constant", "linear"),
        model_selection_folds=3,
        optimize_hyperparameters=False,
    ).fit(x, y)
    assert model.selected_kernel in {"squared_exponential", "matern32"}
    assert model.selected_basis in {"constant", "linear"}
    assert len(model.model_selection_scores) == 4
    scores = {(kernel, basis): score for kernel, basis, score in model.model_selection_scores}
    selected_score = scores[(model.selected_kernel, model.selected_basis)]
    assert np.isfinite(selected_score)
    assert selected_score == pytest.approx(min(scores.values()), abs=1e-12)
    assert_allclose(model.predict(x[:2]).mean, y[:2], atol=1e-5)


def test_gp_model_selection_rejects_fit_product_over_budget() -> None:
    """Two kernels, two bases, and three folds need 12 fits, which exceeds the budget 5."""
    model = fixed_gp(
        kernel_candidates=("matern32", "matern52"),
        basis_candidates=("zero", "constant"),
        model_selection_folds=3,
        maximum_model_selection_fits=5,
    )
    with pytest.raises(ValueError, match="maximum_model_selection_fits"):
        model.fit(np.arange(6.0)[:, None], np.arange(6.0)[:, None])


def test_gp_selection_preserves_output_order_and_uncertainty() -> None:
    """Analytic affine responses retain requested means and output deviation scales."""
    model = fixed_gp(basis="linear").fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
    prediction = predict_measures(model, np.array([[0.5], [1.5]]), [1, 0, 1])
    assert_allclose(prediction.mean, [[2.5, 2.0, 2.5], [1.5, 4.0, 1.5]], atol=1e-9)
    assert prediction.standard_deviation is not None
    # The first output has twice the response range of the second.
    assert_allclose(
        prediction.standard_deviation[:, 1], 2 * prediction.standard_deviation[:, 0], atol=1e-10
    )
    assert_allclose(
        prediction.standard_deviation[:, 2], prediction.standard_deviation[:, 0], atol=1e-10
    )
    assert_allclose(predict_measures(model, np.array([[0.5]]), []).mean, [[2.0, 2.5]], atol=1e-9)


def test_gp_empty_selection_and_query_bypass_covariance() -> None:
    """Zero-row and zero-column predictions do not invoke the retained covariance kernel."""
    control = {"reject_queries": False}

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Provide a valid covariance until prediction becomes forbidden."""
        if control["reject_queries"]:
            raise AssertionError("covariance query was not needed")
        distance = (left[:, None, :] - right[None, :, :]) / length
        return np.exp(-0.5 * np.sum(distance**2, axis=2))

    model = fixed_gp(kernel=covariance, basis="linear").fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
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

    model = fixed_gp(kernel=indefinite_covariance, basis="zero", noise=0.25, standardize=False).fit(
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

    model = fixed_gp(
        kernel=invalid_covariance,
        basis_candidates=("constant", "linear") if search else None,
        model_selection_folds=2,
    )
    with pytest.raises(failure, match="controlled callback defect"):
        model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0.0, 1.0, 2.0, 3.0]))


def test_malformed_gp_callback_does_not_become_a_different_model() -> None:
    """Fallback handles numerical failure without concealing callback defects."""
    model = fixed_gp(kernel=lambda left, right, length: np.ones((1, 1)))
    with pytest.raises(ValueError, match="kernel"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))


def test_gp_strict_numerical_failure_keeps_primary_cause_and_prior_fit() -> None:
    """A rejected numerical refit retains the original cause and earlier predictions."""
    model = fixed_gp(basis="linear", fit_failure_action="error").fit(
        np.array([[0.0], [1.0]]), np.array([1.0, 3.0])
    )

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
    model = fixed_gp(basis="linear", standardize=False).fit(
        np.array([[0.0], [1.0]]), np.array([1.0, 3.0])
    )

    def rejected_covariance(*_: object) -> np.ndarray:
        """Reject the primary fit before its reduced covariance attempt."""
        raise np.linalg.LinAlgError("controlled primary covariance failure")

    model.kernel = rejected_covariance
    with np.errstate(under="raise"), pytest.raises(FloatingPointError, match="underflow") as caught:
        model.fit(np.array([[0.0], [100.0]]), np.array([1.0, 201.0]))
    assert isinstance(caught.value.__context__, np.linalg.LinAlgError)
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-10)
    assert_allclose(model.measures, [[1.0], [3.0]], atol=1e-12)


@pytest.mark.parametrize(
    "name,value",
    [("kernel", "missing"), ("basis", "missing"), ("noise", -1.0), ("kernel", 17), ("basis", 17)],
)
def test_invalid_pending_gp_configuration_preserves_prior_fit(name: str, value: object) -> None:
    """Rejected configuration is a diagnostic, not a fallback, and keeps earlier predictions."""
    model = fixed_gp().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    before = model.predict(np.array([[0.25], [0.75]]))
    setattr(model, name, value)
    with pytest.raises(ValueError, match=name):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.25], [0.75]])).mean, before.mean, atol=1e-12)


def test_gp_pending_basis_and_kernel_changes_survive_a_failed_refit() -> None:
    """A valid pending basis and kernel shape cannot corrupt predictions when refit has no data."""
    x = np.array([[0.0], [0.5], [1.0]])
    gp = fixed_gp(kernel="rational_quadratic").fit(x, x * x)
    baseline = gp.predict(x).mean.copy()
    gp.basis = "linear"
    gp.rational_quadratic_alpha = 15
    with pytest.raises(ValueError):
        gp.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(gp.predict(x).mean, baseline, atol=1e-12)
