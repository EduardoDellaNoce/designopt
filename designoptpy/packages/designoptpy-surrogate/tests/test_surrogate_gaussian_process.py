# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Gaussian process (GP) kernels, posterior formulas, and hyperparameter fitting.

Also cover family selection, numerical recovery, and configuration errors.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Literal, Never, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult, minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Kernel, Matern, RationalQuadratic

from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    GaussianProcessSurrogate,
    Prediction,
    predict_measures,
    sample_limit_random,
)
from designoptpy.surrogate.model_protocols import MeasureSelection

NATIVE_KERNELS = (
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
)


def fixed_gp(**options: object) -> GaussianProcessSurrogate:
    """Create an unfitted GP with fixed covariance settings and no family selection."""
    # The closed-form values of the tests assume unit signal variance and noise 1e-4.
    settings: dict[str, object] = {
        "optimize_hyperparameters": False,
        "kernel_candidates": None,
        "basis_candidates": None,
        "signal_standard_deviation": 1.0,
        "noise_standard_deviation": 1e-4,
        "noise_standard_deviation_lower_bound": 1e-12,
    }
    settings.update(options)
    return GaussianProcessSurrogate(**settings)  # type: ignore[arg-type]


def oscillating_quadratic() -> tuple[np.ndarray, np.ndarray]:
    """Return nine samples of x**2 + 0.1*sin(8x) on [-1, 1]."""
    samples = np.linspace(-1.0, 1.0, 9)[:, None]
    return samples, (samples[:, 0] ** 2 + 0.1 * np.sin(8 * samples[:, 0]))[:, None]


def test_gaussian_process_interpolates_and_exposes_uncertainty() -> None:
    """A low-noise GP nearly interpolates its observations with small uncertainty."""
    x = np.linspace(-1, 1, 7)[:, None]
    y = np.sin(x)
    model = fixed_gp(length_scale=0.5).fit(x, y)
    prediction = model.predict(x)
    assert_allclose(prediction.mean, y, atol=1e-5)
    assert prediction.standard_deviation is not None
    assert np.all(prediction.standard_deviation < 2e-4)


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_native_kernels_interpolate_multi_output_training_observations(kernel: str) -> None:
    """Each native kernel reproduces two responses of three inputs at its training designs."""
    samples = np.linspace(-1.0, 1.0, 36).reshape(12, 3)
    measures = np.column_stack(
        (np.sin(samples[:, 0]) + samples[:, 1], samples[:, 0] * samples[:, 2])
    )
    model = fixed_gp(kernel=kernel, noise_standard_deviation=1e-5).fit(samples, measures)
    prediction = model.predict(samples)
    assert np.all(np.isfinite(prediction.mean))
    assert_allclose(prediction.mean, measures, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_native_kernels_keep_a_fixed_length_scale_and_selected_outputs(kernel: str) -> None:
    """Each native kernel keeps a fixed length scale and predicts the selected outputs."""
    x = np.linspace(-1.0, 1.0, 7)[:, None]
    y = np.column_stack((2.0 * x[:, 0] + 1.0, x[:, 0] ** 2))
    model = fixed_gp(kernel=kernel, basis="linear", length_scale=[0.4]).fit(x, y)
    assert model.used_fallback == (False, False)
    # Each output keeps its own row of length scales.
    assert_allclose(model.fitted_length_scale, [[0.4], [0.4]])
    selected = predict_measures(model, x[:2], 1)
    assert selected.mean.shape == (2, 1)
    assert_allclose(selected.mean[:, 0], [1.0, 4.0 / 9.0], atol=1e-5)
    assert selected.standard_deviation is not None
    assert selected.standard_deviation.shape == (2, 1)
    assert_allclose(predict_measures(model, [[0.2]], 0).mean, [[1.4]], atol=1e-5)


def test_constant_response_preserves_mean_outside_training_range() -> None:
    """A constant response keeps its mean of 5 outside the training range."""
    model = fixed_gp().fit(np.array([[-1.0], [0.0], [1.0]]), np.array([5.0, 5.0, 5.0]))
    prediction = model.predict(np.array([[-2.0], [-0.5], [2.0]]))
    # The profiled constant is 5 and leaves zero residuals, so nothing decays far away.
    assert_allclose(prediction.mean, np.full((3, 1), 5.0), rtol=1e-12, atol=1e-12)
    assert prediction.standard_deviation is not None
    assert np.all(np.isfinite(prediction.standard_deviation))
    assert np.all(prediction.standard_deviation >= 0.0)


def test_constant_basis_coefficient_is_the_generalized_least_squares_mean() -> None:
    """The constant-basis trend is the generalized least-squares (GLS) mean of the responses."""
    x = np.array([[0.0], [0.1], [3.0]])
    y = np.array([0.0, 0.2, 3.0])
    model = fixed_gp(standardize=False, length_scale=1.0, noise_standard_deviation=0.1).fit(x, y)
    # Squared-exponential C = K + 0.01 I with length scale 1, built independently.
    covariance = np.exp(-0.5 * (x - x.T) ** 2) + 0.01 * np.eye(3)
    ones = np.ones(3)
    expected = ones @ np.linalg.solve(covariance, y) / (ones @ np.linalg.solve(covariance, ones))
    # The close designs 0 and 0.1 count about as one observation, so GLS is not the mean.
    assert abs(expected - np.mean(y)) > 0.1
    # Far from the data the cross-covariance vanishes, so the mean is the GLS constant.
    assert_allclose(model.predict(np.array([[1e3]])).mean, [[expected]], rtol=1e-10)


def test_zero_basis_prior_mean_is_zero_in_response_units() -> None:
    """A zero-basis GP returns the prior mean 0 far from the data, with no hidden intercept."""
    model = fixed_gp(basis="zero", length_scale=1.0, signal_standard_deviation=2.0).fit(
        np.array([[0.0], [1.0]]), np.array([10.0, 12.0])
    )
    # The responses near 10 are not centered. Far away, the latent deviation is the signal 2.
    far = model.predict(np.array([[1e6]]), uncertainty_kind="latent")
    assert_allclose(far.mean, [[0.0]], atol=1e-12)
    assert_allclose(far.standard_deviation, [[2.0]], rtol=1e-12)


@pytest.mark.parametrize(
    ("upper_design", "expected_mean"),
    [(2.0, 0.565217), (2e-9, 0.497512)],
)
def test_design_standardization_uses_the_sample_standard_deviation(
    upper_design: float, expected_mean: float
) -> None:
    """Design standardization uses the sample deviation and skips spreads below sqrt(eps)."""
    # The query is the midpoint. The scale sqrt(2) maps 0 and 2 to -+1/sqrt(2): mean 0.565217.
    # The spread 2e-9 is below sqrt(eps), so that column stays unscaled: mean 0.497512.
    # A population deviation would give 0.529566 in both cases.
    model = fixed_gp(basis="zero", length_scale=1.0, noise_standard_deviation=0.1).fit(
        np.array([[0.0], [upper_design]]), np.array([0.0, 1.0])
    )
    prediction = model.predict(np.array([[0.5 * upper_design]]))
    assert_allclose(prediction.mean, [[expected_mean]], atol=1e-6)


def test_default_noise_lower_bound_is_set_in_response_units() -> None:
    """Each output gets the default noise bound max(1e-3, 0.01 * std(y)) of its own responses."""
    x = np.linspace(0.0, 1.0, 5)[:, None]
    pattern = np.array([0.0, 1.0, 0.0, -1.0, 0.0])
    y = np.column_stack((1e-4 * pattern, 1e4 * pattern))
    model = fixed_gp(noise_standard_deviation=1e-5, noise_standard_deviation_lower_bound=None).fit(
        x, y
    )
    # Output 0 varies by about 1e-4, so 1e-3 dominates and the fixed noise 1e-5 rises to it.
    expected_bounds = [1e-3, 0.01 * np.std(y[:, 1], ddof=1)]
    assert_allclose(model.fitted_noise_standard_deviation_lower_bound, expected_bounds, rtol=1e-12)
    assert_allclose(model.fitted_noise_standard_deviation, expected_bounds, rtol=1e-12)


def test_callable_kernel_returns_its_prior_variance_far_from_training() -> None:
    """Far from the data, a callable-kernel GP returns the prior mean and variance of its kernel."""

    def kernel(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Return a squared-exponential covariance with prior variance 2.5."""
        squared = np.sum(((left[:, None, :] - right[None, :, :]) / scale) ** 2, axis=2)
        return 2.5 * np.exp(-0.5 * squared)

    model = fixed_gp(
        kernel=kernel,
        basis="zero",
        standardize=False,
        noise_standard_deviation=np.sqrt(0.1),
        length_scale=1.0,
    ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [2.0]]))
    # At distance 1000 the cross-covariance underflows, so the prior mean 0 and variance 2.5 remain.
    query = np.array([[1000.0], [-1000.0]])
    latent = model.predict(query, uncertainty_kind="latent")
    response = model.predict(query, uncertainty_kind="response")
    assert_allclose(latent.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(latent.standard_deviation, np.sqrt([[2.5], [2.5]]), rtol=1e-12)
    # The response variance adds the noise variance 0.1.
    assert_allclose(response.standard_deviation, np.sqrt([[2.6], [2.6]]), rtol=1e-12)


def test_callable_kernel_uses_its_nonstationary_self_diagonal() -> None:
    """A nonstationary callable kernel gives the query-specific far variance 4 + 20**2 = 404."""

    def scaled_kernel(left: np.ndarray, right: np.ndarray, length_scale: np.ndarray) -> np.ndarray:
        """Return a squared-exponential correlation scaled to self variance 4 + x**2."""
        distance = (left[:, None, :] - right[None, :, :]) / length_scale
        correlation = np.exp(-0.5 * np.sum(distance**2, axis=2))
        left_scale = np.sqrt(4.0 + left[:, 0] ** 2)
        right_scale = np.sqrt(4.0 + right[:, 0] ** 2)
        return left_scale[:, None] * correlation * right_scale[None, :]

    model = fixed_gp(
        kernel=scaled_kernel,
        basis="zero",
        length_scale=0.25,
        noise_standard_deviation=1e-5,
        standardize=False,
        fit_failure_action="error",
    ).fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    prediction = model.predict(np.array([[20.0]]))
    assert prediction.standard_deviation is not None
    assert prediction.standard_deviation[0, 0] ** 2 == pytest.approx(404.0, abs=1e-8)


@pytest.mark.parametrize(
    ("defect", "message"), [("asymmetric", "symmetric"), ("negative", "nonnegative")]
)
def test_callable_kernel_self_covariance_is_checked(defect: str, message: str) -> None:
    """A callable kernel with an asymmetric or negative-diagonal covariance is rejected."""

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Return a squared-exponential covariance with the defect named by ``defect``."""
        matrix = np.exp(-0.5 * np.sum(((left[:, None, :] - right[None, :, :]) / length) ** 2, 2))
        if defect == "asymmetric":
            matrix[0, 1] += 0.5
        else:
            matrix[0, 0] = -1.0
        return matrix

    with pytest.raises(ValueError, match=message):
        fixed_gp(kernel=covariance).fit(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 2.0, 0.5]))


def test_response_variance_adds_modeled_noise_to_latent_variance() -> None:
    """Response variance exceeds latent variance by the noise variance 0.25."""
    model = fixed_gp(
        basis="zero", standardize=False, length_scale=1.0, noise_standard_deviation=0.5
    ).fit(np.array([[0.0]]), np.array([[0.0]]))
    response = model.predict(np.array([[0.0], [1.0]]))
    latent = model.predict(np.array([[0.0], [1.0]]), uncertainty_kind="latent")
    assert response.uncertainty_kind == "response"
    assert latent.uncertainty_kind == "latent"
    assert_allclose(response.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(response.standard_deviation**2 - latent.standard_deviation**2, 0.25, atol=1e-12)
    # At the single observation the latent posterior variance is 1 - 1 / 1.25 = 0.2.
    assert_allclose(latent.standard_deviation[0] ** 2, 0.2, atol=1e-12)


def test_latent_variance_matches_the_two_design_closed_form() -> None:
    """The latent variance of two correlated designs matches k(x, x) - k C^-1 k'."""
    model = fixed_gp(
        basis="zero", standardize=False, length_scale=1.0, noise_standard_deviation=0.5
    ).fit(np.array([[0.0], [1.0]]), np.array([[0.0], [0.0]]))
    latent = model.predict(np.array([[0.5], [0.0]]), uncertainty_kind="latent")
    # C = [[1.25, rho], [rho, 1.25]]. At 0.5, k = [a, a] is an eigenvector of C, so
    # k C^-1 k' = 2 a**2 / (1.25 + rho). At 0, k = [1, rho] and the 2-by-2 inverse applies.
    rho = np.exp(-0.5)
    a = np.exp(-0.125)
    expected = [
        1.0 - 2.0 * a**2 / (1.25 + rho),
        1.0 - (1.25 - 0.75 * rho**2) / (1.25**2 - rho**2),
    ]
    assert latent.standard_deviation is not None
    assert_allclose(latent.standard_deviation[:, 0] ** 2, expected, rtol=1e-13)


@pytest.mark.parametrize("kernel", ["matern32", "matern52"])
@pytest.mark.parametrize("length_scale", [1.0, 1e-100])
def test_matern_far_finite_query_reaches_the_prior_limit(kernel: str, length_scale: float) -> None:
    """A distant finite Matern query returns the finite prior mean and unit deviation."""
    model = fixed_gp(kernel=kernel, length_scale=length_scale).fit(
        np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])
    )
    prediction = model.predict(np.array([[1e200]]))
    # By symmetry, the profiled constant of the responses 0 and 1 is 0.5.
    assert_allclose(prediction.mean, [[0.5]], atol=1e-12)
    assert_allclose(prediction.standard_deviation, [[1.0]], atol=1e-7)


@pytest.mark.parametrize("alpha", [1e20, 1e308])
def test_rational_quadratic_large_shape_has_the_squared_exponential_limit(alpha: float) -> None:
    """A very large rational-quadratic shape gives the squared-exponential limit."""
    model = fixed_gp(
        kernel="rational_quadratic",
        rational_quadratic_alpha=alpha,
        standardize=False,
        basis="zero",
        length_scale=1.0,
        noise_standard_deviation=np.sqrt(0.1),
    ).fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[0.0], [1.0], [2.0]]))
    assert_allclose(
        prediction.mean[:, 0],
        [0.07202420762133577, 0.8693773725783194, 0.6947921184514325],
        rtol=1e-10,
        atol=1e-12,
    )


def test_rational_quadratic_extreme_distance_preserves_the_heavy_tail() -> None:
    """A small rational-quadratic shape keeps its heavy tail where r**2 overflows."""
    model = fixed_gp(
        kernel="rational_quadratic",
        rational_quadratic_alpha=1e-6,
        standardize=False,
        basis="zero",
        length_scale=1.0,
        noise_standard_deviation=np.sqrt(0.1),
    ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [1.0]]))
    prediction = model.predict(np.array([[1e200]]))
    # The closed-form mean is 2*k_far/(1.1+k_between_observations).
    assert_allclose(prediction.mean, [[0.9514976406633994]], rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(prediction.standard_deviation))


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_tiny_length_scale_preserves_coincident_covariance(kernel: str) -> None:
    """A tiny length scale keeps unit self covariance, so the mean at y = 1 is 1 / 1.1."""
    model = fixed_gp(
        kernel=kernel,
        standardize=False,
        basis="zero",
        length_scale=1e-320,
        noise_standard_deviation=np.sqrt(0.1),
    ).fit(np.array([[1.0], [2.0]]), np.array([[0.0], [1.0]]))
    prediction = model.predict(np.array([[1.0], [2.0]]))
    assert_allclose(prediction.mean, [[0.0], [0.9090909090909091]], rtol=1e-10, atol=1e-12)
    assert np.all(np.isfinite(prediction.standard_deviation))


def test_multistart_fit_keeps_the_start_with_the_best_likelihood() -> None:
    """A multistart fit keeps the converged start with the lowest negative log likelihood."""
    samples, measures = oscillating_quadratic()
    outcomes: list[tuple[bool, float, float]] = []

    def recording_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Run SciPy from one start and record its status, likelihood, and length scale."""
        result = minimize(objective, initial, **options)
        # Entry 0 of the squared-exponential vector is the log length scale.
        outcomes.append((bool(result.success), float(result.fun), float(np.exp(result.x[0]))))
        return result

    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=None,
        optimizer_starts=5,
        optimizer=recording_minimize,
    ).fit(samples, measures)
    assert len(outcomes) == 5
    converged = [(value, length) for success, value, length in outcomes if success]
    best_value, best_length = min(converged)
    assert model.used_fallback == (False,)
    # Two starts can reach the same optimum within rounding, so compare loosely.
    assert_allclose(model.fitted_length_scale, [[best_length]], rtol=1e-6)
    assert_allclose(model.fitted_log_marginal_likelihood, [-best_value], rtol=1e-10)


@pytest.mark.parametrize(
    "kernel,reference",
    [
        ("squared_exponential", RBF(length_scale=0.7)),
        ("exponential", Matern(length_scale=0.7, nu=0.5)),
        ("matern32", Matern(length_scale=0.7, nu=1.5)),
        ("matern52", Matern(length_scale=0.7, nu=2.5)),
        ("rational_quadratic", RationalQuadratic(length_scale=0.7, alpha=2.0)),
    ],
)
def test_fixed_hyperparameter_posterior_matches_scikit_learn(
    kernel: str, reference: Kernel
) -> None:
    """With fixed settings, each native kernel gives the posterior of scikit-learn."""
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, size=(8, 2))
    y = np.sin(3.0 * x[:, 0]) + x[:, 1] ** 2
    query = rng.uniform(-1.2, 1.2, size=(6, 2))
    model = fixed_gp(
        kernel=kernel,
        basis="zero",
        standardize=False,
        length_scale=0.7,
        noise_standard_deviation=0.1,
        rational_quadratic_alpha=2.0,
    ).fit(x, y)
    # alpha is the noise variance 0.01. scikit-learn returns the latent deviation.
    expected = GaussianProcessRegressor(reference, alpha=0.01, optimizer=None).fit(x, y)
    expected_mean, expected_deviation = expected.predict(query, return_std=True)
    latent = model.predict(query, uncertainty_kind="latent")
    assert_allclose(latent.mean[:, 0], expected_mean, rtol=1e-9, atol=1e-12)
    assert_allclose(latent.standard_deviation[:, 0], expected_deviation, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "option", [{"kernel": "ardsquaredexponential"}, {"basis": "purequadratic"}]
)
def test_gp_rejects_undocumented_kernel_and_basis_names(option: dict[str, str]) -> None:
    """Undocumented kernel and basis spellings raise instead of acting as aliases."""
    with pytest.raises(ValueError, match=next(iter(option))):
        GaussianProcessSurrogate(**option)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["basisfunction", "kernelfunction", ("noise", "basisfunction")])
def test_optimization_rejects_discrete_choice_names(value: str | tuple[str, str]) -> None:
    """Optimization rejects the discrete family names ``basisfunction`` and ``kernelfunction``."""
    with pytest.raises(ValueError, match="optimize_hyperparameters"):
        GaussianProcessSurrogate(optimize_hyperparameters=value)  # type: ignore[arg-type]


def test_invalid_optimizer_configuration_is_rejected_at_construction() -> None:
    """An unknown SciPy method or a non-mapping option set fails at construction."""
    with pytest.raises(ValueError, match="optimizer_method"):
        GaussianProcessSurrogate(optimizer_method="not-a-scipy-method")
    with pytest.raises(TypeError, match="optimizer_options"):
        GaussianProcessSurrogate(optimizer_options=[])  # type: ignore[arg-type]


def test_optimizer_nonconvergence_uses_explicit_fallback_metadata() -> None:
    """Primary optimizer nonconvergence refits the output and records a convergence fallback."""
    calls: list[int] = []

    def first_call_fails(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult | SimpleNamespace:
        """Report nonconvergence on the first call, then run SciPy."""
        calls.append(initial.size)
        if len(calls) == 1:
            return SimpleNamespace(
                success=False, x=initial, fun=1.0, message="iteration limit reached"
            )
        return minimize(objective, initial, **options)

    model = GaussianProcessSurrogate(
        kernel="matern52",
        kernel_candidates=None,
        basis_candidates=None,
        optimizer=first_call_fails,
    ).fit(np.arange(5, dtype=float)[:, None], np.sin(np.arange(5, dtype=float)))
    assert len(calls) == 2
    assert model.used_fallback == (True,)
    assert model.fit_failure_kinds == ("convergence",)
    assert model.fit_failures[0] is not None
    assert "did not converge" in model.fit_failures[0]
    assert np.all(np.isfinite(model.predict([[2.5]]).mean))


def test_failed_recovery_after_nonconvergence_raises_with_both_failures() -> None:
    """A failed recovery fit raises with both failures and leaves the model unfitted."""
    failed = SimpleNamespace(
        success=False, x=np.zeros(3), fun=1.0, message="iteration limit reached"
    )
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=None,
        optimizer=lambda *args, **kwargs: failed,
    )
    with pytest.raises(RuntimeError, match=r"primary .*did not converge.*fallback"):
        model.fit(np.arange(5, dtype=float)[:, None], np.arange(5, dtype=float))
    assert model.design_samples is None


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_native_kernel_optimizer_gets_the_likelihood_gradient(kernel: str) -> None:
    """The ``jac`` callable of each native kernel matches central differences of the objective."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-1.0, 1.0, size=(10, 2))
    y = np.sin(3.0 * x[:, 0]) + x[:, 1] ** 2 + 0.05 * rng.standard_normal(10)
    # A linear basis makes the profiled trend change with the covariance settings.
    checked: list[int] = []

    def checking_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Compare the gradient with central differences away from the start, then optimize."""
        jac = cast(Callable[[np.ndarray], np.ndarray], options["jac"])
        point = initial + np.linspace(-0.3, 0.4, initial.size)
        # Step 1e-5 keeps truncation and rounding errors far below the tolerance 1e-6.
        steps = 1e-5 * np.eye(initial.size)
        central = [(objective(point + step) - objective(point - step)) / 2e-5 for step in steps]
        assert_allclose(jac(point), central, rtol=1e-6, atol=1e-6)
        checked.append(initial.size)
        return minimize(objective, initial, **options)

    GaussianProcessSurrogate(
        kernel=kernel,  # type: ignore[arg-type]
        basis="linear",
        kernel_candidates=None,
        basis_candidates=None,
        optimizer=checking_minimize,
    ).fit(x, y)
    # Two length scales, the shape of the rational quadratic, the signal, and the noise.
    assert checked == [5 if kernel == "rational_quadratic" else 4]


def test_rational_quadratic_shape_fit_survives_overflowing_scaled_distances() -> None:
    """A rational-quadratic shape fit converges where the scaled distance r**2 overflows."""
    model = GaussianProcessSurrogate(
        kernel="rational_quadratic",
        basis="constant",
        kernel_candidates=None,
        basis_candidates=None,
        standardize=False,
        # r**2 overflows, so the covariance and gradient use log(r**2); correlations stay near 0.24.
        length_scale=1e-307,
        rational_quadratic_alpha=1e-3,
        optimize_hyperparameters=("shape",),
        fit_failure_action="error",
    ).fit(np.array([[0.0], [1.0], [3.0], [4.0]]), np.array([[0.0], [1.0], [0.5], [2.0]]))
    alpha = model.fitted_rational_quadratic_alpha
    assert alpha is not None and alpha[0] is not None
    assert np.isfinite(alpha[0]) and alpha[0] > 0.0
    assert model.used_fallback == (False,)


def test_exponential_length_gradient_keeps_distinct_large_offset_designs_apart() -> None:
    """Distinct designs with a large common offset give a nonzero length-scale gradient."""
    start: list[tuple[float, float]] = []

    def recording_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Record the objective and the length gradient at the start, then optimize."""
        jac = cast(Callable[[np.ndarray], np.ndarray], options["jac"])
        start.append((objective(initial), float(jac(initial)[0])))
        return minimize(objective, initial, **options)

    model = GaussianProcessSurrogate(
        kernel="exponential",
        basis="zero",
        kernel_candidates=None,
        basis_candidates=None,
        standardize=False,
        # Scaling 1e15 and 1e15 + 0.125 before subtraction would round them to one point.
        length_scale=1.11,
        signal_standard_deviation=1.0,
        noise_standard_deviation=0.1,
        optimize_hyperparameters=("length_scale",),
        optimizer=recording_minimize,
        fit_failure_action="error",
    ).fit(np.array([[1e15], [1e15 + 0.125]]), np.array([[0.0], [1.0]]))
    [(start_value, start_gradient)] = start
    assert np.isfinite(start_gradient) and start_gradient != 0.0
    likelihood = model.fitted_log_marginal_likelihood
    assert likelihood is not None
    assert likelihood[0] > -start_value + 1.0


def test_gradient_free_fit_without_the_unused_gradient_keeps_ordinary_fits() -> None:
    """Skipping the unused gradient leaves a gradient-free fit unchanged to the bit."""
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    y = np.sin(3.0 * x[:, 0])
    # Nelder-Mead reads only likelihood values, so both fits see the same values.
    fits = [
        GaussianProcessSurrogate(
            kernel="matern52",
            kernel_candidates=None,
            basis_candidates=None,
            optimizer_method="Nelder-Mead",
            skip_unused_gradient=skip,
        ).fit(x, y)
        for skip in (False, True)
    ]
    np.testing.assert_array_equal(
        cast(np.ndarray, fits[1].fitted_length_scale), cast(np.ndarray, fits[0].fitted_length_scale)
    )
    query = np.array([[-0.2], [0.35]])
    np.testing.assert_array_equal(fits[1].predict(query).mean, fits[0].predict(query).mean)


@pytest.mark.parametrize("improved", [True, False])
def test_line_search_stop_converges_only_after_an_improvement(improved: bool) -> None:
    """An L-BFGS-B ABNORMAL line-search stop counts as converged only after an improvement."""
    calls: list[int] = []

    def line_search_stop(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Report an ABNORMAL stop at the start or, after an improvement, at the SciPy optimum."""
        calls.append(initial.size)
        stalled = not improved and len(calls) == 1
        point = initial if stalled else minimize(objective, initial, **options).x
        return OptimizeResult(
            success=False, status=2, x=point, fun=objective(point), message="ABNORMAL: "
        )

    samples, measures = oscillating_quadratic()
    model = GaussianProcessSurrogate(
        kernel="matern52",
        kernel_candidates=None,
        basis_candidates=None,
        optimizer=line_search_stop,
    ).fit(samples, measures)
    # A stalled stop runs the recovery fit, whose optimizer call returns an improved iterate.
    assert model.used_fallback == (not improved,)
    expected_kinds = (None,) if improved else ("convergence",)
    assert model.fit_failure_kinds == expected_kinds


def test_native_gaussian_process_searches_discrete_families() -> None:
    """GP family selection picks the kernel and basis with the lowest cross-validated score."""
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    y = np.sin(2.0 * x)
    model = fixed_gp(
        kernel_candidates=("squared_exponential", "matern32"),
        basis_candidates=("constant", "linear"),
        model_selection_folds=3,
    ).fit(x, y)
    (selected_kernel,) = model.selected_kernel
    (selected_basis,) = model.selected_basis
    assert selected_kernel in {"squared_exponential", "matern32"}
    assert selected_basis in {"constant", "linear"}
    (output_scores,) = model.model_selection_scores
    assert len(output_scores) == 4
    scores = {(kernel, basis): score for kernel, basis, score in output_scores}
    selected_score = scores[(selected_kernel, selected_basis)]
    assert np.isfinite(selected_score)
    assert selected_score == pytest.approx(min(scores.values()), abs=1e-12)
    assert_allclose(model.predict(x[:2]).mean, y[:2], atol=1e-5)


def test_default_selection_scores_twenty_family_pairs_per_output() -> None:
    """Default selection scores 20 kernel-basis pairs per output in kernel-then-basis order."""
    x = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0], np.sin(3.0 * x[:, 0])))
    model = GaussianProcessSurrogate(
        optimize_hyperparameters=False,
        signal_standard_deviation=1.0,
        noise_standard_deviation=1e-3,
    ).fit(x, y)
    kernels = ("exponential", "matern32", "matern52", "rational_quadratic", "squared_exponential")
    bases = ("zero", "constant", "linear", "quadratic")
    expected_pairs = [(kernel, basis) for kernel in kernels for basis in bases]
    # Fixed covariance settings keep the 100 scoring fits per output cheap.
    assert model.model_selection_fit_count == (100, 100)
    for scores in model.model_selection_scores:
        assert [(kernel, basis) for kernel, basis, _ in scores] == expected_pairs
    # The affine output is exact with the linear or quadratic basis, so the first of
    # them in kernel-then-basis order with a roundoff-level score wins.
    assert model.selected_basis[0] in {"linear", "quadratic"}
    assert_allclose(model.predict(np.array([[0.25]])).mean[:, 0], [1.5], atol=1e-6)


def test_gp_selection_threads_reproduce_the_serial_selection() -> None:
    """Family scoring on threads gives the scores, counts, and fit of the serial run."""
    x = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0], np.sin(3.0 * x[:, 0])))
    options: dict[str, object] = {
        "optimize_hyperparameters": False,
        "signal_standard_deviation": 1.0,
        "noise_standard_deviation": 1e-3,
    }
    # Each scoring fit builds its own generator, so threads change only when a pair runs.
    serial = GaussianProcessSurrogate(**options).fit(x, y)  # type: ignore[arg-type]
    threaded = GaussianProcessSurrogate(model_selection_workers=3, **options).fit(x, y)  # type: ignore[arg-type]
    assert threaded.model_selection_scores == serial.model_selection_scores
    assert threaded.model_selection_fit_count == serial.model_selection_fit_count
    assert threaded.selected_kernel == serial.selected_kernel
    assert threaded.selected_basis == serial.selected_basis
    query = np.array([[-0.3], [0.45]])
    np.testing.assert_array_equal(threaded.predict(query).mean, serial.predict(query).mean)


def test_gp_selection_threads_keep_caller_kernels_on_the_calling_thread() -> None:
    """A callable candidate kernel runs only on the calling thread, even with several workers."""
    threads: set[int] = set()

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Record the calling thread and return a squared-exponential covariance."""
        threads.add(threading.get_ident())
        return np.exp(-0.5 * np.sum(((left[:, None, :] - right[None, :, :]) / length) ** 2, 2))

    fixed_gp(
        kernel_candidates=(covariance, "matern52"),
        basis_candidates=("constant", "linear"),
        model_selection_folds=2,
        model_selection_workers=4,
    ).fit(np.linspace(-1.0, 1.0, 8)[:, None], np.sin(np.linspace(-1.0, 1.0, 8)))
    assert threads == {threading.get_ident()}


def test_gp_update_without_selection_refits_the_kept_families() -> None:
    """An update between family selections refits only the kept kernel and basis."""
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    y = np.sin(3.0 * x) + 0.5 * x
    options: dict[str, object] = {
        "kernel_candidates": ("squared_exponential", "matern52"),
        "basis_candidates": ("constant",),
        "model_selection_folds": 2,
    }
    order = np.r_[0:12:2, 1:12:2, 5]
    model = GaussianProcessSurrogate(family_selection_interval=2, **options)  # type: ignore[arg-type]
    model.fit(x[order[:8]], y[order[:8]])
    assert model.model_selection_fit_count == (4,)
    assert model.model_selection_rows == 8
    scores = model.model_selection_scores
    model.update(x[order[8:10]], y[order[8:10]])
    assert model.model_selection_fit_count == (0,)
    assert model.model_selection_rows == 8
    assert model.model_selection_scores == scores
    (kernel,) = model.selected_kernel
    reference = GaussianProcessSurrogate(
        kernel=kernel, basis="constant", kernel_candidates=None, basis_candidates=None
    ).fit(x[order[:10]], y[order[:10]])
    query = np.array([[-0.9], [0.05], [0.7]])
    # Both run the same continuous fit on the same rows, so the means agree bit for bit.
    np.testing.assert_array_equal(model.predict(query).mean, reference.predict(query).mean)
    # The second update selects on 12 rows: 2 kernels x 1 basis x 2 folds = 4 scoring fits.
    model.update(x[order[10:12]], y[order[10:12]])
    assert model.model_selection_fit_count == (4,)
    assert model.model_selection_rows == 12


def test_gp_update_warm_start_begins_at_the_previous_fitted_settings() -> None:
    """A warm-started update starts the optimizer at the previous fitted settings."""
    starts: list[np.ndarray] = []

    def recording_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Record the start vector and run SciPy."""
        starts.append(np.array(initial))
        return minimize(objective, initial, **options)

    x = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.sin(3.0 * x[:, 0])
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=None,
        family_selection_interval=None,
        update_warm_start=True,
        optimizer=recording_minimize,
    ).fit(x[:8], y[:8])
    previous_length = float(cast(np.ndarray, model.fitted_length_scale)[0, 0])
    previous_signal = cast(tuple[float], model.fitted_signal_standard_deviation)[0]
    previous_noise = float(cast(np.ndarray, model.fitted_noise_standard_deviation)[0])
    model.update(x[8:], y[8:])
    # The length scale keeps its design-unit length under the new standardization.
    length = previous_length * np.std(x[:8], ddof=1) / np.std(x, ddof=1)
    lower_bound = max(1e-3, 0.01 * np.std(y, ddof=1))
    # The noise entry keeps the smallest offset 1e-3 above the new lower bound.
    noise_offset = max(previous_noise - lower_bound, 1e-3)
    expected = [np.log(length), np.log(previous_signal), np.log(noise_offset)]
    assert len(starts) == 2
    assert_allclose(starts[1], expected, rtol=1e-12)


@pytest.mark.parametrize("rows,budget,accepted", [(6, 13, True), (6, 12, False), (1, 1, True)])
def test_gp_model_selection_budget_counts_the_fits_that_run(
    rows: int, budget: int, accepted: bool
) -> None:
    """The selection budget counts the scoring fits that run plus the final fit."""
    model = fixed_gp(
        kernel_candidates=("matern32", "matern52"),
        basis_candidates=("zero", "constant"),
        model_selection_folds=3,
        maximum_model_selection_fits=budget,
    )
    # 2 kernels x 2 bases x 3 folds = 12 scoring fits plus the final fit. One row has no fold.
    x = np.arange(float(rows))[:, None]
    if accepted:
        model.fit(x, x)
        assert model.model_selection_fit_count == ((12,) if rows > 1 else (0,))
    else:
        with pytest.raises(ValueError, match="maximum_model_selection_fits"):
            model.fit(x, x)


def test_gp_search_scores_a_failing_candidate_as_infinite() -> None:
    """A candidate kernel whose scoring fits fail scores infinity and cannot win."""

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return the indefinite covariance 2 - [i == j], which Cholesky factorization rejects."""
        del length
        return 2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0], right.shape[0])

    x = np.linspace(-1.0, 1.0, 6)[:, None]
    model = fixed_gp(
        # The recovery kernel is the second candidate, so a recovery score could tie and win.
        kernel_candidates=(indefinite_covariance, "squared_exponential"),
        length_scale=1.0,
        model_selection_folds=3,
    ).fit(x, np.sin(x))
    scores = {kernel: score for kernel, _, score in model.model_selection_scores[0]}
    assert scores[indefinite_covariance] == np.inf
    assert np.isfinite(scores["squared_exponential"])
    assert model.selected_kernel == ("squared_exponential",)
    assert model.used_fallback == (False,)
    # Four fits: the failed first fold, then the three folds of the second kernel.
    assert model.model_selection_fit_count == (4,)


def test_gp_selection_keeps_the_first_pair_when_every_candidate_fails() -> None:
    """When every candidate pair fails, the final fit uses the first pair and then recovers."""

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return the indefinite covariance 2 - [i == j], which Cholesky factorization rejects."""
        del length
        return 2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0], right.shape[0])

    x = np.linspace(-1.0, 1.0, 6)[:, None]
    model = fixed_gp(
        kernel_candidates=(indefinite_covariance,),
        basis_candidates=("zero", "constant"),
        model_selection_folds=3,
        fallback_options={
            "kernel": "squared_exponential",
            "basis": "constant",
            "kernel_candidates": None,
            "basis_candidates": None,
        },
    ).fit(x, np.sin(x))
    assert [score for _, _, score in model.model_selection_scores[0]] == [np.inf, np.inf]
    # The first scoring fold fails for both pairs, so each pair runs one fit.
    assert model.model_selection_fit_count == (2,)
    assert model.selected_kernel == (indefinite_covariance,)
    assert model.selected_basis == ("zero",)
    assert model.used_fallback == (True,)
    assert model.fit_failure_kinds == ("numerical",)
    assert np.all(np.isfinite(model.predict(x).mean))


@pytest.mark.parametrize("writeable", [True, False])
def test_gp_fit_leaves_a_cached_kernel_matrix_unchanged(writeable: bool) -> None:
    """A fit leaves a cached kernel matrix unchanged and gives repeatable predictions."""
    cached = np.array([[1.0, 0.5], [0.5, 1.0]])
    original = cached.copy()
    cached.flags.writeable = writeable

    def cached_kernel(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Return the same cached matrix on every call."""
        return cached

    x = np.array([[0.0], [1.0]])
    y = np.array([[0.0], [1.0]])

    def fitted_mean() -> np.ndarray:
        """Fit a new model and return its means at the training designs."""
        model = fixed_gp(
            kernel=cached_kernel,
            basis="zero",
            standardize=False,
            noise_standard_deviation=np.sqrt(0.2),
        )
        return model.fit(x, y).predict(x).mean

    # The fit adds the noise variance 0.2 to a copy, so the cached diagonal stays 1.
    first = fitted_mean()
    second = fitted_mean()
    assert_allclose(cached, original, atol=0.0)
    assert_allclose(second, first, atol=0.0)


def test_gp_selection_preserves_output_order_and_uncertainty() -> None:
    """Output selection keeps the requested order and the uncertainty scale of each output."""
    model = fixed_gp(
        basis="linear",
        signal_standard_deviation=None,
        noise_standard_deviation=None,
        noise_standard_deviation_lower_bound=None,
    ).fit(np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]]))
    prediction = predict_measures(model, np.array([[0.5], [1.5]]), [1, 0, 1])
    assert_allclose(prediction.mean, [[2.5, 2.0, 2.5], [1.5, 4.0, 1.5]], atol=1e-9)
    assert prediction.standard_deviation is not None
    # The first output has twice the response spread of the second.
    assert_allclose(
        prediction.standard_deviation[:, 1], 2 * prediction.standard_deviation[:, 0], atol=1e-10
    )
    assert_allclose(
        prediction.standard_deviation[:, 2], prediction.standard_deviation[:, 0], atol=1e-10
    )
    assert_allclose(predict_measures(model, np.array([[0.5]]), []).mean, [[2.0, 2.5]], atol=1e-9)


def test_gp_mean_only_prediction_returns_the_means_of_predict() -> None:
    """``predict_mean`` returns the exact means of ``predict`` and no uncertainty."""
    rng = np.random.default_rng(3)
    designs = rng.uniform(-1.0, 1.0, size=(12, 2))
    responses = np.column_stack(
        (np.sin(3.0 * designs[:, 0]) + designs[:, 1], designs[:, 0] * designs[:, 1])
    )
    model = GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None).fit(
        designs, responses
    )
    query = rng.uniform(-1.0, 1.0, size=(7, 2))
    full = model.predict(query)
    mean_only = model.predict_mean(query)
    np.testing.assert_array_equal(mean_only.mean, full.mean)
    assert mean_only.standard_deviation is None
    assert mean_only.uncertainty_kind is None
    np.testing.assert_array_equal(model.predict_mean(query, [1]).mean, full.mean[:, [1]])


def test_mean_only_routes_keep_the_means_of_an_overridden_gp_predict() -> None:
    """Mean-only routes keep the means of a GP subclass that overrides ``predict``."""

    class ShiftedSurrogate(GaussianProcessSurrogate):
        """Add 10 to every predicted mean of the base GP."""

        def predict(
            self,
            design_samples: np.ndarray,
            *,
            uncertainty_kind: Literal["response", "latent"] | None = None,
            measure_index: MeasureSelection = None,
        ) -> Prediction:
            """Return the base prediction with every mean shifted by 10."""
            base = super().predict(
                design_samples, uncertainty_kind=uncertainty_kind, measure_index=measure_index
            )
            return Prediction(base.mean + 10.0, base.standard_deviation, base.uncertainty_kind)

    x = np.linspace(0.0, 1.0, 6)[:, None]
    model = ShiftedSurrogate(
        basis="linear",
        length_scale=0.5,
        signal_standard_deviation=1.0,
        noise_standard_deviation=0.1,
        optimize_hyperparameters=False,
        kernel_candidates=None,
        basis_candidates=None,
    ).fit(x, x)
    pool = np.array([[0.2], [0.8]])
    np.testing.assert_array_equal(model.predict_mean(pool).mean, model.predict(pool).mean)
    np.testing.assert_array_equal(model.predict_mean(pool, 0).mean, model.predict(pool).mean)
    # The fit interpolates y = x. With both limits at 10.2, the shifted means put 0.2 on the
    # limit, while the base posterior means would put 0.8 there.
    selection = sample_limit_random(
        model,
        Box(np.array([0.0]), np.array([1.0])),
        0,
        10.2,
        10.2,
        2,
        sampling_function=lambda box, count, rng: pool.copy(),
    )
    np.testing.assert_array_equal(selection.designs, [[0.2]])


def test_gp_empty_selection_and_query_bypass_covariance() -> None:
    """Zero-row queries and zero-column selections do not call the covariance kernel."""
    control = {"reject_queries": False}

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Return a squared-exponential covariance until queries are forbidden."""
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
    """A failed output is refitted with ``fallback_options`` on the same finite rows."""

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return the indefinite covariance 2 - [i == j], which Cholesky factorization rejects."""
        del length
        return 2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0], right.shape[0])

    model = fixed_gp(
        kernel=indefinite_covariance,
        basis="zero",
        noise_standard_deviation=0.5,
        standardize=False,
        fallback_options={
            "kernel": "squared_exponential",
            "basis": "zero",
            "length_scale": 1.0,
            "optimize_hyperparameters": False,
        },
    ).fit(
        np.array([[np.nan], [0.0], [0.0], [1.0]]),
        np.array([[10.0, 20.0], [2.0, 4.0], [2.0, 4.0], [np.inf, 30.0]]),
    )
    assert_allclose(model.design_samples, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(model.measures, [[2.0, 4.0], [2.0, 4.0]], atol=1e-12)
    assert model.used_fallback == (True, True)
    assert all(kind == "numerical" for kind in model.fit_failure_kinds)
    assert all(reason for reason in model.fit_failures)
    # Recovery: zero basis, unit signal, noise variance 0.25, two repeated rows of covariance 1.
    # Mean factor 2 / 2.25 = 8 / 9; response variance 1 - 2 / 2.25 + 0.25 = 13 / 36.
    response = model.predict(np.array([[0.0]]))
    assert_allclose(response.mean, [[1.77777777778, 3.55555555556]], atol=1e-10)
    assert_allclose(response.standard_deviation, [[0.60092521258, 0.60092521258]], atol=1e-10)
    latent = model.predict(np.array([[0.0]]), uncertainty_kind="latent")
    assert_allclose(latent.standard_deviation, [[0.33333333333, 0.33333333333]], atol=1e-10)


@pytest.mark.parametrize("failure", [RuntimeError, ZeroDivisionError])
@pytest.mark.parametrize("search", [False, True])
def test_gp_unrelated_callback_errors_propagate(failure: type[Exception], search: bool) -> None:
    """Unrelated kernel callback errors propagate instead of becoming a recovery fit."""

    def invalid_covariance(*_: object) -> Never:
        """Raise the parametrized callback error."""
        raise failure("controlled callback defect")

    model = fixed_gp(
        kernel=invalid_covariance,
        basis_candidates=("constant", "linear") if search else None,
        model_selection_folds=2,
    )
    with pytest.raises(failure, match="controlled callback defect"):
        model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0.0, 1.0, 2.0, 3.0]))


def test_malformed_gp_callback_does_not_become_a_different_model() -> None:
    """A kernel callback with a wrong output shape raises instead of using a fallback."""
    model = fixed_gp(kernel=lambda left, right, length: np.ones((1, 1)))
    with pytest.raises(ValueError, match="kernel"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))


def test_gp_strict_numerical_failure_keeps_primary_cause_and_prior_fit() -> None:
    """A strict numerical refit failure keeps its cause and the earlier fit."""
    model = fixed_gp(basis="linear", fit_failure_action="error").fit(
        np.array([[0.0], [1.0]]), np.array([1.0, 3.0])
    )

    def rejected_covariance(*_: object) -> Never:
        """Raise a numerical covariance failure."""
        raise np.linalg.LinAlgError("controlled covariance failure")

    model.kernel = rejected_covariance
    with pytest.raises(RuntimeError, match="Gaussian-process fitting") as caught:
        model.fit(np.array([[0.0], [1.0]]), np.array([10.0, 20.0]))
    assert isinstance(caught.value.__cause__, np.linalg.LinAlgError)
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-10)
    assert_allclose(model.measures, [[1.0], [3.0]], atol=1e-12)


def test_gp_failed_recovery_keeps_both_failures_and_prior_fit() -> None:
    """A failed recovery refit raises with both causes and keeps the earlier fit."""
    model = fixed_gp(
        basis="linear",
        standardize=False,
        fallback_options={
            "kernel": "squared_exponential",
            "length_scale": 1.0,
            "optimize_hyperparameters": False,
        },
    ).fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))

    def rejected_covariance(*_: object) -> Never:
        """Raise a numerical failure in the primary fit."""
        raise np.linalg.LinAlgError("controlled primary covariance failure")

    model.kernel = rejected_covariance
    with (
        # Raising underflow makes the recovery kernel reject designs 100 apart.
        np.errstate(under="raise"),
        pytest.raises(
            RuntimeError, match=r"primary LinAlgError.*fallback FloatingPointError"
        ) as caught,
    ):
        model.fit(np.array([[0.0], [100.0]]), np.array([1.0, 201.0]))
    assert isinstance(caught.value.__cause__.__cause__, FloatingPointError)
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-10)
    assert_allclose(model.measures, [[1.0], [3.0]], atol=1e-12)


@pytest.mark.parametrize(
    "name,value",
    [
        ("kernel", "missing"),
        ("basis", "missing"),
        ("noise_standard_deviation", -1.0),
        ("kernel", 17),
        ("basis", 17),
    ],
)
def test_invalid_pending_gp_configuration_preserves_prior_fit(
    name: str, value: str | float | int
) -> None:
    """An invalid pending setting raises ``ValueError`` and keeps the earlier predictions."""
    model = fixed_gp().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    before = model.predict(np.array([[0.25], [0.75]]))
    setattr(model, name, value)
    with pytest.raises(ValueError, match=name):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.25], [0.75]])).mean, before.mean, atol=1e-12)


def test_gp_pending_basis_and_kernel_changes_survive_a_failed_refit() -> None:
    """Pending basis and shape changes do not corrupt predictions after a failed refit."""
    x = np.array([[0.0], [0.5], [1.0]])
    gp = fixed_gp(kernel="rational_quadratic").fit(x, x * x)
    baseline = gp.predict(x).mean.copy()
    gp.basis = "linear"
    gp.rational_quadratic_alpha = 15
    with pytest.raises(ValueError):
        gp.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(gp.predict(x).mean, baseline, atol=1e-12)


def test_adding_an_output_leaves_the_first_output_unchanged() -> None:
    """Adding a rough second output leaves the fit and predictions of the first unchanged."""
    x = np.linspace(0.0, 1.0, 9)[:, None]
    smooth = np.sin(2.0 * x[:, 0])
    rough = np.sin(40.0 * x[:, 0])
    options: dict[str, object] = dict(
        kernel_candidates=("matern52", "squared_exponential"),
        basis_candidates=("constant",),
        model_selection_folds=3,
    )
    alone = GaussianProcessSurrogate(**options).fit(x, smooth)  # type: ignore[arg-type]
    paired = GaussianProcessSurrogate(**options).fit(  # type: ignore[arg-type]
        x, np.column_stack((smooth, rough))
    )
    query = np.linspace(0.05, 0.95, 7)[:, None]
    first = predict_measures(paired, query, 0)
    reference = alone.predict(query)
    # A shared covariance would move these values by orders of magnitude; the tolerance
    # only admits roundoff from the different memory layout of the response column.
    assert paired.selected_kernel[0] == alone.selected_kernel[0]
    assert_allclose(paired.fitted_length_scale[0], alone.fitted_length_scale[0], rtol=1e-8)
    assert_allclose(first.mean, reference.mean, rtol=1e-8, atol=1e-10)
    assert_allclose(first.standard_deviation, reference.standard_deviation, rtol=1e-8, atol=1e-10)


def test_rational_quadratic_fit_optimizes_its_shape() -> None:
    """A rational-quadratic fit optimizes its shape unless ``"shape"`` is excluded."""
    x = np.linspace(-1.0, 1.0, 6)[:, None]
    y = np.sin(2.0 * x[:, 0])
    sizes: list[int] = []

    def returning(values: list[float]) -> Callable[..., OptimizeResult]:
        """Build an optimizer that returns ``log(values)`` as a converged vector."""

        def optimizer(
            objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
        ) -> OptimizeResult:
            """Record the start size and return the chosen vector."""
            del options
            sizes.append(initial.size)
            solution = np.log(values)
            return OptimizeResult(
                success=True, x=solution, fun=objective(solution), message="converged"
            )

        return optimizer

    common: dict[str, object] = dict(
        kernel="rational_quadratic",
        kernel_candidates=None,
        basis_candidates=None,
        standardize=False,
        noise_standard_deviation_lower_bound=0.01,
    )
    # Vector order: log length scales, log shape, log signal, log(noise - lower bound).
    shaped = GaussianProcessSurrogate(
        **common,  # type: ignore[arg-type]
        optimizer=returning([0.5, 3.0, 2.0, 0.1]),
    ).fit(x, y)
    assert sizes == [4]
    (alpha,) = shaped.fitted_rational_quadratic_alpha
    (signal,) = shaped.fitted_signal_standard_deviation
    assert alpha == pytest.approx(3.0, rel=1e-12)
    assert signal == pytest.approx(2.0, rel=1e-12)
    assert_allclose(shaped.fitted_length_scale, [[0.5]], rtol=1e-12)
    assert_allclose(shaped.fitted_noise_standard_deviation, [0.11], rtol=1e-12)
    fixed_shape = GaussianProcessSurrogate(
        **common,  # type: ignore[arg-type]
        rational_quadratic_alpha=2.5,
        optimize_hyperparameters=("length_scale", "signal", "noise"),
        optimizer=returning([0.5, 2.0, 0.1]),
    ).fit(x, y)
    assert sizes == [4, 3]
    assert fixed_shape.fitted_rational_quadratic_alpha == (2.5,)


@pytest.mark.parametrize("value", ["kernelscale", "sigma", "lengthscale", "length scale"])
def test_optimization_names_have_no_aliases(value: str) -> None:
    """Only ``length_scale``, ``signal``, ``noise``, and ``shape`` name optimized settings."""
    with pytest.raises(ValueError, match="optimize_hyperparameters"):
        GaussianProcessSurrogate(optimize_hyperparameters=value)
    # The choice-name rule maps ``Length-Scale`` to the canonical name ``length_scale``.
    folded = GaussianProcessSurrogate(optimize_hyperparameters="Length-Scale")
    assert folded.optimize_hyperparameters == "length_scale"
