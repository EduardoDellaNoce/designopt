# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Gaussian process (GP) kernels, uncertainty, hyperparameters, and numerical recovery.

Kernel fixtures check interpolation and analytic prior limits far from the data.
Small two-point fits give closed-form posterior means and variances, and
scikit-learn's Gaussian process gives an independent posterior reference.
Fixed-covariance fits check the profiled (generalized least-squares) trend coefficient,
the zero-basis prior mean, the noise lower bound in response units, and the design
standardization.
Each output is an independent GP, so adding an output must not change another output.
Injected kernels and optimizers expose numerical failures and configuration errors.
A failed replacement fit must leave the earlier fitted predictions usable.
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
    """Create a Gaussian process (GP) test model with one family and fixed covariance settings.

    Parameters
    ----------
    **options : object
        Keyword settings forwarded to the controlled model or optimizer; defaults are described
        above.

    Returns
    -------
    GaussianProcessSurrogate
        Unfitted Gaussian-process model with the documented fixed defaults and caller overrides.

    Notes
    -----
    The defaults switch off the family selection and the continuous optimization. They set a unit
    signal standard deviation, so a native kernel has prior variance 1. They also set a noise
    standard deviation of 1e-4 (noise variance 1e-8) with a lower bound of 1e-12. The closed-form
    expectations of the tests assume these values. Keyword options replace them.
    """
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
    """Return nine samples of x**2 + 0.1*sin(8x) on [-1, 1].

    No inputs.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(samples, (samples[:, 0] ** 2 + 0.1 * np.sin(8 * samples[:, 0]))[:, None])``.
    """
    samples = np.linspace(-1.0, 1.0, 9)[:, None]
    return samples, (samples[:, 0] ** 2 + 0.1 * np.sin(8 * samples[:, 0]))[:, None]


def test_gaussian_process_interpolates_and_exposes_uncertainty() -> None:
    """A low-noise Gaussian process (GP) nearly reproduces observations with small uncertainty.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Conditioning the covariance model on observations constrains predictions at their designs. Small
    observation noise permits near interpolation. It leaves nonzero response uncertainty.

    Regression: Prevent low-noise Gaussian processes from losing interpolation or predictive
    uncertainty.
    """
    x = np.linspace(-1, 1, 7)[:, None]
    y = np.sin(x)
    model = fixed_gp(length_scale=0.5).fit(x, y)
    prediction = model.predict(x)
    assert_allclose(prediction.mean, y, atol=1e-5)
    assert prediction.standard_deviation is not None
    assert np.all(prediction.standard_deviation < 2e-4)


@pytest.mark.parametrize("kernel", NATIVE_KERNELS)
def test_native_kernels_interpolate_multi_output_training_observations(kernel: str) -> None:
    """Each built-in kernel reproduces two three-dimensional responses at its training designs.

    Parameters
    ----------
    kernel : str
        Native covariance family from the module's NATIVE_KERNELS parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent native kernels from changing multioutput interpolation at retained training
    designs.
    """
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
    """A linear basis with length scale 0.4 interpolates 2x + 1 and x² for each kernel.

    Parameters
    ----------
    kernel : str
        Native covariance family from the module's NATIVE_KERNELS parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent fixed length scales or selected response columns from changing during
    fitting.
    """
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
    """The profiled constant coefficient is 5 and leaves zero residuals, so the mean stays 5.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a constant profiled response from decaying outside the training range.
    """
    model = fixed_gp().fit(np.array([[-1.0], [0.0], [1.0]]), np.array([5.0, 5.0, 5.0]))
    prediction = model.predict(np.array([[-2.0], [-0.5], [2.0]]))
    assert_allclose(prediction.mean, np.full((3, 1), 5.0), rtol=1e-12, atol=1e-12)
    assert prediction.standard_deviation is not None
    assert np.all(np.isfinite(prediction.standard_deviation))
    assert np.all(prediction.standard_deviation >= 0.0)


def test_constant_basis_coefficient_is_the_generalized_least_squares_mean() -> None:
    """Far from the data the mean equals the profiled constant 1' C^-1 y / (1' C^-1 1).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two close designs are strongly correlated, so together they count about as one observation. The
    generalized least-squares (GLS) constant therefore differs from the plain response mean. Far
    from the data the cross-covariance vanishes, so the prediction equals that constant. The test
    builds the covariance ``C = K + 0.01 I`` of the squared-exponential kernel with length scale 1
    independently.

    Regression: Prevent the profiled constant trend from using the arithmetic rather than
    covariance-weighted mean.
    """
    x = np.array([[0.0], [0.1], [3.0]])
    y = np.array([0.0, 0.2, 3.0])
    model = fixed_gp(standardize=False, length_scale=1.0, noise_standard_deviation=0.1).fit(x, y)
    covariance = np.exp(-0.5 * (x - x.T) ** 2) + 0.01 * np.eye(3)
    ones = np.ones(3)
    expected = ones @ np.linalg.solve(covariance, y) / (ones @ np.linalg.solve(covariance, ones))
    assert abs(expected - np.mean(y)) > 0.1
    assert_allclose(model.predict(np.array([[1e3]])).mean, [[expected]], rtol=1e-10)


def test_zero_basis_prior_mean_is_zero_in_response_units() -> None:
    """With the zero basis, a far prediction returns the prior mean 0, not the data mean.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The responses near 10 are not centered, so no hidden intercept enters the model. Far from the
    data the latent deviation returns to the signal standard deviation 2.

    Regression: Prevent a zero-basis model from adding an undocumented response intercept.
    """
    model = fixed_gp(basis="zero", length_scale=1.0, signal_standard_deviation=2.0).fit(
        np.array([[0.0], [1.0]]), np.array([10.0, 12.0])
    )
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
    """Standardized designs use the sample deviation and the ``sqrt(eps)`` rule.

    Parameters
    ----------
    upper_design : float
        Case value: ``2.0``, ``2e-09``.
    expected_mean : float
        Case value: ``0.565217``, ``0.497512``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixed zero-basis Gaussian process (GP) has length scale 1, signal deviation 1, and noise
    deviation 0.1. It predicts at the midpoint of the designs 0 and ``upper_design``. For
    ``upper_design = 2`` the sample standard deviation ``sqrt(2)`` maps the designs to
    ``-1/sqrt(2)`` and ``1/sqrt(2)``, which gives the mean 0.565217. For ``upper_design = 2e-9`` the
    deviation is below ``sqrt(eps)``, where ``eps`` is the double-precision machine epsilon. The
    column then stays unchanged and the mean is 0.497512. A population deviation would give
    0.529566 for both.

    Regression: Prevent design standardization from using population deviation or scaling below
    the ``sqrt(eps)`` threshold.
    """
    model = fixed_gp(basis="zero", length_scale=1.0, noise_standard_deviation=0.1).fit(
        np.array([[0.0], [upper_design]]), np.array([0.0, 1.0])
    )
    prediction = model.predict(np.array([[0.5 * upper_design]]))
    assert_allclose(prediction.mean, [[expected_mean]], atol=1e-6)


def test_default_noise_lower_bound_is_set_in_response_units() -> None:
    """Each output gets the bound max(1e-3, 0.01 * std(y)) of its own responses.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The responses of the first output vary by about 1e-4, so the absolute part 1e-3 dominates and
    the fixed noise standard deviation 1e-5 rises to it. The second output varies by about 1e4, so
    its bound is 0.01 * std(y), the documented default lower bound
    ``max(1e-3, 0.01 * std(y))`` in response units.

    Regression: Prevent response-unit noise lower bounds from using another output's scale.
    """
    x = np.linspace(0.0, 1.0, 5)[:, None]
    pattern = np.array([0.0, 1.0, 0.0, -1.0, 0.0])
    y = np.column_stack((1e-4 * pattern, 1e4 * pattern))
    model = fixed_gp(noise_standard_deviation=1e-5, noise_standard_deviation_lower_bound=None).fit(
        x, y
    )
    expected_bounds = [1e-3, 0.01 * np.std(y[:, 1], ddof=1)]
    assert_allclose(model.fitted_noise_standard_deviation_lower_bound, expected_bounds, rtol=1e-12)
    assert_allclose(model.fitted_noise_standard_deviation, expected_bounds, rtol=1e-12)


def test_callable_kernel_returns_its_prior_variance_far_from_training() -> None:
    """Far from the data, the posterior returns the callable kernel's prior.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The kernel 2.5 * exp(-d**2 / 2) has prior variance 2.5. At distance 1000 the cross-covariance
    underflows to zero, so the zero-basis mean is 0, the latent deviation is sqrt(2.5), and the
    response deviation adds noise 0.1.

    Regression: Prevent callable-kernel far predictions from replacing the kernel's prior
    variance.
    """

    def kernel(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Return squared-exponential covariance with prior variance 2.5 and supplied coordinate
        scales.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        scale : np.ndarray
            Positive coordinate or response scale used by the stated numerical fixture.

        Returns
        -------
        np.ndarray
            ``2.5 * np.exp(-0.5 * squared)``.
        """
        squared = np.sum(((left[:, None, :] - right[None, :, :]) / scale) ** 2, axis=2)
        return 2.5 * np.exp(-0.5 * squared)

    model = fixed_gp(
        kernel=kernel,
        basis="zero",
        standardize=False,
        noise_standard_deviation=np.sqrt(0.1),
        length_scale=1.0,
    ).fit(np.array([[0.0], [1.0]]), np.array([[1.0], [2.0]]))
    query = np.array([[1000.0], [-1000.0]])
    latent = model.predict(query, uncertainty_kind="latent")
    response = model.predict(query, uncertainty_kind="response")
    assert_allclose(latent.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(latent.standard_deviation, np.sqrt([[2.5], [2.5]]), rtol=1e-12)
    assert_allclose(response.standard_deviation, np.sqrt([[2.6], [2.6]]), rtol=1e-12)


def test_callable_kernel_uses_its_nonstationary_self_diagonal() -> None:
    """At x = 20 the far-field variance equals the kernel diagonal 4 + 20² = 404.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The kernel depends on absolute position, not only coordinate separation; this is
    nonstationarity. Its diagonal scale is 4 + x².

    Regression: Prevent nonstationary kernels from using a constant rather than query-specific
    self covariance.
    """

    def scaled_kernel(left: np.ndarray, right: np.ndarray, length_scale: np.ndarray) -> np.ndarray:
        """Return squared-exponential covariance scaled to self variance 4 + x**2.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        length_scale : np.ndarray
            Positive covariance length scale, scalar or one value per design coordinate.

        Returns
        -------
        np.ndarray
            ``left_scale[:, None] * correlation * right_scale[None, :]``, using the controlled
            values described above.
        """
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
    """A callable kernel with an invalid self-covariance is rejected at fitting.

    Parameters
    ----------
    defect : str
        ``"asymmetric"`` changes one off-diagonal entry; ``"negative"`` makes one diagonal entry
        negative.
    message : str
        Expected part of the ``ValueError`` message.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A covariance is symmetric and has nonnegative variances on its diagonal. A native kernel has
    both properties by construction, so only a callable kernel needs the checks.

    Regression: Prevent the symmetry and diagonal checks of a caller kernel from being skipped.
    """

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Return a squared-exponential covariance with one defect.

        Parameters
        ----------
        left : np.ndarray
            Finite left designs.
        right : np.ndarray
            Finite right designs with the width of ``left``.
        length : np.ndarray
            Positive length scales, one per coordinate.

        Returns
        -------
        np.ndarray
            The covariance with entry ``[0, 1]`` raised by 0.5, or entry ``[0, 0]`` set to -1.
        """
        matrix = np.exp(-0.5 * np.sum(((left[:, None, :] - right[None, :, :]) / length) ** 2, 2))
        if defect == "asymmetric":
            matrix[0, 1] += 0.5
        else:
            matrix[0, 0] = -1.0
        return matrix

    with pytest.raises(ValueError, match=message):
        fixed_gp(kernel=covariance).fit(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 2.0, 0.5]))


def test_response_variance_adds_modeled_noise_to_latent_variance() -> None:
    """Response variance exceeds latent variance by the observation-noise variance of 0.25.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Latent uncertainty describes the underlying modeled response. Independent observation noise adds
    its variance to latent variance. At the single observation, the manual latent posterior variance
    is 1 - 1 / 1.25 = 0.2.

    Regression: Prevent response uncertainty from omitting or double-counting observation-noise
    variance.
    """
    model = fixed_gp(
        basis="zero", standardize=False, length_scale=1.0, noise_standard_deviation=0.5
    ).fit(np.array([[0.0]]), np.array([[0.0]]))
    response = model.predict(np.array([[0.0], [1.0]]))
    latent = model.predict(np.array([[0.0], [1.0]]), uncertainty_kind="latent")
    assert response.uncertainty_kind == "response"
    assert latent.uncertainty_kind == "latent"
    assert_allclose(response.mean, [[0.0], [0.0]], atol=1e-12)
    assert_allclose(response.standard_deviation**2 - latent.standard_deviation**2, 0.25, atol=1e-12)
    assert_allclose(latent.standard_deviation[0] ** 2, 0.2, atol=1e-12)


def test_latent_variance_matches_the_two_design_closed_form() -> None:
    """The latent variance of two correlated designs equals ``k(x, x) - k C^-1 k'``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The designs 0 and 1 with a squared-exponential kernel of unit length scale and noise 0.5
    give ``C = [[1.25, rho], [rho, 1.25]]`` with ``rho = exp(-0.5)``. The query 0.5 has
    ``k = [a, a]`` with ``a = exp(-0.125)``, an eigenvector of ``C``, so
    ``k C^-1 k' = 2 a**2 / (1.25 + rho)``. The query 0 has ``k = [1, rho]``, so
    ``k C^-1 k' = (1.25 - 0.75 rho**2) / (1.25**2 - rho**2)`` by the 2-by-2 inverse.
    The off-diagonal covariance enters both values.

    Regression: Prevent the posterior-variance solve from dropping the coupling between
    correlated training designs.
    """
    model = fixed_gp(
        basis="zero", standardize=False, length_scale=1.0, noise_standard_deviation=0.5
    ).fit(np.array([[0.0], [1.0]]), np.array([[0.0], [0.0]]))
    latent = model.predict(np.array([[0.5], [0.0]]), uncertainty_kind="latent")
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
    """Vanishing far covariance gives a finite prior mean and uncertainty.

    Parameters
    ----------
    kernel : str
        Case value: ``'matern32'``, ``'matern52'``.
    length_scale : float
        Case value: ``1.0``, ``1e-100``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    By symmetry, the profiled constant of the two responses 0 and 1 is 0.5. The far response
    deviation is the unit signal standard deviation, plus negligible noise.

    Regression: Prevent distant finite Matern queries from producing nonfinite means or
    deviations.
    """
    model = fixed_gp(kernel=kernel, length_scale=length_scale).fit(
        np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])
    )
    prediction = model.predict(np.array([[1e200]]))
    assert_allclose(prediction.mean, [[0.5]], atol=1e-12)
    assert_allclose(prediction.standard_deviation, [[1.0]], atol=1e-7)


@pytest.mark.parametrize("alpha", [1e20, 1e308])
def test_rational_quadratic_large_shape_has_the_squared_exponential_limit(alpha: float) -> None:
    """Large positive shape retains ordinary distances and the analytic limit predictions.

    Parameters
    ----------
    alpha : float
        Case value: ``1e+20``, ``1e+308``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent large rational-quadratic shape from losing its squared-exponential limit.
    """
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
    """A small shape can retain covariance even when squared distance cannot be stored.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent overflowing squared distances from erasing a rational-quadratic heavy
    covariance tail.
    """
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
    """Uncorrelated observations keep unit self covariance, so the mean at y = 1 is 1/1.1.

    Parameters
    ----------
    kernel : str
        Native covariance family from the module's NATIVE_KERNELS parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent tiny length scales from corrupting covariance at coincident designs.
    """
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
    """Each start ends at its own optimum; the fit keeps the lowest negative log likelihood.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The injected optimizer runs SciPy from every start and records each result. The optimized vector
    of the squared-exponential kernel holds the log length scale, the log signal standard deviation,
    and ``log(sigma - lower_bound)`` of the noise. The first start uses the data-based values; four
    more starts are drawn from the start ranges with the default seed.

    Regression: Prevent multistart fitting from retaining a worse-likelihood solution.
    """
    samples, measures = oscillating_quadratic()
    outcomes: list[tuple[bool, float, float]] = []

    def recording_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Run SciPy from one start and record its status, likelihood, and length scale.

        Parameters
        ----------
        objective : Callable[[np.ndarray], float]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        OptimizeResult
            ``result``.
        """
        result = minimize(objective, initial, **options)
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
    """With fixed settings, each native kernel gives scikit-learn's posterior.

    Parameters
    ----------
    kernel : str
        Case value: ``'squared_exponential'``, ``'exponential'``, ``'matern32'``, ``'matern52'``,
        ``'rational_quadratic'``.
    reference : Kernel
        Independent scikit-learn covariance kernel with the same fixed family and scale.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both models use length scale 0.7, unit signal variance, noise variance 0.01, a zero mean, and
    unscaled data. They therefore condition the same Gaussian prior on the same observations.
    scikit-learn returns the latent deviation, which excludes the noise. The comparison is an
    independent reference for the covariance formulas and the Cholesky-based conditioning.

    Regression: Prevent native covariance conditioning from differing from an independent
    fixed-kernel posterior.
    """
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
    expected = GaussianProcessRegressor(reference, alpha=0.01, optimizer=None).fit(x, y)
    expected_mean, expected_deviation = expected.predict(query, return_std=True)
    latent = model.predict(query, uncertainty_kind="latent")
    assert_allclose(latent.mean[:, 0], expected_mean, rtol=1e-9, atol=1e-12)
    assert_allclose(latent.standard_deviation[:, 0], expected_deviation, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "option", [{"kernel": "ardsquaredexponential"}, {"basis": "purequadratic"}]
)
def test_gp_rejects_undocumented_kernel_and_basis_names(option: dict[str, str]) -> None:
    """Only the documented names select a native kernel or basis.

    Parameters
    ----------
    option : dict[str, str]
        Case value: ``{'kernel': 'ardsquaredexponential'}``, ``{'basis': 'purequadratic'}``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The name ``ardsquaredexponential`` resembles ``squared_exponential``, and ``purequadratic``
    resembles ``quadratic``. Accepting such a spelling would make it an alias. Every undocumented
    spelling therefore raises instead of selecting a family.

    Regression: Prevent undocumented kernel and basis spellings from silently selecting a family.
    """
    with pytest.raises(ValueError, match=next(iter(option))):
        GaussianProcessSurrogate(**option)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["basisfunction", "kernelfunction", ("noise", "basisfunction")])
def test_optimization_rejects_discrete_choice_names(value: str | tuple[str, str]) -> None:
    """Likelihood optimization changes only length scales, signal, noise, and shape.

    Parameters
    ----------
    value : str | tuple[str, str]
        Case value: ``'basisfunction'``, ``'kernelfunction'``, ``('noise', 'basisfunction')``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The names ``basisfunction`` and ``kernelfunction`` name discrete family choices, which
    ``basis_candidates`` and ``kernel_candidates`` select. The option rejects them instead of
    accepting a request that optimizes nothing.

    Regression: Prevent discrete family names from being accepted as continuous optimization
    controls.
    """
    with pytest.raises(ValueError, match="optimize_hyperparameters"):
        GaussianProcessSurrogate(optimize_hyperparameters=value)  # type: ignore[arg-type]


def test_invalid_optimizer_configuration_is_rejected_at_construction() -> None:
    """An unknown SciPy method and a non-mapping option set fail before any fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed optimizer configuration from reaching a fit.
    """
    with pytest.raises(ValueError, match="optimizer_method"):
        GaussianProcessSurrogate(optimizer_method="not-a-scipy-method")
    with pytest.raises(TypeError, match="optimizer_options"):
        GaussianProcessSurrogate(optimizer_options=[])  # type: ignore[arg-type]


def test_optimizer_nonconvergence_uses_explicit_fallback_metadata() -> None:
    """A primary optimizer failure refits that output with the fitted default recovery.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The injected optimizer reports nonconvergence on its first call, the primary fit, and runs SciPy
    afterward. The recovery fit therefore fits a squared-exponential kernel with a constant basis by
    marginal likelihood and records a convergence failure.

    Regression: Prevent optimizer nonconvergence from losing explicit fitted-fallback evidence.
    """
    calls: list[int] = []

    def first_call_fails(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult | SimpleNamespace:
        """Report nonconvergence once, then optimize normally.

        Parameters
        ----------
        objective : Callable[[np.ndarray], float]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        OptimizeResult | SimpleNamespace
            ``minimize(objective, initial, **options)``.
        """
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
    """When the recovery fit also fails, the fit raises and names both failures.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent failed primary and recovery fits from returning an apparently fitted model.
    """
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
    """The ``jac`` callable of a native kernel is the gradient of the objective.

    Parameters
    ----------
    kernel : str
        Native covariance family from the module's NATIVE_KERNELS parameter table.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The check uses a linear basis, so the profiled trend coefficients change with the covariance
    settings. Central differences with step 1e-5 on this well-conditioned fit have truncation and
    rounding errors far below the tolerance 1e-6.

    Regression: Prevent native likelihood gradients from differing from finite differences after
    trend profiling.
    """
    rng = np.random.default_rng(11)
    x = rng.uniform(-1.0, 1.0, size=(10, 2))
    y = np.sin(3.0 * x[:, 0]) + x[:, 1] ** 2 + 0.05 * rng.standard_normal(10)
    checked: list[int] = []

    def checking_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Compare the gradient with central differences away from the start, then optimize.

        Parameters
        ----------
        objective : Callable[[np.ndarray], float]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        OptimizeResult
            ``minimize(objective, initial, **options)``.
        """
        jac = cast(Callable[[np.ndarray], np.ndarray], options["jac"])
        point = initial + np.linspace(-0.3, 0.4, initial.size)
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
    """The shape of a rational-quadratic fit has a finite gradient where ``r**2`` overflows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With the length scale ``1e-307``, the scaled distance ``r**2`` of distinct designs overflows,
    so the covariance uses ``log(r**2)``. The heavy tail ``(1 + u)**(-alpha)`` with
    ``u = r**2 / (2 alpha)`` then still gives correlations near 0.24 for ``alpha = 1e-3``, and the
    shape derivative ``alpha K (u / (1 + u) - log(1 + u))`` is finite. The gradient reads the same
    logarithmic distances, so the shape fit converges.

    Regression: Prevent an overflowing ``r**2`` in the rational-quadratic gradient from rejecting
    every shape setting as nonfinite.
    """
    model = GaussianProcessSurrogate(
        kernel="rational_quadratic",
        basis="constant",
        kernel_candidates=None,
        basis_candidates=None,
        standardize=False,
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
    """Two distinct designs near ``1e15`` give a nonzero length gradient and a better fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The designs ``1e15`` and ``1e15 + 0.125`` are not standardized. Divided by the length
    scale 1.11 before subtraction, they round to one point, so a distance formed that way is
    0 and the exponential factor ``R / r`` gives a zero length gradient. Subtraction before
    scaling keeps ``r**2 = (0.125 / 1.11)**2``, so the optimizer gets a nonzero gradient and
    raises the log marginal likelihood from its start.

    Regression: Prevent the shared scaled distances from giving a zero length-scale gradient
    for distinct designs with a large common offset.
    """
    start: list[tuple[float, float]] = []

    def recording_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Record the objective and the length gradient at the start, then optimize.

        Parameters
        ----------
        objective : Callable[[np.ndarray], float]
            Negative log marginal likelihood of the optimizer vector.
        initial : np.ndarray
            Start vector; its one entry is the logarithm of the length scale.
        **options : object
            SciPy controls, including the gradient callable ``jac``.

        Returns
        -------
        OptimizeResult
            ``minimize(objective, initial, **options)``.
        """
        jac = cast(Callable[[np.ndarray], np.ndarray], options["jac"])
        start.append((objective(initial), float(jac(initial)[0])))
        return minimize(objective, initial, **options)

    model = GaussianProcessSurrogate(
        kernel="exponential",
        basis="zero",
        kernel_candidates=None,
        basis_candidates=None,
        standardize=False,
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
    """Skipping the unused gradient of a gradient-free method keeps an ordinary fit unchanged.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Nelder-Mead reads only likelihood values. The analytic gradient matters for it only through
    the rejection of a setting with a finite value and a nonfinite gradient, which does not occur
    for these ordinary data. Both fits therefore see the same values and end with the same bits.

    Regression: Prevent ``skip_unused_gradient`` from changing the likelihood values that a
    gradient-free optimizer sees.
    """
    x = np.linspace(-1.0, 1.0, 12)[:, None]
    y = np.sin(3.0 * x[:, 0])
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
    """An L-BFGS-B ``ABNORMAL`` line-search stop keeps its iterate only if it improved.

    Parameters
    ----------
    improved : bool
        Case value: ``True``, ``False``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The injected optimizer reports the SciPy L-BFGS-B line-search stop. With an iterate that lowered
    the objective, the fit keeps it. An iterate equal
    to the start is nonconvergence, so the recovery fit runs. The recovery fit uses the same
    optimizer; its call returns an improved iterate.

    Regression: Prevent a stalled abnormal line-search stop from being accepted as convergence.
    """
    calls: list[int] = []

    def line_search_stop(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Return the initial vector on a stalled first call, else the optimized vector.

        Parameters
        ----------
        objective : Callable[[np.ndarray], float]
            Optimizer objective with the input and output types shown in its callable annotation.
        initial : np.ndarray
            Real optimizer start vector, unless this parameter selects the initialization branch.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        OptimizeResult
            ``OptimizeResult(success=False, status=2, x=point, fun=objective(point),
            message='ABNORMAL: ')``.
        """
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
    assert model.used_fallback == (not improved,)
    expected_kinds = (None,) if improved else ("convergence",)
    assert model.fit_failure_kinds == expected_kinds


def test_native_gaussian_process_searches_discrete_families() -> None:
    """Gaussian process (GP) selection reports the kernel and basis with the lowest cross-validated
    score.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Cross-validation assesses predictions on observation groups withheld from the corresponding
    fits. The selection runs separately for the single output.

    Regression: Prevent discrete Gaussian-process selection from choosing a family above the
    minimum validation loss.
    """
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
    """The default compares five kernels and four bases, in order.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each output gets its own 20 scores in kernel-then-basis order and its own choice. Fixed
    covariance settings keep the 100 scoring fits per output cheap.

    Regression: Prevent default family selection from omitting ordered kernel-basis pairs or
    output-specific scores.
    """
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
    assert model.model_selection_fit_count == (100, 100)
    for scores in model.model_selection_scores:
        assert [(kernel, basis) for kernel, basis, _ in scores] == expected_pairs
    # The affine output is exact with the linear or quadratic basis, so the first of
    # them in kernel-then-basis order with a roundoff-level score wins.
    assert model.selected_basis[0] in {"linear", "quadratic"}
    assert_allclose(model.predict(np.array([[0.25]])).mean[:, 0], [1.5], atol=1e-6)


def test_gp_selection_threads_reproduce_the_serial_selection() -> None:
    """Family scoring on threads gives the scores, counts, and fit of the serial run.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every scoring fit of an integer seed builds its own generator, and the calling thread
    scores the pairs in kernel-then-basis order. The threads therefore change only when a pair
    runs, not its result. Fixed covariance settings keep the 100 scoring fits per output cheap.

    Regression: Prevent the thread pool from changing scores, their order, the selected
    families, the fit counts, or the predictions.
    """
    x = np.linspace(-1.0, 1.0, 10)[:, None]
    y = np.column_stack((1.0 + 2.0 * x[:, 0], np.sin(3.0 * x[:, 0])))
    options: dict[str, object] = {
        "optimize_hyperparameters": False,
        "signal_standard_deviation": 1.0,
        "noise_standard_deviation": 1e-3,
    }
    serial = GaussianProcessSurrogate(**options).fit(x, y)  # type: ignore[arg-type]
    threaded = GaussianProcessSurrogate(model_selection_workers=3, **options).fit(x, y)  # type: ignore[arg-type]
    assert threaded.model_selection_scores == serial.model_selection_scores
    assert threaded.model_selection_fit_count == serial.model_selection_fit_count
    assert threaded.selected_kernel == serial.selected_kernel
    assert threaded.selected_basis == serial.selected_basis
    query = np.array([[-0.3], [0.45]])
    np.testing.assert_array_equal(threaded.predict(query).mean, serial.predict(query).mean)


def test_gp_selection_threads_keep_caller_kernels_on_the_calling_thread() -> None:
    """A callable kernel runs on the calling thread also with several selection workers.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A caller function need not be thread-safe, and its call order is visible to the caller. The
    selection therefore stays serial when a candidate kernel is callable.

    Regression: Prevent the selection thread pool from calling caller code on another thread.
    """
    threads: set[int] = set()

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Record the calling thread and return a squared-exponential covariance.

        Parameters
        ----------
        left : np.ndarray
            Finite left designs.
        right : np.ndarray
            Finite right designs with the width of ``left``.
        length : np.ndarray
            Positive length scales, one per coordinate.

        Returns
        -------
        np.ndarray
            ``exp(-0.5 * sum(((left - right) / length)**2))`` for every pair.
        """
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
    """An update between family selections fits only the kept kernel and basis.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With ``family_selection_interval=2``, the first update keeps the families of the fit and
    runs no scoring fit. Its model then equals a one-family fit of the kept pair on the combined
    rows, bit for bit, because both run the same continuous fit. The scores and the selection
    row count stay those of the fit. The second update selects again on all 12 rows: two
    kernels, one basis, and two folds give 4 scoring fits.

    Regression: Prevent an update without a selection from scoring candidates, from reporting a
    new selection, or from fitting another family.
    """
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
    np.testing.assert_array_equal(model.predict(query).mean, reference.predict(query).mean)
    model.update(x[order[10:12]], y[order[10:12]])
    assert model.model_selection_fit_count == (4,)
    assert model.model_selection_rows == 12


def test_gp_update_warm_start_begins_at_the_previous_fitted_settings() -> None:
    """A warm-started update starts the optimizer at the previous fitted settings.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The recording optimizer stores each start vector. The update keeps the squared-exponential
    kernel and the constant basis, so its start is the previous fit: the log length scale, the
    log signal standard deviation, and ``log(noise - lower_bound)``. The length scale is
    converted to the new standardization, ``l * old_std / new_std``, so it keeps its length in
    design units. The lower bound is the data-based ``max(1e-3, 0.01 * std(y))`` of all rows, and
    the noise entry keeps the documented smallest offset ``1e-3`` above it.

    Regression: Prevent a warm start from starting elsewhere than at the previous fitted settings.
    """
    starts: list[np.ndarray] = []

    def recording_minimize(
        objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
    ) -> OptimizeResult:
        """Record the start vector and run SciPy's optimizer.

        Parameters
        ----------
        objective : callable
            Negative log marginal likelihood of one optimizer vector.
        initial : np.ndarray
            Start vector in the documented entry order.
        **options : object
            Remaining keyword arguments of ``scipy.optimize.minimize``.

        Returns
        -------
        OptimizeResult
            The SciPy result.
        """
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
    length = previous_length * np.std(x[:8], ddof=1) / np.std(x, ddof=1)
    lower_bound = max(1e-3, 0.01 * np.std(y, ddof=1))
    noise_offset = max(previous_noise - lower_bound, 1e-3)
    expected = [np.log(length), np.log(previous_signal), np.log(noise_offset)]
    assert len(starts) == 2
    assert_allclose(starts[1], expected, rtol=1e-12)


@pytest.mark.parametrize("rows,budget,accepted", [(6, 13, True), (6, 12, False), (1, 1, True)])
def test_gp_model_selection_budget_counts_the_fits_that_run(
    rows: int, budget: int, accepted: bool
) -> None:
    """The budget counts scoring fits that run plus the final fit.

    Parameters
    ----------
    rows : int
        Case value: ``6``, ``1``.
    budget : int
        Case value: ``13``, ``12``, ``1``.
    accepted : bool
        Case value: ``True``, ``False``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two kernels, two bases, and three folds need 12 scoring fits and the final fit, 13. One training
    row allows no scoring fold, so the search needs only the final fit.

    Regression: Prevent model-selection budgets from counting nonexistent folds or omitting
    actual fit work.
    """
    model = fixed_gp(
        kernel_candidates=("matern32", "matern52"),
        basis_candidates=("zero", "constant"),
        model_selection_folds=3,
        maximum_model_selection_fits=budget,
    )
    x = np.arange(float(rows))[:, None]
    if accepted:
        model.fit(x, x)
        assert model.model_selection_fit_count == ((12,) if rows > 1 else (0,))
    else:
        with pytest.raises(ValueError, match="maximum_model_selection_fits"):
            model.fit(x, x)


def test_gp_search_scores_a_failing_candidate_as_infinite() -> None:
    """A kernel whose scoring fits fail cannot win under another kernel's score.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The kernel 2 - [i == j] is indefinite, so its covariance factorization fails on every fold. A
    fallback fit would use the squared-exponential kernel, which is the second candidate, and a tie
    could select the failing kernel. Each scoring fit must raise instead, so the failing kernel
    scores infinity and the squared-exponential kernel is selected. The fit count includes the
    failed first fold and the three folds of the second kernel.

    Regression: Prevent a numerically failing search candidate from winning with its recovery
    model's score.
    """

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return an indefinite covariance that the real factorizer rejects.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        length : np.ndarray
            Positive per-coordinate covariance length scales; the indefinite fixture ignores them.

        Returns
        -------
        np.ndarray
            ``2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0],
            right.shape[0])``.
        """
        del length
        return 2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0], right.shape[0])

    x = np.linspace(-1.0, 1.0, 6)[:, None]
    model = fixed_gp(
        kernel_candidates=(indefinite_covariance, "squared_exponential"),
        length_scale=1.0,
        model_selection_folds=3,
    ).fit(x, np.sin(x))
    scores = {kernel: score for kernel, _, score in model.model_selection_scores[0]}
    assert scores[indefinite_covariance] == np.inf
    assert np.isfinite(scores["squared_exponential"])
    assert model.selected_kernel == ("squared_exponential",)
    assert model.used_fallback == (False,)
    assert model.model_selection_fit_count == (4,)


def test_gp_selection_keeps_the_first_pair_when_every_candidate_fails() -> None:
    """When no candidate pair can be fitted, the first pair goes to the final fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The indefinite kernel fails the first scoring fold of both pairs, so both pairs score infinity
    after one fit each. The selection keeps the first pair, and the final fit with that pair
    fails too. The default ``fit_failure_action="fallback"`` then uses the recovery fit.
    Its squared-exponential kernel keeps the fixed settings of ``fixed_gp``, so no optimizer
    runs. The record shows the infinite scores, the kept pair, and the recovery.

    Regression: Prevent all-failed family searches from changing deterministic first-pair
    selection and recovery evidence.
    """

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return an indefinite covariance that the real factorizer rejects.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        length : np.ndarray
            Positive per-coordinate covariance length scales; the indefinite fixture ignores them.

        Returns
        -------
        np.ndarray
            ``2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0],
            right.shape[0])``.
        """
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
    assert model.model_selection_fit_count == (2,)
    assert model.selected_kernel == (indefinite_covariance,)
    assert model.selected_basis == ("zero",)
    assert model.used_fallback == (True,)
    assert model.fit_failure_kinds == ("numerical",)
    assert np.all(np.isfinite(model.predict(x).mean))


@pytest.mark.parametrize("writeable", [True, False])
def test_gp_fit_leaves_a_cached_kernel_matrix_unchanged(writeable: bool) -> None:
    """A kernel callback can return one cached matrix for every call.

    Parameters
    ----------
    writeable : bool
        Case value: ``True``, ``False``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fit adds the noise variance 0.2 to the training covariance. It must add it to a copy, so the
    cached matrix keeps its diagonal 1, and a second fit gives the same predictions.

    Regression: Prevent covariance noise addition from modifying a caller-owned cached kernel
    matrix.
    """
    cached = np.array([[1.0, 0.5], [0.5, 1.0]])
    original = cached.copy()
    cached.flags.writeable = writeable

    def cached_kernel(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Return the same cached matrix for the two training designs.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        length : np.ndarray
            Positive per-coordinate covariance length scales; the indefinite fixture ignores them.

        Returns
        -------
        np.ndarray
            ``cached``.
        """
        return cached

    x = np.array([[0.0], [1.0]])
    y = np.array([[0.0], [1.0]])

    def fitted_mean() -> np.ndarray:
        """Fit a new model and predict at the training designs.

        No inputs.

        Returns
        -------
        np.ndarray
            ``model.fit(x, y).predict(x).mean``.
        """
        model = fixed_gp(
            kernel=cached_kernel,
            basis="zero",
            standardize=False,
            noise_standard_deviation=np.sqrt(0.2),
        )
        return model.fit(x, y).predict(x).mean

    first = fitted_mean()
    second = fitted_mean()
    assert_allclose(cached, original, atol=0.0)
    assert_allclose(second, first, atol=0.0)


def test_gp_selection_preserves_output_order_and_uncertainty() -> None:
    """Analytic affine responses retain requested means and output deviation scales.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each output takes its data-based signal and noise standard deviations from its own response
    spread. The first output has twice the spread of the second, so its whole covariance is four
    times larger and its deviations are twice as large.

    Regression: Prevent repeated output selection from changing response order or per-output
    uncertainty scales.
    """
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
    """The mean-only prediction returns the exact means of predict and no uncertainty.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``predict_mean`` evaluates the same mean expression on the same query blocks as ``predict``,
    so the means agree bit for bit, also for a selected output. It skips the variance step, so
    the uncertainty is unavailable (None), not zero.

    Regression: Prevent the mean-only route from changing the means or from reporting a
    deviation that it did not compute.
    """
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
    """A GP subclass that shifts its predicted means keeps the shift in mean-only routes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The inherited ``predict_mean`` evaluated the posterior formula of the base
    class, so the pool sampler ranked candidates by means that the subclass had replaced.

    The fit interpolates ``y = x``, and the subclass adds 10 to every mean. With both limits
    at 10.2, the candidate 0.2 lies on the limit by the overridden means and the candidate
    0.8 lies on it by the posterior means of the base class.
    """

    class ShiftedSurrogate(GaussianProcessSurrogate):
        """Add 10 to every predicted mean of the base Gaussian process."""

        def predict(
            self,
            design_samples: np.ndarray,
            *,
            uncertainty_kind: Literal["response", "latent"] | None = None,
            measure_index: MeasureSelection = None,
        ) -> Prediction:
            """Return the base prediction with every mean shifted by 10.

            Parameters
            ----------
            design_samples : np.ndarray
                Finite query designs matching the fitted input width.
            uncertainty_kind : {"response", "latent"} or None, optional
                Uncertainty kind, forwarded to the base method.
            measure_index : MeasureSelection, optional
                Zero-based output selection, forwarded to the base method.

            Returns
            -------
            Prediction
                The base prediction with means increased by 10.
            """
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
    """Zero-row and zero-column predictions do not invoke the retained covariance kernel.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent empty queries or output selections from invoking unnecessary covariance
    work.

    An empty Cartesian query-output grid has no posterior values to calculate. Its row and column
    dimensions still follow the validated query and selection.
    """
    control = {"reject_queries": False}

    def covariance(left: np.ndarray, right: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Provide a valid covariance until prediction becomes forbidden.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        length : np.ndarray
            Positive per-coordinate covariance length scales; the indefinite fixture ignores them.

        Returns
        -------
        np.ndarray
            ``np.exp(-0.5 * np.sum(distance ** 2, axis=2))``.
        """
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
    """Each failed output is refitted with ``fallback_options`` on the same finite rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The overrides fix the recovery settings, so the result has a closed form. The model is a
    squared-exponential kernel with a zero basis, unit signal variance, and noise variance 0.25.
    Two repeated observations have covariance 1. Their posterior mean multiplier is
    2 / 2.25 = 8 / 9, and the response variance is 1 - 2 / 2.25 + 0.25 = 13 / 36.

    Regression: Prevent numerical recovery from changing retained finite rows or configured noise
    and posterior formulas.
    """

    def indefinite_covariance(
        left: np.ndarray, right: np.ndarray, length: np.ndarray
    ) -> np.ndarray:
        """Return an indefinite training covariance that the real factorizer rejects.

        Parameters
        ----------
        left : np.ndarray
            Finite real left sample matrix with the same coordinate width as right.
        right : np.ndarray
            Finite real right sample matrix with the same coordinate width as left.
        length : np.ndarray
            Positive per-coordinate covariance length scales; the indefinite fixture ignores them.

        Returns
        -------
        np.ndarray
            ``2 * np.ones((left.shape[0], right.shape[0])) - np.eye(left.shape[0],
            right.shape[0])``.
        """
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
    response = model.predict(np.array([[0.0]]))
    assert_allclose(response.mean, [[1.77777777778, 3.55555555556]], atol=1e-10)
    assert_allclose(response.standard_deviation, [[0.60092521258, 0.60092521258]], atol=1e-10)
    latent = model.predict(np.array([[0.0]]), uncertainty_kind="latent")
    assert_allclose(latent.standard_deviation, [[0.33333333333, 0.33333333333]], atol=1e-10)


@pytest.mark.parametrize("failure", [RuntimeError, ZeroDivisionError])
@pytest.mark.parametrize("search", [False, True])
def test_gp_unrelated_callback_errors_propagate(failure: type[Exception], search: bool) -> None:
    """Programming failures cannot become a reduced fit or a discarded search candidate.

    Parameters
    ----------
    failure : type[Exception]
        Case value: ``RuntimeError``, ``ZeroDivisionError``.
    search : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent arbitrary covariance callback errors from being mislabeled as numerical
    recovery.
    """

    def invalid_covariance(*_: object) -> Never:
        """Report a callback defect that is unrelated to numerical covariance failure.

        Parameters
        ----------
        *_ : object
            Unused protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        Never
            Does not return. Raises failure when invoked.

        Raises
        ------
        failure
            The deliberate failure occurs whenever this callback is invoked.
        """
        raise failure("controlled callback defect")

    model = fixed_gp(
        kernel=invalid_covariance,
        basis_candidates=("constant", "linear") if search else None,
        model_selection_folds=2,
    )
    with pytest.raises(failure, match="controlled callback defect"):
        model.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0.0, 1.0, 2.0, 3.0]))


def test_malformed_gp_callback_does_not_become_a_different_model() -> None:
    """Fallback handles numerical failure without concealing callback defects.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed covariance callback output from being hidden by another model
    family.
    """
    model = fixed_gp(kernel=lambda left, right, length: np.ones((1, 1)))
    with pytest.raises(ValueError, match="kernel"):
        model.fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))


def test_gp_strict_numerical_failure_keeps_primary_cause_and_prior_fit() -> None:
    """A rejected numerical refit retains the original cause and earlier predictions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a strict numerical refit failure from losing its cause or replacing the
    prior fit.
    """
    model = fixed_gp(basis="linear", fit_failure_action="error").fit(
        np.array([[0.0], [1.0]]), np.array([1.0, 3.0])
    )

    def rejected_covariance(*_: object) -> Never:
        """Inject a recognized numerical failure into the replacement fit.

        Parameters
        ----------
        *_ : object
            Unused protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        Never
            Does not return. Raises np.linalg.LinAlgError when invoked.

        Raises
        ------
        np.linalg.LinAlgError
            The deliberate failure occurs whenever this callback is invoked.
        """
        raise np.linalg.LinAlgError("controlled covariance failure")

    model.kernel = rejected_covariance
    with pytest.raises(RuntimeError, match="Gaussian-process fitting") as caught:
        model.fit(np.array([[0.0], [1.0]]), np.array([10.0, 20.0]))
    assert isinstance(caught.value.__cause__, np.linalg.LinAlgError)
    assert_allclose(model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-10)
    assert_allclose(model.measures, [[1.0], [3.0]], atol=1e-12)


def test_gp_failed_recovery_keeps_both_failures_and_prior_fit() -> None:
    """A numerical recovery-fit failure raises with both causes and keeps the previous fit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Raising underflow errors makes the fixed recovery kernel, with length scale 1, reject designs
    100 apart. The NumPy error-state context restores the earlier numeric policy on exit.

    Regression: Prevent a failed recovery refit from losing either cause or replacing the prior
    fit.
    """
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
        """Reject the primary fit before its recovery attempt.

        Parameters
        ----------
        *_ : object
            Unused protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        Never
            Does not return. Raises np.linalg.LinAlgError when invoked.

        Raises
        ------
        np.linalg.LinAlgError
            The deliberate failure occurs whenever this callback is invoked.
        """
        raise np.linalg.LinAlgError("controlled primary covariance failure")

    model.kernel = rejected_covariance
    with (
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
    """Rejected configuration is a diagnostic, not a fallback, and keeps earlier predictions.

    Parameters
    ----------
    name : str
        Case value: ``'kernel'``, ``'basis'``, ``'noise_standard_deviation'``.
    value : str | float | int
        Case value: ``'missing'``, ``-1.0``, ``17``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid pending Gaussian-process settings from replacing a usable earlier
    fit.
    """
    model = fixed_gp().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    before = model.predict(np.array([[0.25], [0.75]]))
    setattr(model, name, value)
    with pytest.raises(ValueError, match=name):
        model.fit(np.array([[0.0], [1.0]]), np.array([[8.0], [9.0]]))
    assert_allclose(model.predict(np.array([[0.25], [0.75]])).mean, before.mean, atol=1e-12)


def test_gp_pending_basis_and_kernel_changes_survive_a_failed_refit() -> None:
    """A valid pending basis and kernel shape cannot corrupt predictions when refit has no data.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent valid pending basis or shape changes from corrupting predictions after a
    failed refit.
    """
    x = np.array([[0.0], [0.5], [1.0]])
    gp = fixed_gp(kernel="rational_quadratic").fit(x, x * x)
    baseline = gp.predict(x).mean.copy()
    gp.basis = "linear"
    gp.rational_quadratic_alpha = 15
    with pytest.raises(ValueError):
        gp.fit(np.empty((0, 1)), np.empty((0, 1)))
    assert_allclose(gp.predict(x).mean, baseline, atol=1e-12)


def test_adding_an_output_leaves_the_first_output_unchanged() -> None:
    """Outputs are independent GPs, so a rough second output cannot change the first.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The smooth first output is fitted alone and again next to a rapidly oscillating second output.
    Its family selection, its fitted settings, and its predictions are identical in both fits.

    Regression: Prevent one output's family search or roughness from changing another output's
    fitted posterior.
    """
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
    """The optimizer vector holds the shape of a rational-quadratic kernel.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The documented entry order is the log length scales, the log shape, the log signal standard
    deviation, and ``log(sigma - lower_bound)`` of the noise. The injected optimizer returns a
    chosen converged vector, so the fitted settings follow from it. Excluding ``"shape"`` from the
    optimized settings removes that entry and keeps the configured shape.

    Regression: Prevent rational-quadratic shape controls from being omitted or misordered in the
    optimizer vector.
    """
    x = np.linspace(-1.0, 1.0, 6)[:, None]
    y = np.sin(2.0 * x[:, 0])
    sizes: list[int] = []

    def returning(values: list[float]) -> Callable[..., OptimizeResult]:
        """Build an optimizer that returns the logarithms of ``values`` as converged.

        Parameters
        ----------
        values : list[float]
            Positive physical covariance settings whose logarithms form the chosen optimizer
            solution.

        Returns
        -------
        Callable[..., OptimizeResult]
            An optimizer that returns the logarithms of ``values`` as converged.
        """

        def optimizer(
            objective: Callable[[np.ndarray], float], initial: np.ndarray, **options: object
        ) -> OptimizeResult:
            """Record the start size and return the chosen vector.

            Parameters
            ----------
            objective : Callable[[np.ndarray], float]
                Optimizer objective with the input and output types shown in its callable
                annotation.
            initial : np.ndarray
                Real optimizer start vector, unless this parameter selects the initialization
                branch.
            **options : object
                Keyword settings forwarded to the controlled model or optimizer; defaults are
                described above.

            Returns
            -------
            OptimizeResult
                ``OptimizeResult(success=True, x=solution, fun=objective(solution),
                message='converged')``.
            """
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
    """Only the names ``length_scale``, ``signal``, ``noise``, and ``shape`` are accepted; no alias.

    Parameters
    ----------
    value : str
        Former alias or spelling variant.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The names follow the choice-name rule, so ``Length-Scale`` names ``length_scale``, and the
    record stores the canonical name; ``lengthscale`` and ``length scale`` keep their difference.

    Regression: The aliases ``kernelscale`` and ``sigma`` kept a second spelling.
    """
    with pytest.raises(ValueError, match="optimize_hyperparameters"):
        GaussianProcessSurrogate(optimize_hyperparameters=value)
    folded = GaussianProcessSurrogate(optimize_hyperparameters="Length-Scale")
    assert folded.optimize_hyperparameters == "length_scale"
