# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the kernel and basis families of the point Gaussian process (GP) surrogate.

The kernel sets the prior correlation of two designs; the basis sets the far trend.
"""

from collections.abc import Callable

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import OptimizationProblem
from designoptpy.point.methods.bayesian_optimization import (
    BayesianOptions,
    GaussianProcess,
    bayesian_optimization,
)

_SQRT3 = float(np.sqrt(3.0))
_SQRT5 = float(np.sqrt(5.0))

# Correlation of each kernel family as a function of the scaled distance r; alpha = 0.7.
_CORRELATIONS: dict[str, Callable[[float], float]] = {
    "squared_exponential": lambda r: float(np.exp(-0.5 * r**2)),
    "exponential": lambda r: float(np.exp(-r)),
    "matern32": lambda r: float((1.0 + _SQRT3 * r) * np.exp(-_SQRT3 * r)),
    "matern52": lambda r: float((1.0 + _SQRT5 * r + 5.0 * r**2 / 3.0) * np.exp(-_SQRT5 * r)),
    "rational_quadratic": lambda r: float((1.0 + r**2 / (2.0 * 0.7)) ** -0.7),
}


@pytest.mark.parametrize("distance", [0.25, 1.0])
@pytest.mark.parametrize("kernel", list(_CORRELATIONS))
def test_kernel_family_sets_the_prior_correlation(kernel: str, distance: float) -> None:
    """The latent deviation next to one training design follows the kernel's correlation."""
    # One training row makes the input and response scales one, so the latent variance
    # at the query is 1 - rho(d / 0.5)**2 / (1 + noise).
    model = GaussianProcess(
        [[0.0]],
        [2.0],
        length_scale=0.5,
        signal_variance=1.0,
        noise=1e-12,
        kernel=kernel,
        rational_quadratic_alpha=0.7 if kernel == "rational_quadratic" else None,
    )
    deviation = model.predict([[distance]], uncertainty_kind="latent").standard_deviation
    correlation = _CORRELATIONS[kernel](distance / 0.5)
    expected = np.sqrt(1.0 - correlation**2 / (1.0 + 1e-12))
    np.testing.assert_allclose(deviation, [expected], rtol=1e-12)


@pytest.mark.parametrize(
    ("alpha", "distance", "correlation"),
    [
        (1e308, 0.25, float(np.exp(-0.125))),
        (1e308, 1e200, 0.0),
        (1e-6, 5e151, float(5e303**-1e-6 * 1e-6**1e-6)),
    ],
    ids=["huge-shape", "infinite-squared-distance", "overflowing-ratio"],
)
def test_rational_quadratic_keeps_its_limits_for_extreme_shapes(
    alpha: float, distance: float, correlation: float
) -> None:
    """The rational quadratic keeps its true correlation for huge and tiny finite shapes."""
    # A huge shape overflows 2 * alpha; the limit is the squared exponential exp(-0.125).
    # Distance 1e200 overflows r**2 to infinity, so the correlation is zero. Shape 1e-6 at
    # r = 1e152 overflows q, but q**(-alpha) = (5e303)**(-alpha) * alpha**alpha is finite.
    model = GaussianProcess(
        [[0.0]],
        [2.0],
        length_scale=0.5,
        signal_variance=1.0,
        noise=1e-12,
        kernel="rational_quadratic",
        rational_quadratic_alpha=alpha,
    )
    prediction = model.predict([[distance]], uncertainty_kind="latent")
    expected = np.sqrt(1.0 - correlation**2 / (1.0 + 1e-12))
    np.testing.assert_allclose(prediction.standard_deviation, [expected], rtol=1e-12)
    np.testing.assert_allclose(prediction.mean, [2.0], rtol=1e-12)


_TREND_DESIGNS = np.array([[0.0], [0.5], [1.0], [1.5], [2.0]])


@pytest.mark.parametrize(
    ("basis", "values", "expected", "coefficient_count"),
    [
        ("linear", 1.0 + 2.0 * _TREND_DESIGNS[:, 0], 13.0, 2),
        ("quadratic", 1.0 + _TREND_DESIGNS[:, 0] ** 2, 37.0, 3),
        ("zero", 1.0 + 2.0 * _TREND_DESIGNS[:, 0], 0.0, 0),
        ("constant", 1.0 + 2.0 * _TREND_DESIGNS[:, 0], None, 1),
    ],
)
def test_basis_family_extrapolates_its_trend(
    basis: str, values: FloatArray, expected: float | None, coefficient_count: int
) -> None:
    """Far from the data, the prediction follows the trend of the mean basis."""
    # The query x = 6 is about 25 length scales from the data, so the kernel term is below
    # 1e-130 and the mean is the basis trend: 1 + 2 * 6 = 13, 1 + 6**2 = 37, or zero for
    # the zero basis, which does not center the responses.
    model = GaussianProcess(
        _TREND_DESIGNS,
        values,
        length_scale=0.2,
        signal_variance=1.0,
        noise=1e-10,
        basis=basis,
    )
    target = model.constant_mean if expected is None else expected
    assert target is not None
    np.testing.assert_allclose(model.predict([[6.0]]).mean, [target], atol=1e-6)
    assert model.basis_coefficients.shape == (coefficient_count,)
    assert (model.constant_mean is None) == (basis != "constant")


@pytest.mark.parametrize(
    ("kernel", "basis"), [("matern52", "linear"), ("rational_quadratic", "zero")]
)
def test_bayesian_options_fit_the_selected_family(kernel: str, basis: str) -> None:
    """The Bayesian options set the kernel and basis families of the fitted surrogate."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=4,
            max_iterations=1,
            trial_batch_size=3,
            rng=5,
            kernel=kernel,
            basis=basis,
        ),
    )
    surrogate = result.surrogate
    assert isinstance(surrogate, GaussianProcess)
    assert surrogate.kernel == kernel
    assert surrogate.basis == basis
    if kernel == "rational_quadratic":
        assert surrogate.rational_quadratic_alpha is not None
        assert surrogate.rational_quadratic_alpha > 0.0


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"kernel": "gaussian"}, "kernel must be one of"),
        ({"basis": "cubic"}, "basis must be one of"),
        ({"rational_quadratic_alpha": 2.0}, "applies only to kernel='rational_quadratic'"),
        (
            {"kernel": "rational_quadratic", "rational_quadratic_alpha": 0.0},
            "rational_quadratic_alpha must be finite and positive",
        ),
        (
            {"kernel": "matern32", "likelihood_gradient": "analytic"},
            "likelihood_gradient='analytic' requires kernel='squared_exponential'",
        ),
        (
            {"basis": "linear", "acquisition_gradient": "analytic"},
            "acquisition_gradient='analytic' requires kernel='squared_exponential'",
        ),
    ],
    ids=[
        "unknown-kernel",
        "unknown-basis",
        "shape-with-default-kernel",
        "zero-shape",
        "analytic-likelihood-matern",
        "analytic-acquisition-linear",
    ],
)
def test_family_options_reject_inconsistent_choices(
    fields: dict[str, object], message: str
) -> None:
    """An unknown or inconsistent family choice raises before any model work."""
    with pytest.raises(ValueError, match=message):
        BayesianOptions(**fields)
    # GaussianProcess.fit has every field except acquisition_gradient.
    if "acquisition_gradient" not in fields:
        for optimize_hyperparameters in (True, False):
            with pytest.raises(ValueError, match=message):
                GaussianProcess.fit(
                    [[0.0], [0.5], [1.0]],
                    [0.0, 0.3, 1.0],
                    optimize_hyperparameters=optimize_hyperparameters,
                    **fields,
                )
