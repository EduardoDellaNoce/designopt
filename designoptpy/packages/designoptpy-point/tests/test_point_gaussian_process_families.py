# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the kernel and basis families of the point Gaussian process.

A Gaussian process (GP) has a kernel family, which sets the prior correlation of two designs,
and a mean basis family, which sets the trend that predictions follow far from the data.
The point GP offers five kernels and four bases with one shared length scale. The defaults
(squared exponential, constant basis) keep the earlier results.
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
    """The latent deviation next to one training design follows the kernel's correlation.

    Parameters
    ----------
    kernel : str
        Kernel family. Cases: the five kernel names.
    distance : float
        Query distance from the training design. Cases: ``0.25``, ``1.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With one training row the input and response scales are one, so the standardized and the
    design units agree. The latent variance at the query is ``s2 - k**2 / (s2 + noise)`` with
    ``k = rho(d / l)``, ``s2 = 1``, and ``l = 0.5``, so the deviation is
    ``sqrt(1 - rho(d / 0.5)**2 / (1 + 1e-12))``.

    Regression: a family name selects another correlation, or a Matern or rational-quadratic
    formula is wrong.
    """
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
    """The rational quadratic gives its true correlation for every finite positive shape.

    Parameters
    ----------
    alpha : float
        Fixed rational-quadratic shape. Cases: ``1e308``, ``1e308``, ``1e-6``.
    distance : float
        Query distance from the training design 0. Cases: ``0.25``, ``1e200``, ``5e151``.
    correlation : float
        Expected correlation ``(1 + q)**(-alpha)`` with ``q = (distance / 0.5)**2 / (2 alpha)``,
        to float64 precision.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The setup is that of :func:`test_kernel_family_sets_the_prior_correlation`. For the huge
    shape, ``2 alpha`` is above the float64 range, and the correlation is the squared
    exponential limit ``exp(-r**2 / 2) = exp(-0.125)``. The distance ``1e200`` overflows the
    squared distance to infinity, whose correlation is zero, so the deviation is one. For the
    shape ``1e-6`` at ``r = 1e152``, ``q = 5e309`` is above the float64 range but the
    correlation ``q**(-alpha) = (5e303)**(-alpha) * alpha**alpha`` is about 0.9993. The mean
    stays the training response 2 in each case.

    Regression: an overflow of ``2 alpha`` or of ``q`` gives a wrong deviation, or an infinite
    squared distance gives NaN instead of zero correlation.
    """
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
    """Far from the data, the prediction follows the trend of the mean basis.

    Parameters
    ----------
    basis : str
        Basis family. Cases: ``"linear"``, ``"quadratic"``, ``"zero"``, ``"constant"``.
    values : FloatArray
        Responses at the designs 0, 0.5, 1, 1.5, 2: ``1 + 2x``, or ``1 + x**2`` for the
        quadratic basis.
    expected : float | None
        Expected mean at ``x = 6``; None means the model's own ``constant_mean``.
    coefficient_count : int
        Expected number of basis coefficients.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The query lies about 25 length scales (standardized units) from the nearest training
    design, so the kernel term is below ``1e-130`` and the prediction is the basis trend. A
    linear basis reproduces the line ``1 + 2 * 6 = 13`` exactly, and a quadratic basis the
    parabola ``1 + 36 = 37``. The zero basis has no trend and does not center the responses,
    so its prior mean is 0 in response units. The constant basis tends to its GLS constant.

    Regression: the basis is ignored, or the zero basis centers the responses.
    """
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
    """The Bayesian options select the family of the fitted surrogate.

    Parameters
    ----------
    kernel : str
        Kernel family of the options. Cases: ``"matern52"``, ``"rational_quadratic"``.
    basis : str
        Basis family of the options. Cases: ``"linear"``, ``"zero"``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The built-in fit receives the family of the options, so the retained surrogate reports it.
    The rational-quadratic fit also chooses a positive shape.

    Regression: the options do not reach the fitted models.
    """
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
    """An unknown or inconsistent family choice raises before any model work.

    Parameters
    ----------
    fields : dict[str, object]
        Family settings. Cases: an unknown kernel, an unknown basis, a shape with the default
        kernel, a zero shape, the analytic likelihood gradient with a Matern kernel, and the
        analytic acquisition gradient with a linear basis.
    message : str
        Expected part of the error message.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``BayesianOptions`` checks every setting. ``GaussianProcess.fit`` has every field except
    ``acquisition_gradient``, so it checks the other cases, with and without the likelihood
    search. The analytic gradients use the formulas of the default family, so another family
    would use a wrong gradient.

    Regression: an inconsistent family choice is silently ignored or uses a wrong gradient, or
    ``optimize_hyperparameters=False`` skips the check.
    """
    with pytest.raises(ValueError, match=message):
        BayesianOptions(**fields)
    if "acquisition_gradient" not in fields:
        for optimize_hyperparameters in (True, False):
            with pytest.raises(ValueError, match=message):
                GaussianProcess.fit(
                    [[0.0], [0.5], [1.0]],
                    [0.0, 0.3, 1.0],
                    optimize_hyperparameters=optimize_hyperparameters,
                    **fields,
                )
