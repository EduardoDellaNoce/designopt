"""Check finite-difference derivatives and quasi-Newton secant updates.

Analytic polynomials give known gradients, Jacobians, and Hessians.
Inside the supported domain, three-point formulas keep analytic accuracy at engineering magnitudes.
Bounded stencils never evaluate a callback outside its box or along a fixed coordinate.
Outside the domain, a stencil or a derivative raises ValueError that names the design variable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import (
    NonlinearConstraints,
    OptimizationProblem,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from designopt.point.differentiation import (
    DerivativePolicy,
    bfgs_hessian_update,
    bfgs_inverse_update,
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
)
from designopt.point.methods.sequential_quadratic_programming import SqpOptions
from designopt.point.problem import Bounds
from designopt.point.results import OptimizationResult

ENGINEERING_MAGNITUDES = [-1e6, -2e2, -1.0, 1e-6, 3e-3, 1.0, 2e2, 1e6]


def _forbidden(point: FloatArray) -> NoReturn:
    """Fail if an input outside the supported domain reaches model evaluation."""
    raise RuntimeError("callback reached")


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_finite_differences_recover_quadratic_derivatives() -> None:
    """Central differences recover analytic gradient, Jacobian, and Hessian."""

    point = np.array([0.7, -1.2])

    def scalar(x: np.ndarray) -> float:
        return float(x[0] ** 2 + 3.0 * x[1] ** 2 + x[0] * x[1])

    def vector(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] * x[1], x[0] + 2.0 * x[1]])

    assert_allclose(
        finite_difference_gradient(scalar, point),
        np.array([2.0 * point[0] + point[1], 6.0 * point[1] + point[0]]),
        rtol=2e-5,
        atol=2e-5,
    )
    assert_allclose(
        finite_difference_jacobian(vector, point),
        np.array([[point[1], point[0]], [1.0, 2.0]]),
        rtol=2e-5,
        atol=2e-5,
    )
    assert_allclose(
        finite_difference_hessian(scalar, point),
        np.array([[2.0, 1.0], [1.0, 6.0]]),
        rtol=3e-3,
        atol=3e-3,
    )


@pytest.mark.parametrize("bounds", [None, Bounds([-2.0, -2.0], [2.0, 2.0])])
def test_hessian_recovers_cross_derivative_with_or_without_bounds(bounds: Bounds | None) -> None:
    """Both domain routes recover a formula-based quadratic Hessian."""

    def objective(point: np.ndarray) -> float:
        """Return a quadratic whose mixed derivative is three."""
        return float(2.0 * point[0] ** 2 + 3.0 * point[0] * point[1] + 4.0 * point[1] ** 2)

    actual = finite_difference_hessian(objective, [0.25, -0.5], relative_step=1e-3, bounds=bounds)
    np.testing.assert_allclose(actual, [[4.0, 3.0], [3.0, 8.0]], atol=1e-8)


@pytest.mark.parametrize("point", [[0.0, 0.0], [1.0, 1.0]])
def test_hessian_one_sided_stencils_respect_domain(point: list[float]) -> None:
    """Lower and upper endpoints never evaluate outside the callback domain."""

    def objective(value: np.ndarray) -> float:
        """Reject out-of-domain probes and return a formula-based quadratic."""
        assert np.all(value >= 0.0) and np.all(value <= 1.0)
        return float(value[0] ** 2 + 2.0 * value[0] * value[1] + 3.0 * value[1] ** 2)

    actual = finite_difference_hessian(
        objective, point, relative_step=1e-3, bounds=Bounds([0.0, 0.0], [1.0, 1.0])
    )
    np.testing.assert_allclose(actual, [[2.0, 2.0], [2.0, 6.0]], atol=1e-8)


def test_bounded_hessian_skips_fixed_coordinates() -> None:
    """A fixed dimension is never perturbed by derivative evaluation."""

    def objective(point: FloatArray) -> float:
        """Return a quadratic only on its declared domain."""
        assert point[0] == pytest.approx(0.0, abs=1e-12)
        assert 0.0 <= point[1] <= 1.0
        return float(point[1] ** 2)

    hessian = finite_difference_hessian(
        objective, [0.0, 0.0], bounds=Bounds([0.0, 0.0], [0.0, 1.0])
    )
    np.testing.assert_allclose(hessian, [[0.0, 0.0], [0.0, 2.0]], atol=1e-5)


def test_bounded_gradient_at_an_upper_bound_uses_the_available_domain() -> None:
    """The derivative of x**2 at the upper bound x = 2 is 4, and no probe leaves [0, 2]."""

    def bounded_bowl(point: FloatArray) -> float:
        """Evaluate x**2 only on the controlled interval [0, 2]."""
        assert 0.0 <= point[0] <= 2.0
        return float(point[0] ** 2)

    gradient = finite_difference_gradient(
        bounded_bowl, [2.0], relative_step=1e-6, bounds=Bounds([0.0], [2.0])
    )
    assert_allclose(gradient, [4.0], atol=5e-6)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_gradient_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central difference of x**3 has truncation error h**2 and rounding error 2 * s * x**2.

    The step is h = s * max(1, |x|) with s = sqrt(eps), about 1.5e-8.
    For |x| >= 1, the rounding error dominates: (2 / 3) * s, about 1e-8, relative to 3 * x**2.
    For |x| < 1, h = s and the truncation error is s**2 = eps, about 2.2e-16, below 1e-15.
    """
    gradient = finite_difference_gradient(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(gradient, [3.0 * x**2], rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_hessian_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central second difference of x**3 has no truncation error.

    The step is h = c * max(1, |x|) with c = cbrt(eps), about 6.1e-6.
    Each cubed probe value has a relative rounding error of at most 2 * eps.
    The weights (1, -2, 1) / h**2 then bound the error by 8 * eps * |x|**3 / h**2.
    The bound is largest for |x| >= 1: 8 * c * |x|, about 8e-6 relative to 6 * |x|.
    """
    hessian = finite_difference_hessian(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(hessian, [[6.0 * x]], rtol=2e-5, atol=0.0)


@pytest.mark.parametrize(
    "derivative",
    [finite_difference_gradient, finite_difference_jacobian, finite_difference_hessian],
)
def test_derivative_rejects_invalid_steps(derivative: Callable[..., FloatArray]) -> None:
    """Every derivative boundary enforces the documented positive step."""
    with pytest.raises(ValueError, match="relative_step"):
        derivative(lambda x: np.sum(x * x), [0.0], relative_step=0.0)


@pytest.mark.parametrize(
    "name", ["gradient_relative_step", "jacobian_relative_step", "hessian_relative_step"]
)
@pytest.mark.parametrize("value", [True, 0.0, -1.0, np.inf, np.nan, 1 + 1j, [0.1]])
def test_derivative_policy_rejects_invalid_relative_controls(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        DerivativePolicy(**{name: value})


@pytest.mark.parametrize(
    "solver", [sequential_linear_programming, sequential_quadratic_programming]
)
def test_box_one_float_spacing_wide_raises_value_error_naming_the_variable(
    solver: Callable[[OptimizationProblem], OptimizationResult],
) -> None:
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2 + (points[:, 1] - 1.0) ** 2,
        initial_design=[0.0, 1.0],
        lower=[-1.0, 1.0],
        upper=[1.0, np.nextafter(1.0, 2.0)],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    with pytest.raises(ValueError, match=r"relative_step.*design variable 1"):
        solver(problem)


@pytest.mark.parametrize(("point", "bounds"), [([1e160], None), ([0.0], Bounds([0.0], [1e-160]))])
def test_step_whose_square_is_not_normal_raises_before_callback(
    point: list[float], bounds: Bounds | None
) -> None:
    """Both steps square outside the normal float64 range [2.2e-308, 1.8e308].

    The Hessian step is cbrt(eps) * 1e160, about 6.1e154, with a square of about 3.7e309.
    The bounded one-sided step is half the box width, 5e-161, with a square of 2.5e-321.
    """
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_hessian(_forbidden, point, bounds=bounds)


def test_derivative_beyond_float64_range_raises_value_error_naming_its_entry() -> None:
    """The exact derivative 2e308 exceeds the float64 maximum, about 1.8e308.

    The probe values stay finite: 2e308 * h is about 3e300 for the default step h of 1.5e-8.
    """
    with pytest.raises(ValueError, match="design variable 0 is not finite"):
        finite_difference_gradient(lambda point: 1e308 * (2.0 * point[0]), [0.0])


@pytest.mark.parametrize("method", [finite_difference_gradient, finite_difference_hessian])
def test_scalar_derivatives_reject_vector_callback_outputs(
    method: Callable[..., FloatArray],
) -> None:
    """Scalar derivative functions require a scalar response from every callback evaluation."""
    with pytest.raises(ValueError, match="stable width"):
        method(lambda point: np.array([point[0], point[0] ** 2]), [1.0])


def test_jacobian_with_supplied_value_never_calls_the_callback_at_the_point() -> None:
    """The Jacobian of (x0**2, x0 + 3 x1) at (0, 0.5) is [[0, 0], [1, 3]].

    At the lower bound x0 = 0 the one-sided stencil has a probe at the point itself.
    The three-point formulas are exact for these polynomials, up to rounding near 1e-8.
    """
    point = np.array([0.0, 0.5])

    def residuals(x: FloatArray) -> FloatArray:
        """Return the polynomials away from the point and fail at the point."""
        if np.array_equal(x, point):
            raise RuntimeError("callback reached the point")
        return np.array([x[0] ** 2, x[0] + 3.0 * x[1]])

    jacobian = finite_difference_jacobian(
        residuals, point, bounds=Bounds([0.0, 0.0], [1.0, 1.0]), value_at_point=[0.0, 1.5]
    )
    assert_allclose(jacobian, [[0.0, 0.0], [1.0, 3.0]], atol=1e-6)


def test_jacobian_rejects_changed_width_and_nonfinite_outputs() -> None:
    """Numerical probes require the same output width and finite values."""
    with pytest.raises(ValueError, match="stable width"):
        finite_difference_jacobian(
            lambda point: np.array([0.0, 1.0]) if point[0] == 0 else np.array([1.0]), [0.0]
        )
    with pytest.raises(ValueError, match="finite outputs"):
        finite_difference_jacobian(lambda point: np.array([np.nan]), [0.0])


def test_derivative_domain_and_representability_precede_callbacks() -> None:
    """Dimension mismatch and collapsed stencils fail at the derivative boundary."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid derivative inputs reach model evaluation."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="bounds"):
        finite_difference_jacobian(forbidden, [0, 0], bounds=Bounds([-1], [1]))
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_gradient(forbidden, [1.0], relative_step=1e-30)


def test_larger_derivative_step_resolves_quantized_objective_descent() -> None:
    """Scoped steps can recover a descent signal in coarsely resolved models."""
    problem = _bounded_problem(
        lambda points: np.round(points[:, 0] * 100) / 100,
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )
    fine = sequential_quadratic_programming(
        problem, options=SqpOptions(max_iterations=1, use_bfgs=True)
    )
    coarse = sequential_quadratic_programming(
        problem,
        options=SqpOptions(
            max_iterations=1,
            use_bfgs=True,
            derivative_policy=DerivativePolicy(gradient_relative_step=0.1),
        ),
    )
    assert coarse.objective_value < fine.objective_value - 0.1
    assert np.all(problem.bounds.contains(coarse.point))


def test_bfgs_updates_satisfy_secant_equations() -> None:
    """Accepted Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates preserve the direct and inverse
    secant equations.

    The direct matrix maps displacement to gradient change. Its inverse maps gradient change
    back to displacement.
    """

    step = np.array([1.0, 0.0])
    gradient_change = np.array([2.0, 1.0])
    hessian, accepted_hessian = bfgs_hessian_update(np.eye(2), step, gradient_change)
    inverse, accepted_inverse = bfgs_inverse_update(np.eye(2), step, gradient_change)
    assert accepted_hessian
    assert accepted_inverse
    assert_allclose(hessian @ step, gradient_change)
    assert_allclose(inverse @ gradient_change, step)


def test_bfgs_rejects_negative_curvature_without_changing_hessian() -> None:
    """A negative secant curvature leaves the supplied Hessian unchanged."""

    original = np.eye(2)
    unchanged, accepted = bfgs_hessian_update(
        original,
        np.array([1.0, 0.0]),
        np.array([-1.0, 0.0]),
    )
    assert not accepted
    assert_allclose(unchanged, original)


@pytest.mark.parametrize("update", [bfgs_hessian_update, bfgs_inverse_update])
def test_bfgs_relative_curvature_accepts_small_positive_changes(
    update: Callable[..., tuple[FloatArray, bool]],
) -> None:
    """Accept positive relative curvature when objective units make its absolute magnitude small."""
    matrix, applied = update(np.eye(1), [1e-4], [2e-12])
    assert applied
    assert np.all(np.isfinite(matrix))
    assert matrix[0, 0] > 0.0
    expected = 2e-8 if update is bfgs_hessian_update else 5e7
    np.testing.assert_allclose(matrix, [[expected]], rtol=1e-8, atol=0.0)
