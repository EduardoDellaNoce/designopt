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
    bfgs_inverse_update,
    damped_bfgs_hessian_update,
    finite_difference_gradient,
    finite_difference_gradient_and_hessian,
    finite_difference_hessian,
    finite_difference_jacobian,
    is_negligible_step,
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
    """The central difference of x**3 equals 3 * x**2 + h**2 plus rounding error.

    The default step is h = s * max(|x|, 1) with s = cbrt(eps), about 6.1e-6. This step
    balances truncation and rounding. For |x| >= 1, the truncation error s**2 / 3 and the
    rounding error eps / (3 * s) are both about 1.2e-11 relative to 3 * x**2. For |x| < 1,
    h = s and the truncation error is s**2, about 3.7e-11, below the absolute 1e-10.
    """
    gradient = finite_difference_gradient(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(gradient, [3.0 * x**2], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_hessian_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central second difference of x**3 has no truncation error.

    The default step is h = c * max(|x|, 1) with c = 1e-4, near eps**(1/4).
    Each cubed probe value has a relative rounding error of at most 2 * eps.
    The weights (1, -2, 1) / h**2 then bound the error by 8 * eps * |x|**3 / h**2.
    The bound is largest for |x| >= 1: 8 * eps / c**2 * |x|, about 1.8e-7 * |x|, or 3e-8
    relative to 6 * |x|.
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


def test_narrow_box_gradient_divides_after_summation() -> None:
    """The derivative of x at 0 in [0, 1e-160] is 1, although the step squares below 1e-308.

    The one-sided step is half the box width, 5e-161. The weighted sum of value differences is
    divided by h after the summation, so no subnormal h**2 is formed.
    """
    gradient = finite_difference_gradient(
        lambda point: float(point[0]), [0.0], bounds=Bounds([0.0], [1e-160])
    )
    assert_allclose(gradient, [1.0], rtol=1e-12, atol=0.0)


def test_rounding_distorted_stencil_raises_before_callback() -> None:
    """The step 2e-16 at x = 1 rounds to probe offsets 1.11 h, an 11 percent distortion.

    The nominal weights then do not describe the evaluated probes, so the stencil raises
    ValueError that names the relative step and the design variable before any evaluation.
    """
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_gradient(_forbidden, [1.0], relative_step=2e-16)


def test_typical_x_and_per_coordinate_steps_set_each_probe_step() -> None:
    """Coordinate i uses the step relative_step[i] * max(|x_i|, typical_x[i]).

    At x = (0, 0) the steps (1e-3, 2e-3) and typical magnitudes (1, 10) give the probe steps
    1e-3 and 2e-2. The central probes of the linear function 3x + 5y recover (3, 5).
    """
    probes: list[FloatArray] = []

    def linear(point: FloatArray) -> float:
        """Record the probe and evaluate 3x + 5y."""
        probes.append(point.copy())
        return float(3.0 * point[0] + 5.0 * point[1])

    gradient = finite_difference_gradient(
        linear, [0.0, 0.0], relative_step=[1e-3, 2e-3], typical_x=[1.0, 10.0]
    )
    assert_allclose(gradient, [3.0, 5.0], rtol=1e-12)
    offsets = np.array(probes[1:])
    assert_allclose(sorted(np.abs(offsets[:, 0][offsets[:, 0] != 0.0])), [1e-3, 1e-3])
    assert_allclose(sorted(np.abs(offsets[:, 1][offsets[:, 1] != 0.0])), [2e-2, 2e-2])


def test_gradient_and_hessian_share_one_hessian_stencil() -> None:
    """One Hessian stencil gives the gradient and the Hessian of a quadratic.

    For f = x**2 + 3xy + 2y**2 at (1, -1), the gradient is (-1, -1) and the Hessian
    [[2, 3], [3, 4]]. The gradient costs no callback beyond the Hessian probes.
    """
    calls = 0

    def quadratic(point: FloatArray) -> float:
        """Count calls and evaluate the quadratic."""
        nonlocal calls
        calls += 1
        return float(point[0] ** 2 + 3.0 * point[0] * point[1] + 2.0 * point[1] ** 2)

    gradient, hessian = finite_difference_gradient_and_hessian(quadratic, [1.0, -1.0])
    hessian_calls = calls
    calls = 0
    finite_difference_hessian(quadratic, [1.0, -1.0])
    assert hessian_calls == calls
    assert_allclose(gradient, [-1.0, -1.0], atol=1e-8)
    assert_allclose(hessian, [[2.0, 3.0], [3.0, 4.0]], atol=1e-6)


def test_derivative_beyond_float64_range_raises_value_error_naming_its_entry() -> None:
    """The exact derivative 2e308 exceeds the float64 maximum, about 1.8e308.

    The probe values stay finite: 2e308 * h is about 1.2e303 for the default step h of 6.1e-6.
    The division by h after the summation leaves the float64 range.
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
    hessian, record = damped_bfgs_hessian_update(np.eye(2), step, gradient_change)
    inverse, accepted_inverse = bfgs_inverse_update(np.eye(2), step, gradient_change)
    assert not record.skipped
    assert record.damping == 1.0
    assert accepted_inverse
    assert_allclose(hessian @ step, gradient_change)
    assert_allclose(inverse @ gradient_change, step)


def test_damped_bfgs_update_keeps_negative_curvature_information() -> None:
    """Powell damping updates a positive definite matrix also after a negative-curvature step.

    For B = I, s = (1, 0), and y = (-1, 0), s.T y = -1 is below 0.2 * s.T B s = 0.2, so the damping
    factor is theta = 0.8 / (1 - (-1)) = 0.4 and r = 0.4 y + 0.6 B s = (0.2, 0). The update gives
    diag(0.2, 1), which maps s to r. A zero step is skipped and leaves the matrix unchanged.
    """
    hessian, record = damped_bfgs_hessian_update(np.eye(2), [1.0, 0.0], [-1.0, 0.0])
    assert not record.skipped
    assert record.damping == pytest.approx(0.4, abs=1e-15)
    assert_allclose(hessian, np.diag([0.2, 1.0]), atol=1e-15)
    assert np.all(np.linalg.eigvalsh(hessian) > 0.0)
    unchanged, skipped = damped_bfgs_hessian_update(np.eye(2), [0.0, 0.0], [1.0, 0.0])
    assert skipped.skipped
    assert_allclose(unchanged, np.eye(2), atol=0.0)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        damped_bfgs_hessian_update(np.eye(2), [1e200, 0.0], [1e200, 0.0])


def test_bfgs_inverse_relative_curvature_accepts_small_positive_changes() -> None:
    """Accept positive relative curvature when objective units make its absolute magnitude small."""
    matrix, applied = bfgs_inverse_update(np.eye(1), [1e-4], [2e-12])
    assert applied
    assert np.all(np.isfinite(matrix))
    assert matrix[0, 0] > 0.0
    np.testing.assert_allclose(matrix, [[5e7]], rtol=1e-8, atol=0.0)


@pytest.mark.parametrize(
    ("displacement", "change", "applied"), [(1e154, 1e-154, True), (1e150, 1e-160, False)]
)
def test_bfgs_inverse_update_never_applies_an_infinite_matrix(
    displacement: float, change: float, applied: bool
) -> None:
    """An inverse update near the float64 maximum is applied finite or skipped.

    With s = (s0, 0) and y = (y0, 0) the update holds the entry s0**2 / (s0 * y0). For
    s0 = 1e154 and y0 = 1e-154 the entry is 1e308, finite; halving before the symmetrizing
    addition keeps it finite. For s0 = 1e150 and y0 = 1e-160 the entry 1e310 leaves the float64
    range, so the update is skipped and the previous matrix returns.
    """
    matrix, was_applied = bfgs_inverse_update(np.eye(2), [displacement, 0.0], [change, 0.0])
    assert was_applied is applied
    assert np.all(np.isfinite(matrix))
    if applied:
        assert matrix[0, 0] == pytest.approx(displacement / change, rel=1e-12)
    else:
        assert_allclose(matrix, np.eye(2), atol=0.0)


def test_negligible_step_uses_the_rounding_scale_of_each_coordinate() -> None:
    """Only a step within ten units in the last place of its coordinate is negligible.

    At x = 1 the step 1e-10 moves the design, so it is real motion; 1e-16 cannot change x.
    A large second coordinate does not hide the motion of the small first coordinate.
    """
    reference = np.vstack(([1.0, 1e6], [1.0, 1e6]))
    assert not is_negligible_step([1e-10, 0.0], reference)[0]
    assert is_negligible_step([1e-16, 0.0], reference)[0]
    negligible, norm, tolerance = is_negligible_step([1e-10, 1e-12], [1.0, 1e6])
    assert not negligible
    assert norm == pytest.approx(np.hypot(1e-10, 1e-12))
    assert_allclose(tolerance, 10.0 * np.spacing([1.0, 1e6]))
