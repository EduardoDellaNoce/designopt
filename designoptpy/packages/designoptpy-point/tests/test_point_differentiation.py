# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check finite-difference derivatives and Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    QuasiNewtonOptions,
    quasi_newton,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from designoptpy.point.differentiation import (
    TWO_POINT_GRADIENT_STEP,
    DerivativePolicy,
    bfgs_inverse_update,
    bfgs_inverse_update_with_record,
    damped_bfgs_hessian_update,
    finite_difference_gradient,
    finite_difference_gradient_and_hessian,
    finite_difference_hessian,
    finite_difference_jacobian,
    is_negligible_step,
)
from designoptpy.point.methods.sequential_quadratic_programming import SqpOptions
from designoptpy.point.problem import Bounds
from designoptpy.point.results import OptimizationResult

ENGINEERING_MAGNITUDES = [-1e6, -2e2, -1.0, 1e-6, 3e-3, 1.0, 2e2, 1e6]


def _forbidden(point: FloatArray) -> NoReturn:
    """Fail if an input outside the supported domain reaches model evaluation."""
    raise RuntimeError("callback reached")


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Return a problem on [-2, 2] started at 0, with x**2 as the default objective."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_finite_differences_recover_quadratic_derivatives() -> None:
    """Central differences recover the analytic gradient, Jacobian, and Hessian of polynomials."""

    point = np.array([0.7, -1.2])

    def scalar(x: FloatArray) -> float:
        """Evaluate x0**2 + 3*x1**2 + x0*x1, whose Hessian is [[2, 1], [1, 6]]."""
        return float(x[0] ** 2 + 3.0 * x[1] ** 2 + x[0] * x[1])

    def vector(x: FloatArray) -> FloatArray:
        """Evaluate the residuals (x0*x1, x0 + 2*x1)."""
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
    """The Hessian keeps the quadratic mixed derivative with and without bounds."""

    def objective(point: FloatArray) -> float:
        """Return a quadratic with the constant Hessian [[4, 3], [3, 8]]."""
        return float(2.0 * point[0] ** 2 + 3.0 * point[0] * point[1] + 4.0 * point[1] ** 2)

    actual = finite_difference_hessian(objective, [0.25, -0.5], relative_step=1e-3, bounds=bounds)
    np.testing.assert_allclose(actual, [[4.0, 3.0], [3.0, 8.0]], atol=1e-8)


@pytest.mark.parametrize("point", [[0.0, 0.0], [1.0, 1.0]])
def test_hessian_one_sided_stencils_respect_domain(point: list[float]) -> None:
    """Hessian stencils at the corners of the unit box never probe outside it."""

    def objective(value: FloatArray) -> float:
        """Check that the probe lies in the unit box and return x0**2 + 2 x0 x1 + 3 x1**2."""
        assert np.all(value >= 0.0) and np.all(value <= 1.0)
        return float(value[0] ** 2 + 2.0 * value[0] * value[1] + 3.0 * value[1] ** 2)

    actual = finite_difference_hessian(
        objective, point, relative_step=1e-3, bounds=Bounds([0.0, 0.0], [1.0, 1.0])
    )
    # One-sided three-point formulas are exact for a quadratic up to rounding.
    np.testing.assert_allclose(actual, [[2.0, 2.0], [2.0, 6.0]], atol=1e-8)


def test_bounded_hessian_skips_fixed_coordinates() -> None:
    """The Hessian never perturbs a fixed coordinate and gives it zero curvature."""

    def objective(point: FloatArray) -> float:
        """Check that the probe lies in {0} x [0, 1] and return x1**2."""
        assert point[0] == pytest.approx(0.0, abs=1e-12)
        assert 0.0 <= point[1] <= 1.0
        return float(point[1] ** 2)

    hessian = finite_difference_hessian(
        objective, [0.0, 0.0], bounds=Bounds([0.0, 0.0], [0.0, 1.0])
    )
    np.testing.assert_allclose(hessian, [[0.0, 0.0], [0.0, 2.0]], atol=1e-5)


def test_bounded_gradient_at_an_upper_bound_uses_the_available_domain() -> None:
    """The gradient of x**2 at the upper bound 2 is 4, and no probe leaves [0, 2]."""

    def bounded_bowl(point: FloatArray) -> float:
        """Check that the probe lies in [0, 2] and return x**2."""
        assert 0.0 <= point[0] <= 2.0
        return float(point[0] ** 2)

    gradient = finite_difference_gradient(
        bounded_bowl, [2.0], relative_step=1e-6, bounds=Bounds([0.0], [2.0])
    )
    assert_allclose(gradient, [4.0], atol=5e-6)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_gradient_accurate_at_engineering_magnitudes(x: float) -> None:
    """The default gradient step keeps the derivative of x**3 accurate at all tested magnitudes."""
    # The default step is h = s * max(|x|, 1) with s = cbrt(eps), about 6.1e-6. For |x| >= 1
    # the truncation error s**2 / 3 and the rounding error eps / (3 s) are both about 1.2e-11
    # relative to 3 x**2. For |x| < 1, h = s and the truncation error s**2, about 3.7e-11, is
    # below 1e-10.
    gradient = finite_difference_gradient(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(gradient, [3.0 * x**2], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_hessian_accurate_at_engineering_magnitudes(x: float) -> None:
    """The default Hessian step keeps the second derivative of x**3 accurate at all magnitudes."""
    # The central second difference of x**3 has no truncation error. The default step is
    # h = c * max(|x|, 1) with c = 1e-4. Each cubed probe has a relative rounding error of at
    # most 2 eps, so the error is at most 8 eps |x|**3 / h**2: 3e-8 relative to 6 |x| for
    # |x| >= 1.
    hessian = finite_difference_hessian(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(hessian, [[6.0 * x]], rtol=2e-5, atol=0.0)


@pytest.mark.parametrize(
    "derivative",
    [finite_difference_gradient, finite_difference_jacobian, finite_difference_hessian],
)
def test_derivative_rejects_invalid_steps(derivative: Callable[..., FloatArray]) -> None:
    """Every finite-difference derivative rejects a zero relative step."""
    with pytest.raises(ValueError, match="relative_step"):
        derivative(lambda x: np.sum(x * x), [0.0], relative_step=0.0)


@pytest.mark.parametrize("name", ["gradient_step", "jacobian_step", "hessian_step"])
@pytest.mark.parametrize("value", [True, 0.0, -1.0, np.inf, np.nan, 1 + 1j, [0.1]])
def test_derivative_policy_rejects_invalid_relative_controls(
    name: str, value: bool | float | complex | list[float]
) -> None:
    """DerivativePolicy rejects relative steps that are not finite positive real scalars."""
    with pytest.raises(ValueError, match=name):
        DerivativePolicy(**{name: value})


@pytest.mark.parametrize(
    "solver", [sequential_linear_programming, sequential_quadratic_programming]
)
def test_box_one_float_spacing_wide_raises_value_error_naming_the_variable(
    solver: Callable[[OptimizationProblem], OptimizationResult],
) -> None:
    """A box one float spacing wide raises ValueError that names the design variable."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.2) ** 2 + (points[:, 1] - 1.0) ** 2,
        initial_design=[0.0, 1.0],
        lower=[-1.0, 1.0],
        # A three-point stencil needs three distinct coordinates; this interval holds two floats.
        upper=[1.0, np.nextafter(1.0, 2.0)],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 0.5),
    )
    with pytest.raises(ValueError, match=r"relative_step.*design variable 1"):
        solver(problem)


def test_narrow_box_gradient_divides_after_summation() -> None:
    """The derivative of x at 0 in [0, 1e-160] is 1, although h**2 underflows."""
    # The one-sided step is half the box width, 5e-161. Division by h after the summation
    # forms no subnormal h**2.
    gradient = finite_difference_gradient(
        lambda point: float(point[0]), [0.0], bounds=Bounds([0.0], [1e-160])
    )
    assert_allclose(gradient, [1.0], rtol=1e-12, atol=0.0)


def test_rounding_distorted_stencil_raises_before_callback() -> None:
    """A stencil distorted by rounding raises ValueError before any callback evaluation."""
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        # The step 2e-16 at x = 1 rounds to probe offsets of 1.11 h, so the nominal weights fail.
        finite_difference_gradient(_forbidden, [1.0], relative_step=2e-16)


def test_typical_x_and_per_coordinate_steps_set_each_probe_step() -> None:
    """Coordinate i uses the probe step relative_step[i] * max(|x_i|, typical_x[i])."""
    probes: list[FloatArray] = []

    def linear(point: FloatArray) -> float:
        """Record the probe and return 3x + 5y."""
        probes.append(point.copy())
        return float(3.0 * point[0] + 5.0 * point[1])

    gradient = finite_difference_gradient(
        linear, [0.0, 0.0], relative_step=[1e-3, 2e-3], typical_x=[1.0, 10.0]
    )
    assert_allclose(gradient, [3.0, 5.0], rtol=1e-12)
    offsets = np.array(probes[1:])
    # At x = (0, 0) the steps (1e-3, 2e-3) and the typical magnitudes (1, 10) give the probe
    # steps 1e-3 and 2e-2.
    assert_allclose(sorted(np.abs(offsets[:, 0][offsets[:, 0] != 0.0])), [1e-3, 1e-3])
    assert_allclose(sorted(np.abs(offsets[:, 1][offsets[:, 1] != 0.0])), [2e-2, 2e-2])


def test_gradient_and_hessian_share_one_hessian_stencil() -> None:
    """One Hessian stencil gives the gradient and the Hessian at no extra callback cost."""
    calls = 0

    def quadratic(point: FloatArray) -> float:
        """Count calls and return x**2 + 3xy + 2y**2."""
        nonlocal calls
        calls += 1
        return float(point[0] ** 2 + 3.0 * point[0] * point[1] + 2.0 * point[1] ** 2)

    gradient, hessian = finite_difference_gradient_and_hessian(quadratic, [1.0, -1.0])
    hessian_calls = calls
    calls = 0
    finite_difference_hessian(quadratic, [1.0, -1.0])
    assert hessian_calls == calls
    # At (1, -1) the gradient is (-1, -1) and the Hessian is [[2, 3], [3, 4]].
    assert_allclose(gradient, [-1.0, -1.0], atol=1e-8)
    assert_allclose(hessian, [[2.0, 3.0], [3.0, 4.0]], atol=1e-6)


def test_batched_probes_give_the_scalar_derivatives_in_one_call() -> None:
    """Batched probes give bit-identical derivatives with the same rows in one call."""
    calls: list[int] = []

    def rows(points: FloatArray) -> FloatArray:
        """Count one call and its rows, and evaluate two cubic outputs per design row."""
        x = np.atleast_2d(points)
        calls.append(x.shape[0])
        return np.column_stack((x[:, 0] ** 3 + x[:, 0] * x[:, 1], x[:, 1] ** 2 * x[:, 2] - x[:, 0]))

    # x1 lies at its upper bound (one-sided stencil) and x2 is fixed. Both forms use the same
    # weights and summation order, so they agree bit for bit.
    bounds = Bounds([-2.0, -2.0, 0.5], [2.0, 1.0, 0.5])
    point = np.array([0.3, 1.0, 0.5])
    derivatives = (
        (finite_difference_gradient, lambda x: float(rows(x)[0, 0]), lambda x: rows(x)[:, 0]),
        (finite_difference_jacobian, lambda x: rows(x)[0], rows),
        (finite_difference_hessian, lambda x: float(rows(x)[0, 0]), lambda x: rows(x)[:, 0]),
    )
    for derivative, one_design, all_designs in derivatives:
        calls.clear()
        scalar_form = derivative(one_design, point, bounds=bounds)
        scalar_rows = list(calls)
        calls.clear()
        batch_form = derivative(all_designs, point, bounds=bounds, batched=True)
        assert np.array_equal(scalar_form, batch_form)
        assert calls == [sum(scalar_rows)]
        assert set(scalar_rows) == {1}


def test_two_probe_mixed_formula_is_exact_for_a_quadratic_with_fewer_rows() -> None:
    """The two-probe mixed formula is exact for a quadratic and needs n**2 + n probe rows."""
    calls = 0

    def quadratic(point: FloatArray) -> float:
        """Count one call and return ``x0**2 + 3 x0 x1 - x1 x2 + 2 x2**2``."""
        nonlocal calls
        calls += 1
        x0, x1, x2 = point
        return float(x0**2 + 3.0 * x0 * x1 - x1 * x2 + 2.0 * x2**2)

    expected = [[2.0, 3.0, 0.0], [3.0, 0.0, -1.0], [0.0, -1.0, 4.0]]
    interior = np.array([0.3, -0.2, 0.5])
    known = quadratic(interior)
    calls = 0
    product = finite_difference_hessian(quadratic, interior, value_at_point=known)
    # Both mixed formulas are exact for a quadratic. The product stencil costs 2 n**2 = 18
    # probe rows and the two-probe formula n**2 + n = 12.
    assert calls == 18
    calls = 0
    two_probe = finite_difference_hessian(
        quadratic, interior, value_at_point=known, two_probe_mixed=True
    )
    assert calls == 12
    assert_allclose(product, expected, atol=1e-6)
    assert_allclose(two_probe, expected, atol=1e-6)
    # At the upper bound of x1 its stencil is one-sided, so its pairs keep the product stencil.
    bounds = Bounds([-1.0, -1.0, -1.0], [1.0, -0.2, 1.0])
    at_bound = [
        finite_difference_hessian(quadratic, interior, bounds=bounds, two_probe_mixed=flag)
        for flag in (False, True)
    ]
    assert np.array_equal(at_bound[0][1], at_bound[1][1])


def test_two_point_stencil_uses_one_probe_per_coordinate_inside_the_bounds() -> None:
    """The two-point stencil uses one in-box probe per free coordinate and needs distinct probes."""
    probes: list[FloatArray] = []

    def linear(point: FloatArray) -> float:
        """Record the design and return ``3 x0 - 2 x1 + x2``."""
        probes.append(point.copy())
        return float(3.0 * point[0] - 2.0 * point[1] + point[2])

    bounds = Bounds([-1.0, -1.0, 0.5], [1.0, 0.4, 0.5])
    point = np.array([0.2, 0.4, 0.5])
    gradient = finite_difference_gradient(
        linear,
        point,
        bounds=bounds,
        value_at_point=linear(point),
        stencil="two-point",
        relative_step=TWO_POINT_GRADIENT_STEP,
    )
    assert_allclose(gradient, [3.0, -2.0, 0.0], rtol=1e-7)
    # One call gives the value at the point; each free coordinate costs one probe. x1 lies at
    # its upper bound, so its probe lies below the point. The fixed x2 costs no probe.
    assert len(probes) == 1 + 2
    assert probes[1][0] > point[0] and probes[2][1] < point[1]
    assert all(np.all(bounds.contains(probe)) for probe in probes)
    # A step below the float spacing of 1 gives no two distinct probes.
    with pytest.raises(ValueError, match="two distinct finite probes for design variable 0"):
        finite_difference_gradient(
            lambda x: float(x[0]), [1.0], relative_step=1e-20, stencil="two-point"
        )


def test_derivative_beyond_float64_range_raises_value_error_naming_its_entry() -> None:
    """A derivative beyond the float64 range raises ValueError that names its entry."""
    # The exact derivative 2e308 exceeds the float64 maximum, about 1.8e308. The probe values
    # stay finite (about 1.2e303 for h = 6.1e-6); only the division by h overflows.
    with pytest.raises(ValueError, match="design variable 0 is not finite"):
        finite_difference_gradient(lambda point: 1e308 * (2.0 * point[0]), [0.0])


@pytest.mark.parametrize("method", [finite_difference_gradient, finite_difference_hessian])
def test_scalar_derivatives_reject_vector_callback_outputs(
    method: Callable[..., FloatArray],
) -> None:
    """Scalar gradient and Hessian routines reject a callback with a vector output."""
    with pytest.raises(ValueError, match="stable width"):
        method(lambda point: np.array([point[0], point[0] ** 2]), [1.0])


def test_jacobian_with_supplied_value_never_calls_the_callback_at_the_point() -> None:
    """A supplied value at the point replaces the callback there, also in a one-sided stencil."""
    point = np.array([0.0, 0.5])

    def residuals(x: FloatArray) -> FloatArray:
        """Return (x0**2, x0 + 3 x1), and fail when called at the point."""
        if np.array_equal(x, point):
            raise RuntimeError("callback reached the point")
        return np.array([x[0] ** 2, x[0] + 3.0 * x[1]])

    jacobian = finite_difference_jacobian(
        residuals, point, bounds=Bounds([0.0, 0.0], [1.0, 1.0]), value_at_point=[0.0, 1.5]
    )
    # At the lower bound x0 = 0 the one-sided stencil has a probe at the point itself. The
    # three-point formulas are exact for these polynomials up to rounding.
    assert_allclose(jacobian, [[0.0, 0.0], [1.0, 3.0]], atol=1e-6)


def test_bounded_probes_take_the_clipped_zero_sign_of_the_bounds() -> None:
    """Every probe at a zero bound equals its own Bounds.clip, including the sign of zero."""
    probes: list[FloatArray] = []

    def signed(x: FloatArray) -> FloatArray:
        """Record the design and return ``(2 + signbit(x0)) * x1``."""
        probes.append(x.copy())
        return np.array([(2.0 + float(np.signbit(x[0]))) * x[1]])

    # numpy.clip returns the bound when a value equals it, so a zero at a zero bound takes the
    # sign of the bound. x0 is fixed at +0.0 and the point holds -0.0, so every probe has
    # x0 = +0.0 and the slope in x1 is 2. Supplied base values avoid the unclipped point call.
    fixed_zero = Bounds([0.0, -2.0], [0.0, 2.0])
    jacobian = finite_difference_jacobian(
        signed, [-0.0, 1.0], bounds=fixed_zero, value_at_point=[3.0]
    )
    assert_allclose(jacobian, [[0.0, 2.0]], rtol=1e-9)
    assert probes
    for design in probes:
        clipped = fixed_zero.clip(design)[0]
        assert np.array_equal(design.view(np.int64), clipped.view(np.int64))

    probes.clear()

    def quadratic(x: FloatArray) -> float:
        """Record the design and return ``x1**2 + x1 * x2 + x2**2``."""
        probes.append(x.copy())
        return float(x[1] ** 2 + x[1] * x[2] + x[2] ** 2)

    # x1 holds +0.0 at the lower bound -0.0, so its forward stencil and the mixed probes that
    # keep it at offset zero give -0.0.
    zero_bounds = Bounds([0.0, -0.0, 0.0], [0.0, 1.0, 1.0])
    finite_difference_hessian(quadratic, [-0.0, 0.0, 0.5], bounds=zero_bounds, value_at_point=0.25)
    assert any(np.signbit(design[1]) for design in probes)
    for design in probes:
        clipped = zero_bounds.clip(design)[0]
        assert np.array_equal(design.view(np.int64), clipped.view(np.int64))


def test_jacobian_of_a_callback_with_one_reused_output_buffer_is_correct() -> None:
    """A callback that reuses one output array gives the true Jacobian, not a zero one."""
    buffer = np.empty(1)

    def linear(x: FloatArray) -> FloatArray:
        """Write ``2 x0 + 3 x1`` into the shared buffer and return the buffer."""
        buffer[0] = 2.0 * x[0] + 3.0 * x[1]
        return buffer

    # Both base-value forms must copy each probe value before the next call overwrites it.
    for value_at_point in (None, [0.0]):
        jacobian = finite_difference_jacobian(linear, [0.0, 0.0], value_at_point=value_at_point)
        assert_allclose(jacobian, [[2.0, 3.0]], rtol=1e-9)


def test_jacobian_rejects_changed_width_and_nonfinite_outputs() -> None:
    """The Jacobian rejects outputs that change width or are not finite."""
    with pytest.raises(ValueError, match="stable width"):
        finite_difference_jacobian(
            lambda point: np.array([0.0, 1.0]) if point[0] == 0 else np.array([1.0]), [0.0]
        )
    with pytest.raises(ValueError, match="finite outputs"):
        finite_difference_jacobian(lambda point: np.array([np.nan]), [0.0])


def test_derivative_domain_and_representability_precede_callbacks() -> None:
    """A bounds dimension mismatch and a collapsed step raise before any callback."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid derivative inputs reach model evaluation."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="bounds"):
        finite_difference_jacobian(forbidden, [0, 0], bounds=Bounds([-1], [1]))
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_gradient(forbidden, [1.0], relative_step=1e-30)


def test_larger_derivative_step_resolves_quantized_objective_descent() -> None:
    """A larger gradient step finds the descent of an objective rounded to hundredths."""
    problem = _bounded_problem(
        lambda points: np.round(points[:, 0] * 100) / 100,
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )
    fine = sequential_quadratic_programming(
        problem, options=SqpOptions(max_iterations=1, use_bfgs=True)
    )
    # Tiny probes see a flat objective; the step 0.1 spans many rounding bins.
    coarse = sequential_quadratic_programming(
        problem,
        options=SqpOptions(
            max_iterations=1,
            use_bfgs=True,
            derivative_policy=DerivativePolicy(gradient_step=0.1),
        ),
    )
    assert coarse.objective_value < fine.objective_value - 0.1
    assert np.all(problem.bounds.contains(coarse.point))


def test_bfgs_updates_satisfy_secant_equations() -> None:
    """Direct and inverse BFGS updates satisfy their secant equations."""

    step = np.array([1.0, 0.0])
    gradient_change = np.array([2.0, 1.0])
    hessian, record = damped_bfgs_hessian_update(np.eye(2), step, gradient_change)
    inverse, accepted_inverse = bfgs_inverse_update(np.eye(2), step, gradient_change)
    assert not record.skipped
    assert record.damping == 1.0
    assert accepted_inverse
    assert_allclose(hessian @ step, gradient_change)
    assert_allclose(inverse @ gradient_change, step)


def test_rank_two_inverse_update_equals_the_product_form() -> None:
    """The rank-two inverse BFGS form equals the product form and keeps its curvature guard."""
    rng = np.random.default_rng(4)
    factor = rng.normal(size=(6, 6))
    inverse = factor @ factor.T / 6.0 + np.eye(6)
    step = rng.normal(size=6)
    change = step + 0.2 * rng.normal(size=6)
    # (I - rho s y.T) H (I - rho y s.T) + rho s s.T expands to
    # H - rho (s (Hy).T + (Hy) s.T) + rho (1 + rho y.T H y) s s.T, the same matrix.
    product, product_applied = bfgs_inverse_update(inverse, step, change)
    rank_two, rank_two_applied = bfgs_inverse_update(inverse, step, change, form="rank-two")
    assert product_applied and rank_two_applied
    assert_allclose(rank_two, product, rtol=1e-12, atol=1e-12)
    assert_allclose(rank_two @ change, step, rtol=1e-12, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(rank_two) > 0.0)
    _, rejected = bfgs_inverse_update(inverse, step, -step, form="rank-two")
    assert not rejected
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2 + 3.0 * (x[:, 1] + 0.5) ** 2 + x[:, 0] * x[:, 1],
        initial_design=[0.0, 0.0],
        lower=[-3.0, -3.0],
        upper=[3.0, 3.0],
    )
    runs = [
        quasi_newton(problem, options=QuasiNewtonOptions(inverse_update_form=form))
        for form in ("product", "rank-two")
    ]
    assert all(run.success for run in runs)
    assert_allclose(runs[1].point, runs[0].point, atol=1e-6)


def test_damped_bfgs_update_keeps_negative_curvature_information() -> None:
    """Powell damping keeps the update positive definite after a negative-curvature step."""
    # With B = I, s = (1, 0), and y = (-1, 0): s.T y = -1 < 0.2 s.T B s = 0.2, so
    # theta = 0.8 / (1 - (-1)) = 0.4 and r = 0.4 y + 0.6 B s = (0.2, 0). diag(0.2, 1) maps s to r.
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
    """The inverse update accepts a positive curvature that is small only in absolute terms."""
    matrix, applied = bfgs_inverse_update(np.eye(1), [1e-4], [2e-12])
    assert applied
    assert np.all(np.isfinite(matrix))
    assert matrix[0, 0] > 0.0
    # The scalar secant equation gives the inverse curvature s / y = 1e-4 / 2e-12 = 5e7.
    np.testing.assert_allclose(matrix, [[5e7]], rtol=1e-8, atol=0.0)


@pytest.mark.parametrize(
    ("displacement", "change", "applied"), [(1e154, 1e-154, True), (1e150, 1e-160, False)]
)
def test_bfgs_inverse_update_never_applies_an_infinite_matrix(
    displacement: float, change: float, applied: bool
) -> None:
    """An inverse update near the float64 maximum is either applied finite or skipped."""
    # The update holds the entry s0**2 / (s0 y0). It is 1e308 for (1e154, 1e-154), finite
    # because halving precedes the symmetrizing addition, and 1e310 for (1e150, 1e-160).
    matrix, was_applied = bfgs_inverse_update(np.eye(2), [displacement, 0.0], [change, 0.0])
    assert was_applied is applied
    assert np.all(np.isfinite(matrix))
    if applied:
        assert matrix[0, 0] == pytest.approx(displacement / change, rel=1e-12)
    else:
        assert_allclose(matrix, np.eye(2), atol=0.0)


@pytest.mark.parametrize(
    ("step", "change", "tolerance", "reason", "curvature", "threshold"),
    [
        ((1.0, 0.0), (2.0, 0.0), 1e-12, None, 2.0, 2e-12),
        ((1.0, 0.0), (1.0, 1.0), 0.5, None, 1.0, 0.5 * np.sqrt(2.0)),
        ((0.0, 0.0), (1.0, 1.0), 1e-12, "no-change", 0.0, 0.0),
        ((1.0, 0.0), (0.0, 0.0), 1e-12, "no-change", 0.0, 0.0),
        ((1.0, 0.0), (-1.0, 0.0), 1e-12, "curvature", -1.0, 1e-12),
        ((1.0, 0.0), (1.0, 1.0), 0.8, "curvature", 1.0, 0.8 * np.sqrt(2.0)),
        # The curvature overflows; the record names it before the curvature test.
        ((1e200, 0.0), (1e200, 0.0), 1e-12, "nonfinite", np.inf, np.inf),
        # The curvature test passes, but the update entry 1e310 overflows.
        ((1e150, 0.0), (1e-160, 0.0), 1e-12, "nonfinite", 1e-10, 1e-22),
        # The norm product overflows, and 0 * inf gives a NaN threshold.
        ((1e200, 0.0), (0.0, 1e200), 0.0, "curvature", 0.0, np.nan),
    ],
)
def test_bfgs_inverse_update_record_names_the_skip_reason(
    step: tuple[float, float],
    change: tuple[float, float],
    tolerance: float,
    reason: str | None,
    curvature: float,
    threshold: float,
) -> None:
    """The inverse-update record names the first failed check and keeps its evidence."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix, record = bfgs_inverse_update_with_record(
            np.eye(2), step, change, curvature_tolerance=tolerance
        )
    assert record.skip_reason == reason
    assert record.applied is (reason is None)
    # The record holds y @ s and the threshold t * norm(y) * norm(s).
    assert record.curvature == pytest.approx(curvature, rel=1e-12)
    assert record.curvature_threshold == pytest.approx(threshold, rel=1e-12, nan_ok=True)
    flag_matrix, flag = bfgs_inverse_update(np.eye(2), step, change, curvature_tolerance=tolerance)
    assert flag is record.applied
    assert np.array_equal(flag_matrix, matrix)
    # Every skip returns an unchanged copy of H = I.
    if reason is not None:
        assert np.array_equal(matrix, np.eye(2))
        assert record.first_term is None


def test_bfgs_inverse_update_terms_rebuild_the_rank_two_update() -> None:
    """The recorded terms rebuild the rank-two update and are absent unless requested."""
    matrix, record = bfgs_inverse_update_with_record(
        np.eye(2), [1.0, 0.0], [2.0, 1.0], form="rank-two", include_terms=True
    )
    assert record.first_term is not None
    assert record.second_term is not None
    assert record.third_term is not None
    rebuilt = record.first_term - record.third_term + record.second_term
    assert np.array_equal(0.5 * rebuilt + 0.5 * rebuilt.T, matrix)
    # With H = I, s = (1, 0), and y = (2, 1): u = (0.5, 0), Hy = (2, 1), c = 1 + 5 / 2 = 3.5,
    # second term c outer(u, s), third term outer(u, Hy) + outer(Hy, u). Every value is a
    # binary fraction, so the comparisons are exact.
    assert np.array_equal(matrix, [[0.75, -0.5], [-0.5, 1.0]])
    assert np.array_equal(record.second_term, [[1.75, 0.0], [0.0, 0.0]])
    assert np.array_equal(record.third_term, [[2.0, 0.5], [0.5, 0.0]])
    _, without_terms = bfgs_inverse_update_with_record(
        np.eye(2), [1.0, 0.0], [2.0, 1.0], form="rank-two"
    )
    assert without_terms.applied
    assert without_terms.first_term is None
    assert without_terms.second_term is None
    assert without_terms.third_term is None


def test_negligible_step_uses_the_rounding_scale_of_each_coordinate() -> None:
    """A step is negligible only within ten units in the last place of each coordinate."""
    reference = np.vstack(([1.0, 1e6], [1.0, 1e6]))
    assert not is_negligible_step([1e-10, 0.0], reference)[0]
    assert is_negligible_step([1e-16, 0.0], reference)[0]
    # A large second coordinate must not hide the motion of the small first coordinate.
    negligible, norm, tolerance = is_negligible_step([1e-10, 1e-12], [1.0, 1e6])
    assert not negligible
    assert norm == pytest.approx(np.hypot(1e-10, 1e-12))
    assert_allclose(tolerance, 10.0 * np.spacing([1.0, 1e6]))
