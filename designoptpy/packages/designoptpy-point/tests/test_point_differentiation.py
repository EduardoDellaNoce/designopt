# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check finite-difference derivatives and quasi-Newton secant updates.

Analytic polynomials give known gradients, Jacobians, and Hessians.
Inside the supported domain, three-point formulas keep analytic accuracy at engineering magnitudes.
Bounded stencils never evaluate a callback outside its box or along a fixed coordinate.
Outside the domain, a stencil or a derivative raises ValueError that names the design variable.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    LocalOptions,
    NonlinearConstraints,
    OptimizationProblem,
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
    """Fail if an input outside the supported domain reaches model evaluation.

    Parameters
    ----------
    point : FloatArray
        Finite real design vector, shape (1,), for the stated polynomial or
        derivative callback.

    Returns
    -------
    None
        This callback never returns.

    Raises
    ------
    RuntimeError
        Any invocation means that validation failed to reject the input first.

    Notes
    -----
    The enclosing test checks that input validation runs before this callback.
    """
    raise RuntimeError("callback reached")


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray] | None
        Objective callback evaluated on design rows; None selects the fixture's sum-
        of-squares default.
    constraints : NonlinearConstraints | None
        Optional nonlinear residual callbacks. None creates no nonlinear
        requirements.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The domain is [-2, 2] with initial design zero. The default objective x**2 has
    its zero minimum there; supplied callbacks replace the objective or add
    nonlinear requirements.
    """
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_finite_differences_recover_quadratic_derivatives() -> None:
    """Central differences recover analytic gradient, Jacobian, and Hessian.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Differentiating x0**2 + 3*x1**2 + x0*x1 gives gradient (2*x0 + x1, 6*x1 + x0)
    and Hessian [[2, 1], [1, 6]]. The vector polynomial supplies an independent
    analytic Jacobian.

    Regression: Prevent loss of analytic polynomial gradients, Jacobians, or mixed curvature.
    """

    point = np.array([0.7, -1.2])

    def scalar(x: FloatArray) -> float:
        """Evaluate x0**2 + 3*x1**2 + x0*x1 at one two-variable design.

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or residual
            function.

        Returns
        -------
        float
            Real scalar value ``float(x[0] ** 2 + 3.0 * x[1] ** 2 + x[0] * x[1])`` at
            the supplied design.

        Notes
        -----
        The gradient is (2*x0 + x1, 6*x1 + x0) and the constant Hessian is [[2, 1], [1,
        6]].
        """
        return float(x[0] ** 2 + 3.0 * x[1] ** 2 + x[0] * x[1])

    def vector(x: FloatArray) -> FloatArray:
        """Evaluate the two residuals (x0*x1, x0 + 2*x1).

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or residual
            function.

        Returns
        -------
        FloatArray
            Residual vector [x0*x1, x0 + 2*x1], shape (2,), with Jacobian rows [x1, x0]
            and [1, 2].

        Notes
        -----
        The literal output is ``np.array([x[0] * x[1], x[0] + 2.0 * x[1]])``.
        """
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
    """Both domain routes recover a formula-based quadratic Hessian.

    Parameters
    ----------
    bounds : Bounds | None
        Optional finite derivative box; None exercises the unrestricted stencil
        route. Cases: ``None``, ``Bounds([-2.0, -2.0], [2.0, 2.0])``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The quadratic 2*x0**2 + 3*x0*x1 + 4*x1**2 has constant Hessian [[4, 3], [3, 8]].
    Bounds change only the available stencil, not that derivative.

    Regression: Prevent the bounded Hessian route from changing a quadratic mixed derivative.
    """

    def objective(point: FloatArray) -> float:
        """Return a quadratic whose mixed derivative is three.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(2.0 * point[0] ** 2 + 3.0 * point[0] * point[1] +
            4.0 * point[1] ** 2)`` at the supplied design.

        Notes
        -----
        Two differentiations give Hessian [[4, 3], [3, 8]]. The mixed entry must survive
        both bounded and unrestricted stencil routes.
        """
        return float(2.0 * point[0] ** 2 + 3.0 * point[0] * point[1] + 4.0 * point[1] ** 2)

    actual = finite_difference_hessian(objective, [0.25, -0.5], relative_step=1e-3, bounds=bounds)
    np.testing.assert_allclose(actual, [[4.0, 3.0], [3.0, 8.0]], atol=1e-8)


@pytest.mark.parametrize("point", [[0.0, 0.0], [1.0, 1.0]])
def test_hessian_one_sided_stencils_respect_domain(point: list[float]) -> None:
    """Lower and upper endpoints never evaluate outside the callback domain.

    Parameters
    ----------
    point : list[float]
        Finite single design vector. Its dimension and coordinate domain follow the
        polynomial fixture. Cases: ``[0.0, 0.0]``, ``[1.0, 1.0]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The tested endpoints are (0, 0) and (1, 1) in the unit square. One-sided three-
    point formulas are exact for the quadratic up to rounding.

    Regression: Prevent endpoint Hessian stencils from evaluating outside the unit box.
    """

    def objective(value: FloatArray) -> float:
        """Reject out-of-domain probes and return a formula-based quadratic.

        Parameters
        ----------
        value : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(value[0] ** 2 + 2.0 * value[0] * value[1] + 3.0 *
            value[1] ** 2)`` at the supplied design.

        Notes
        -----
        The domain is [0, 1] in both coordinates. One-sided quadratic differences
        recover [[2, 2], [2, 6]] without outside probes.
        """
        assert np.all(value >= 0.0) and np.all(value <= 1.0)
        return float(value[0] ** 2 + 2.0 * value[0] * value[1] + 3.0 * value[1] ** 2)

    actual = finite_difference_hessian(
        objective, point, relative_step=1e-3, bounds=Bounds([0.0, 0.0], [1.0, 1.0])
    )
    np.testing.assert_allclose(actual, [[2.0, 2.0], [2.0, 6.0]], atol=1e-8)


def test_bounded_hessian_skips_fixed_coordinates() -> None:
    """A fixed dimension is never perturbed by derivative evaluation.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The domain {0} x [0, 1] allows curvature only in coordinate one. Its x1**2
    objective gives diagonal (0, 2) without perturbing the fixed coordinate.

    Regression: Prevent Hessian probes from perturbing a fixed coordinate.
    """

    def objective(point: FloatArray) -> float:
        """Return a quadratic only on its declared domain.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(point[1] ** 2)`` at the supplied design.

        Notes
        -----
        The domain is {0} x [0, 1]. The free-coordinate second derivative is two; fixed-
        coordinate entries are zero because no feasible perturbation exists.
        """
        assert point[0] == pytest.approx(0.0, abs=1e-12)
        assert 0.0 <= point[1] <= 1.0
        return float(point[1] ** 2)

    hessian = finite_difference_hessian(
        objective, [0.0, 0.0], bounds=Bounds([0.0, 0.0], [0.0, 1.0])
    )
    np.testing.assert_allclose(hessian, [[0.0, 0.0], [0.0, 2.0]], atol=1e-5)


def test_bounded_gradient_at_an_upper_bound_uses_the_available_domain() -> None:
    """The derivative of x**2 at the upper bound x = 2 is 4, and no probe leaves [0,
    2].

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At the upper endpoint two, x**2 has derivative four. A backward stencil must
    recover it while every callback point stays in [0, 2].

    Regression: Prevent an upper-bound gradient stencil from probing outside its available interval.
    """

    def bounded_bowl(point: FloatArray) -> float:
        """Evaluate x**2 only on the controlled interval [0, 2].

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(point[0] ** 2)`` at the supplied design.

        Notes
        -----
        At the upper endpoint two, the derivative is four. An inward one-sided stencil
        must stay inside [0, 2].
        """
        assert 0.0 <= point[0] <= 2.0
        return float(point[0] ** 2)

    gradient = finite_difference_gradient(
        bounded_bowl, [2.0], relative_step=1e-6, bounds=Bounds([0.0], [2.0])
    )
    assert_allclose(gradient, [4.0], atol=5e-6)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_gradient_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central difference of x**3 equals 3 * x**2 + h**2 plus rounding error.

    Parameters
    ----------
    x : float
        Finite design coordinate or design vector used by the selected analytic
        fixture.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default step is h = s * max(|x|, 1) with s = cbrt(eps), about 6.1e-6. This
    step balances truncation and rounding. For |x| >= 1, the truncation error s**2 /
    3 and the rounding error eps / (3 * s) are both about 1.2e-11 relative to 3 *
    x**2. For |x| < 1, h = s and the truncation error is s**2, about 3.7e-11, below
    the absolute 1e-10.

    Regression: Prevent cubic gradient errors across the tested engineering magnitudes.
    """
    gradient = finite_difference_gradient(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(gradient, [3.0 * x**2], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("x", ENGINEERING_MAGNITUDES)
def test_relative_step_keeps_cubic_hessian_accurate_at_engineering_magnitudes(x: float) -> None:
    """The central second difference of x**3 has no truncation error.

    Parameters
    ----------
    x : float
        Finite design coordinate or design vector used by the selected analytic
        fixture.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default step is h = c * max(|x|, 1) with c = 1e-4, near eps**(1/4). Each
    cubed probe value has a relative rounding error of at most 2 * eps. The weights
    (1, -2, 1) / h**2 then bound the error by 8 * eps * |x|**3 / h**2. The bound is
    largest for |x| >= 1: 8 * eps / c**2 * |x|, about 1.8e-7 * |x|, or 3e-8 relative
    to 6 * |x|.

    Regression: Prevent cubic Hessian errors across the tested engineering magnitudes.
    """
    hessian = finite_difference_hessian(lambda point: float(point[0] ** 3), [x])
    np.testing.assert_allclose(hessian, [[6.0 * x]], rtol=2e-5, atol=0.0)


@pytest.mark.parametrize(
    "derivative",
    [finite_difference_gradient, finite_difference_jacobian, finite_difference_hessian],
)
def test_derivative_rejects_invalid_steps(derivative: Callable[..., FloatArray]) -> None:
    """Every derivative boundary enforces the documented positive step.

    Parameters
    ----------
    derivative : Callable[..., FloatArray]
        Numerical derivative function selected from gradient, Jacobian, and Hessian
        evaluation. Cases: ``finite_difference_gradient``,
        ``finite_difference_jacobian``, ``finite_difference_hessian``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Finite-difference formulas divide by probe spacing. Zero spacing defines no
    derivative and must fail at each public derivative boundary.

    Regression: Prevent nonpositive probe steps from entering derivative evaluation.
    """
    with pytest.raises(ValueError, match="relative_step"):
        derivative(lambda x: np.sum(x * x), [0.0], relative_step=0.0)


@pytest.mark.parametrize(
    "name", ["gradient_relative_step", "jacobian_relative_step", "hessian_relative_step"]
)
@pytest.mark.parametrize("value", [True, 0.0, -1.0, np.inf, np.nan, 1 + 1j, [0.1]])
def test_derivative_policy_rejects_invalid_relative_controls(
    name: str, value: bool | float | complex | list[float]
) -> None:
    """Reject relative derivative controls outside their finite positive scalar domain.

    Parameters
    ----------
    name : str
        Selected registry name or option field; the parameter table defines the
        exercised cases. Cases: ``'gradient_relative_step'``,
        ``'jacobian_relative_step'``, ``'hessian_relative_step'``.
    value : bool | float | complex | list[float]
        Deliberately invalid control from the parameter table, rather than a
        supported numerical input. Cases: ``True``, ``0.0``, ``-1.0``, ``np.inf``,
        ``np.nan``, ``1 + 1j``, ``[0.1]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Relative steps must be finite positive real scalars. Boolean, complex, list,
    zero, and nonfinite cases are intentional invalid inputs.

    Regression: Prevent nonreal, nonfinite, nonscalar, or boolean relative-step controls.
    """
    with pytest.raises(ValueError, match=name):
        DerivativePolicy(**{name: value})


@pytest.mark.parametrize(
    "solver", [sequential_linear_programming, sequential_quadratic_programming]
)
def test_box_one_float_spacing_wide_raises_value_error_naming_the_variable(
    solver: Callable[[OptimizationProblem], OptimizationResult],
) -> None:
    """Require a variable-specific error when a box cannot support a derivative
    stencil.

    Parameters
    ----------
    solver : Callable[[OptimizationProblem], OptimizationResult]
        Solver selected by the parameter table; every case must satisfy the stated
        result contract. Cases: ``sequential_linear_programming``,
        ``sequential_quadratic_programming``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Three-point derivatives need distinct representable coordinates. An interval one
    floating-point spacing wide cannot provide that stencil.

    Regression: Prevent unrepresentable stencils from failing without a variable diagnostic.
    """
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
    """The derivative of x at 0 in [0, 1e-160] is 1, although the step squares below
    1e-308.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The one-sided step is half the box width, 5e-161. The weighted sum of value
    differences is divided by h after the summation, so no subnormal h**2 is formed.

    Regression: Prevent premature step squaring from underflowing a valid narrow-box gradient.
    """
    gradient = finite_difference_gradient(
        lambda point: float(point[0]), [0.0], bounds=Bounds([0.0], [1e-160])
    )
    assert_allclose(gradient, [1.0], rtol=1e-12, atol=0.0)


def test_rounding_distorted_stencil_raises_before_callback() -> None:
    """The step 2e-16 at x = 1 rounds to probe offsets 1.11 h, an 11 percent
    distortion.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The nominal weights then do not describe the evaluated probes. The stencil
    therefore raises ValueError before any evaluation. The message names the
    relative step and the design variable.

    Regression: Prevent rounded probe offsets from using invalid nominal finite-difference weights.
    """
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_gradient(_forbidden, [1.0], relative_step=2e-16)


def test_typical_x_and_per_coordinate_steps_set_each_probe_step() -> None:
    """Coordinate i uses the step relative_step[i] * max(|x_i|, typical_x[i]).

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At x = (0, 0) the steps (1e-3, 2e-3) and typical magnitudes (1, 10) give the
    probe steps 1e-3 and 2e-2. The central probes of the linear function 3x + 5y
    recover (3, 5).

    Regression: Prevent ignored per-coordinate typical magnitudes or requested probe steps.
    """
    probes: list[FloatArray] = []

    def linear(point: FloatArray) -> float:
        """Record the probe and evaluate 3x + 5y.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(3.0 * point[0] + 5.0 * point[1])`` at the supplied
            design.

        Notes
        -----
        The exact gradient is (3, 5) at every point. Probe copies reveal the independent
        coordinate step magnitudes.
        """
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

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For f = x**2 + 3xy + 2y**2 at (1, -1), the gradient is (-1, -1) and the Hessian
    [[2, 3], [3, 4]]. The gradient costs no callback beyond the Hessian probes.

    Regression: Prevent combined gradient/Hessian evaluation from repeating stencil work.
    """
    calls = 0

    def quadratic(point: FloatArray) -> float:
        """Count calls and evaluate the quadratic.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(point[0] ** 2 + 3.0 * point[0] * point[1] + 2.0 *
            point[1] ** 2)`` at the supplied design.

        Notes
        -----
        At (1, -1), the gradient is (-1, -1) and the Hessian [[2, 3], [3, 4]]. One
        stencil supplies both quantities without extra callback calls.
        """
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


def test_batched_probes_give_the_scalar_derivatives_in_one_call() -> None:
    """The batch form evaluates the same probe rows in one call and gives the same derivatives.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The cubic model treats its rows independently. The point lies at the upper bound of
    coordinate 1, so that coordinate uses a one-sided stencil, and coordinate 2 is fixed. The
    weights and the summation order are the same in both forms, so the gradient, the Jacobian,
    and the Hessian agree bit for bit. The batch form sends all rows that the scalar form sends
    one by one, in one call.

    Regression: Prevent batched finite-difference probes from changing the derivative or
    from splitting the sweep into several calls.
    """
    calls: list[int] = []

    def rows(points: FloatArray) -> FloatArray:
        """Count one call and its rows, and evaluate two cubic outputs per design row.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 3), or one design vector, shape (3,).

        Returns
        -------
        FloatArray
            Outputs ``(x0**3 + x0 * x1, x1**2 * x2 - x0)``, shape (n_rows, 2).
        """
        x = np.atleast_2d(points)
        calls.append(x.shape[0])
        return np.column_stack((x[:, 0] ** 3 + x[:, 0] * x[:, 1], x[:, 1] ** 2 * x[:, 2] - x[:, 0]))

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
    """The two-probe mixed formula recovers a quadratic Hessian with n**2 + n rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For f = x0**2 + 3 x0 x1 - x1 x2 + 2 x2**2 the Hessian is [[2, 3, 0], [3, 0, -1],
    [0, -1, 4]]. Both mixed formulas are exact for a quadratic. At an interior point the
    product stencil costs 2 n**2 = 18 probe rows and the two-probe formula n**2 + n = 12. At
    the upper bound of x1 the stencil of x1 is one-sided, so its pairs keep the product
    stencil and both forms give the same Hessian bit for bit.

    Regression: Prevent the two-probe option from losing exactness or from changing pairs
    that have a one-sided stencil.
    """
    calls = 0

    def quadratic(point: FloatArray) -> float:
        """Count one call and evaluate the quadratic.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (3,).

        Returns
        -------
        float
            ``x0**2 + 3 x0 x1 - x1 x2 + 2 x2**2``.
        """
        nonlocal calls
        calls += 1
        x0, x1, x2 = point
        return float(x0**2 + 3.0 * x0 * x1 - x1 * x2 + 2.0 * x2**2)

    expected = [[2.0, 3.0, 0.0], [3.0, 0.0, -1.0], [0.0, -1.0, 4.0]]
    interior = np.array([0.3, -0.2, 0.5])
    known = quadratic(interior)
    calls = 0
    product = finite_difference_hessian(quadratic, interior, value_at_point=known)
    assert calls == 18
    calls = 0
    two_probe = finite_difference_hessian(
        quadratic, interior, value_at_point=known, two_probe_mixed=True
    )
    assert calls == 12
    assert_allclose(product, expected, atol=1e-6)
    assert_allclose(two_probe, expected, atol=1e-6)
    bounds = Bounds([-1.0, -1.0, -1.0], [1.0, -0.2, 1.0])
    at_bound = [
        finite_difference_hessian(quadratic, interior, bounds=bounds, two_probe_mixed=flag)
        for flag in (False, True)
    ]
    assert np.array_equal(at_bound[0][1], at_bound[1][1])


def test_two_point_stencil_uses_one_probe_per_coordinate_inside_the_bounds() -> None:
    """The two-point stencil differences a linear function exactly with one probe each.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A one-sided first difference is exact for a linear function, so the gradient of
    3 x0 - 2 x1 + x2 is (3, -2, 1) up to rounding. With the known value at the point, each free
    coordinate costs one probe. x1 lies at its upper bound, so its probe lies below the point,
    and x2 is fixed, so it costs none. A step below the float spacing of 1 gives no two distinct
    probes.

    Regression: Prevent the two-point option from adding probes, from leaving the box, or from
    losing the domain check of its probes.
    """
    probes: list[FloatArray] = []

    def linear(point: FloatArray) -> float:
        """Record the design and evaluate the linear function.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (3,).

        Returns
        -------
        float
            ``3 x0 - 2 x1 + x2``.
        """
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
    assert len(probes) == 1 + 2
    assert probes[1][0] > point[0] and probes[2][1] < point[1]
    assert all(np.all(bounds.contains(probe)) for probe in probes)
    with pytest.raises(ValueError, match="two distinct finite probes for design variable 0"):
        finite_difference_gradient(
            lambda x: float(x[0]), [1.0], relative_step=1e-20, stencil="two-point"
        )


def test_derivative_beyond_float64_range_raises_value_error_naming_its_entry() -> None:
    """The exact derivative 2e308 exceeds the float64 maximum, about 1.8e308.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The probe values stay finite: 2e308 * h is about 1.2e303 for the default step h
    of 6.1e-6. The division by h after the summation leaves the float64 range.

    Regression: Prevent infinite derivatives from escaping without an entry diagnostic.
    """
    with pytest.raises(ValueError, match="design variable 0 is not finite"):
        finite_difference_gradient(lambda point: 1e308 * (2.0 * point[0]), [0.0])


@pytest.mark.parametrize("method", [finite_difference_gradient, finite_difference_hessian])
def test_scalar_derivatives_reject_vector_callback_outputs(
    method: Callable[..., FloatArray],
) -> None:
    """Scalar derivative functions require a scalar response from every callback
    evaluation.

    Parameters
    ----------
    method : Callable[..., FloatArray]
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``finite_difference_gradient``, ``finite_difference_hessian``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A scalar objective has one value per design. A two-entry response cannot define
    the single gradient or Hessian requested by these routines.

    Regression: Prevent scalar derivative routines from accepting vector callback responses.
    """
    with pytest.raises(ValueError, match="stable width"):
        method(lambda point: np.array([point[0], point[0] ** 2]), [1.0])


def test_jacobian_with_supplied_value_never_calls_the_callback_at_the_point() -> None:
    """The Jacobian of (x0**2, x0 + 3 x1) at (0, 0.5) is [[0, 0], [1, 3]].

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At the lower bound x0 = 0 the one-sided stencil has a probe at the point itself.
    The three-point formulas are exact for these polynomials, up to rounding near
    1e-8.

    Regression: Prevent supplied base values from triggering another Jacobian base callback.
    """
    point = np.array([0.0, 0.5])

    def residuals(x: FloatArray) -> FloatArray:
        """Return the polynomials away from the point and fail at the point.

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or residual
            function.

        Returns
        -------
        FloatArray
            Residual vector [x0**2, x0 + 3*x1], shape (2,), only away from the captured
            base point (0, 0.5).

        Notes
        -----
        The literal output is ``np.array([x[0] ** 2, x[0] + 3.0 * x[1]])``.
        """
        if np.array_equal(x, point):
            raise RuntimeError("callback reached the point")
        return np.array([x[0] ** 2, x[0] + 3.0 * x[1]])

    jacobian = finite_difference_jacobian(
        residuals, point, bounds=Bounds([0.0, 0.0], [1.0, 1.0]), value_at_point=[0.0, 1.5]
    )
    assert_allclose(jacobian, [[0.0, 0.0], [1.0, 3.0]], atol=1e-6)


def test_bounded_probes_take_the_clipped_zero_sign_of_the_bounds() -> None:
    """Every probe at zero bounds equals its own ``Bounds.clip``, bit for bit.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    ``numpy.clip`` returns the bound when a value equals it, so a zero coordinate at a zero
    bound takes the sign of the bound. In the first check, coordinate 0 is fixed at the bound
    0.0 and the point holds -0.0; every probe moves only coordinate 1, and its coordinate 0 is
    +0.0. The callback ``(2 + signbit(x0)) * x1`` then has the slope 2 in x1. In the second
    check, coordinate 1 holds +0.0 at the lower bound -0.0, so its forward stencil and the mixed
    probes that keep it at offset zero give -0.0. Both supplied base values avoid the
    unclipped call at the point itself.

    Regression: Prevent the probe construction from keeping the zero sign of the point where
    the whole-design clip of the probe gives the sign of the bound.
    """
    probes: list[FloatArray] = []

    def signed(x: FloatArray) -> FloatArray:
        """Record the design and return ``(2 + signbit(x0)) * x1``.

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (2,).

        Returns
        -------
        FloatArray
            One output, shape (1,).
        """
        probes.append(x.copy())
        return np.array([(2.0 + float(np.signbit(x[0]))) * x[1]])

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
        """Record the design and return a quadratic with one mixed term.

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (3,).

        Returns
        -------
        float
            ``x1**2 + x1 * x2 + x2**2``.
        """
        probes.append(x.copy())
        return float(x[1] ** 2 + x[1] * x[2] + x[2] ** 2)

    zero_bounds = Bounds([0.0, -0.0, 0.0], [0.0, 1.0, 1.0])
    finite_difference_hessian(quadratic, [-0.0, 0.0, 0.5], bounds=zero_bounds, value_at_point=0.25)
    assert any(np.signbit(design[1]) for design in probes)
    for design in probes:
        clipped = zero_bounds.clip(design)[0]
        assert np.array_equal(design.view(np.int64), clipped.view(np.int64))


def test_jacobian_of_a_callback_with_one_reused_output_buffer_is_correct() -> None:
    """A callback that writes every output into one array gives the Jacobian [[2, 3]].

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The callback returns the same array object at every call, with ``2 x0 + 3 x1`` written in
    place. The central differences of this linear function are exact up to rounding. The base
    value comes from the callback or from ``value_at_point``; both forms must keep each probe
    value before the next call overwrites the array.

    Regression: Prevent the probe sweep from keeping views of a reused callback output, which
    made every probe show the last value and gave a zero Jacobian.
    """
    buffer = np.empty(1)

    def linear(x: FloatArray) -> FloatArray:
        """Write ``2 x0 + 3 x1`` into the shared buffer and return the buffer.

        Parameters
        ----------
        x : FloatArray
            Finite real design vector, shape (2,).

        Returns
        -------
        FloatArray
            The shared buffer, shape (1,), holding the value of this call.
        """
        buffer[0] = 2.0 * x[0] + 3.0 * x[1]
        return buffer

    for value_at_point in (None, [0.0]):
        jacobian = finite_difference_jacobian(linear, [0.0, 0.0], value_at_point=value_at_point)
        assert_allclose(jacobian, [[2.0, 3.0]], rtol=1e-9)


def test_jacobian_rejects_changed_width_and_nonfinite_outputs() -> None:
    """Numerical probes require the same output width and finite values.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A Jacobian maps a fixed-width residual vector to coordinate derivatives. Changed
    width or NaN output makes that local linear map undefined.

    Regression: Prevent changing residual widths or nonfinite values from producing a Jacobian.
    """
    with pytest.raises(ValueError, match="stable width"):
        finite_difference_jacobian(
            lambda point: np.array([0.0, 1.0]) if point[0] == 0 else np.array([1.0]), [0.0]
        )
    with pytest.raises(ValueError, match="finite outputs"):
        finite_difference_jacobian(lambda point: np.array([np.nan]), [0.0])


def test_derivative_domain_and_representability_precede_callbacks() -> None:
    """Dimension mismatch and collapsed stencils fail at the derivative boundary.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A stencil needs matching coordinate dimensions and distinct representable
    probes. Neither a mismatched box nor a collapsed step supplies a valid
    derivative experiment.

    Regression: Prevent invalid dimensions or collapsed stencils from reaching model callbacks.
    """

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid derivative inputs reach model evaluation.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        None
            This callback never returns.

        Raises
        ------
        RuntimeError
            Any invocation means that validation failed to reject the input first.

        Notes
        -----
        The enclosing test checks that input validation runs before this callback.
        """
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="bounds"):
        finite_difference_jacobian(forbidden, [0, 0], bounds=Bounds([-1], [1]))
    with pytest.raises(ValueError, match=r"relative_step.*design variable 0"):
        finite_difference_gradient(forbidden, [1.0], relative_step=1e-30)


def test_larger_derivative_step_resolves_quantized_objective_descent() -> None:
    """Scoped steps can recover a descent signal in coarsely resolved models.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Rounding x to hundredths makes tiny probes appear flat. A step of 0.1 spans
    quantization bins and recovers a useful descending signal within the box.

    Regression: Prevent scoped derivative steps from being ignored for a quantized objective.
    """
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
    """Accepted Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates preserve the direct and
    inverse secant equations.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The direct matrix maps displacement to gradient change. Its inverse maps
    gradient change back to displacement.

    Regression: Prevent direct or inverse BFGS updates from violating the secant equations.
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


def test_rank_two_inverse_update_equals_the_product_form() -> None:
    """The rank-two inverse BFGS form gives the product-form matrix up to rounding.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Expanding ``(I - rho s y.T) H (I - rho y s.T) + rho s s.T`` gives
    ``H - rho (s (Hy).T + (Hy) s.T) + rho (1 + rho y.T H y) s s.T``, the same matrix in exact
    arithmetic. Both forms satisfy the inverse secant relation ``H_new y = s`` and keep a
    positive definite matrix for positive curvature. A quasi-Newton run with either form then
    reaches the same minimizer of a quadratic.

    Regression: Prevent the rank-two option from changing the BFGS update or its guard.
    """
    rng = np.random.default_rng(4)
    factor = rng.normal(size=(6, 6))
    inverse = factor @ factor.T / 6.0 + np.eye(6)
    step = rng.normal(size=6)
    change = step + 0.2 * rng.normal(size=6)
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
        quasi_newton(problem, options=LocalOptions(inverse_update_form=form))
        for form in ("product", "rank-two")
    ]
    assert all(run.success for run in runs)
    assert_allclose(runs[1].point, runs[0].point, atol=1e-6)


def test_damped_bfgs_update_keeps_negative_curvature_information() -> None:
    """Powell damping updates a positive definite matrix also after a negative-
    curvature step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Let B be the Hessian approximation, s the step, and y the gradient change. For
    B = I, s = (1, 0), and y = (-1, 0), s.T y = -1 is below 0.2 * s.T B s = 0.2.
    The damping factor is therefore theta = 0.8 / (1 - (-1)) = 0.4, and
    r = 0.4 y + 0.6 B s = (0.2, 0). The update gives diag(0.2, 1), which maps s to r.
    A zero step is skipped and leaves the matrix unchanged.

    Regression: Prevent negative curvature from defeating positive-definite damping.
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
    """Accept positive relative curvature when objective units make its absolute
    magnitude small.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The scalar secant equation requires inverse curvature s/y = 1e-4/(2e-12) = 5e7.
    Small absolute curvature is valid when relative curvature remains positive.

    Regression: Prevent small objective units from suppressing valid positive relative curvature.
    """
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

    Parameters
    ----------
    displacement : float
        Positive first-coordinate secant displacement near the floating-point
        representability limit. Cases: ``1e+154``, ``1e+150``.
    change : float
        Positive gradient change paired with the secant displacement. Cases:
        ``1e-154``, ``1e-160``.
    applied : bool
        Whether the analytic inverse update fits in finite float64 storage. Cases:
        ``True``, ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    With s = (s0, 0) and y = (y0, 0) the update holds the entry s0**2 / (s0 * y0).
    For s0 = 1e154 and y0 = 1e-154 the entry is 1e308, finite; halving before the
    symmetrizing addition keeps it finite. For s0 = 1e150 and y0 = 1e-160 the entry
    1e310 leaves the float64 range, so the update is skipped and the previous matrix
    returns.

    Regression: Prevent inverse updates from applying an infinite matrix near float64 limits.
    """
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
        ((1e200, 0.0), (1e200, 0.0), 1e-12, "nonfinite", np.inf, np.inf),
        ((1e150, 0.0), (1e-160, 0.0), 1e-12, "nonfinite", 1e-10, 1e-22),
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
    """The inverse-update record names the first failed check and keeps its evidence.

    Parameters
    ----------
    step, change : tuple[float, float]
        Design change s and gradient change y.
    tolerance : float
        Relative curvature tolerance t.
    reason : str | None
        Expected skip reason; None for an applied update.
    curvature, threshold : float
        Expected ``y @ s`` and ``t * (norm(y) * norm(s))``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The matrix is ``H = I``. A zero s or y gives ``"no-change"``. ``y @ s = -1`` and
    ``y @ s = 1 <= 0.8 * sqrt(2)`` fail the curvature test. ``s = y = (1e200, 0)`` overflows the
    curvature to infinity, an arithmetic failure that the record names ``"nonfinite"`` before
    the curvature test. ``s = (1e150, 0)`` and ``y = (1e-160, 0)`` pass the curvature test, but the
    update entry ``1e310`` overflows, so the symmetrized matrix is not finite. For
    ``s = (1e200, 0)``, ``y = (0, 1e200)``, and ``t = 0`` the product of the norms overflows and
    ``0 * inf`` gives a NaN threshold; the update is skipped as ``"curvature"``. Every skip
    returns an unchanged copy of H, and :func:`bfgs_inverse_update` returns the same matrix and
    flag.

    Regression: a skipped update without a truthful reason.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix, record = bfgs_inverse_update_with_record(
            np.eye(2), step, change, curvature_tolerance=tolerance
        )
    assert record.skip_reason == reason
    assert record.applied is (reason is None)
    assert record.curvature == pytest.approx(curvature, rel=1e-12)
    assert record.curvature_threshold == pytest.approx(threshold, rel=1e-12, nan_ok=True)
    flag_matrix, flag = bfgs_inverse_update(np.eye(2), step, change, curvature_tolerance=tolerance)
    assert flag is record.applied
    assert np.array_equal(flag_matrix, matrix)
    if reason is not None:
        assert np.array_equal(matrix, np.eye(2))
        assert record.first_term is None


def test_bfgs_inverse_update_terms_rebuild_the_rank_two_update() -> None:
    """The recorded terms rebuild the rank-two update, and they are absent unless requested.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For ``H = I``, ``s = (1, 0)``, and ``y = (2, 1)`` the curvature is two, so ``u = (0.5, 0)``,
    ``H y = (2, 1)``, and ``c = 1 + 5 / 2 = 3.5``. The second term is
    ``c * outer(u, s) = [[1.75, 0], [0, 0]]``, the third ``outer(u, Hy) + outer(Hy, u) =
    [[2, 0.5], [0.5, 0]]``, and ``H - third + second = [[0.75, -0.5], [-0.5, 1]]``, which is
    already symmetric. Every value is a binary fraction, so the comparison is exact.

    Regression: wrong or always-allocated term breakdown.
    """
    matrix, record = bfgs_inverse_update_with_record(
        np.eye(2), [1.0, 0.0], [2.0, 1.0], form="rank-two", include_terms=True
    )
    assert record.first_term is not None
    assert record.second_term is not None
    assert record.third_term is not None
    rebuilt = record.first_term - record.third_term + record.second_term
    assert np.array_equal(0.5 * rebuilt + 0.5 * rebuilt.T, matrix)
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
    """Only a step within ten units in the last place of its coordinate is negligible.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    At x = 1 the step 1e-10 moves the design, so it is real motion; 1e-16 cannot
    change x. A large second coordinate does not hide the motion of the small first
    coordinate.

    Regression: Prevent large coordinates from hiding representable small-coordinate motion.
    """
    reference = np.vstack(([1.0, 1e6], [1.0, 1e6]))
    assert not is_negligible_step([1e-10, 0.0], reference)[0]
    assert is_negligible_step([1e-16, 0.0], reference)[0]
    negligible, norm, tolerance = is_negligible_step([1e-10, 1e-12], [1.0, 1e6])
    assert not negligible
    assert norm == pytest.approx(np.hypot(1e-10, 1e-12))
    assert_allclose(tolerance, 10.0 * np.spacing([1.0, 1e6]))
