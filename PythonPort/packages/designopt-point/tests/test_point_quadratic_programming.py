"""Check convex quadratic program models and active-set solutions.

Analytic Karush-Kuhn-Tucker (KKT) solutions give known optima and multipliers.
Equivalent row and coordinate units must keep the same optimum.
Tiny positive curvature has a finite minimizer. Zero curvature with a linear gain is unbounded.
The model rejects material negative curvature, even at subnormal or overflowing scales.
A failed start repair returns a status, and the final gap rejects a false optimality claim.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designopt.point.coefficients import ProgramCoefficients
from designopt.point.methods.active_set import (
    ActiveSetOptions,
    _quadratic_optimality_message,
    solve_quadratic_program,
)
from designopt.point.problem import Bounds
from designopt.point.program_models import QuadraticProgram
from designopt.point.results import OptimizationStatus


def test_active_set_quadratic_program_repairs_start_and_finds_optimum() -> None:
    """A non-feasible requested start is repaired before active-set iterations."""

    program = QuadraticProgram(
        quadratic=np.array([[1.0]]),
        linear=np.array([-4.0]),
        constant=4.0,
        bounds=Bounds(np.array([-3.0]), np.array([3.0])),
        inequality_matrix=np.array([[1.0]]),
        inequality_rhs=np.array([1.0]),
    )
    result = solve_quadratic_program(
        program,
        initial_design=np.array([2.5]),
        options=ActiveSetOptions(max_iterations=20),
    )
    assert result.status == OptimizationStatus.OPTIMAL
    assert result.feasible is True
    assert_allclose(result.point, np.array([1.0]), atol=1e-8)
    assert result.objective_value == pytest.approx(1.0, abs=5e-9)


def test_start_repair_keeps_a_free_coordinate_at_its_start_value() -> None:
    """The repair of x1 >= 1 from (0, 5) moves only x1, because x2 is free and unconstrained.

    The repair LP solves for the displacement from the start. A free displacement starts Phase I
    at zero, so the repaired start is (1, 5), which is also the optimum of x1**2 + (x2 - 5)**2.
    """
    program = QuadraticProgram(
        np.eye(2),
        np.array([0.0, -10.0]),
        25.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
        inequality_matrix=np.array([[-1.0, 0.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    result = solve_quadratic_program(program, [0.0, 5.0])
    assert result.preparation_iterations == 1
    assert_allclose(result.initial_point, [1.0, 5.0], rtol=0.0, atol=1e-12)
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [1.0, 5.0], rtol=0.0, atol=1e-10)


def test_overflowing_quadratic_step_returns_a_numerical_failure() -> None:
    """The Newton step of tiny * x**2 - huge * x overflows, so the run keeps its feasible start.

    A nonfinite step is a numerical failure with a status, not an error. The kept start passed
    its own check, so the result stays feasible.
    """
    program = QuadraticProgram(
        np.array([[np.finfo(np.float64).tiny]]),
        np.array([-np.finfo(np.float64).max]),
        0.0,
        Bounds([-np.inf], [np.inf]),
    )
    result = solve_quadratic_program(program, [0.0])
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success
    assert result.feasible is True
    assert result.n_iterations == 0
    assert_allclose(result.point, [0.0], rtol=0.0, atol=0.0)


def test_quadratic_program_start_repaired_onto_a_bound_corner_reaches_the_optimum() -> None:
    """The repaired start lands on the bound corner (1.11, 0.65) within solver roundoff.

    The constraint is active at the optimum. Its Karush-Kuhn-Tucker system
    2*Q*x + c + lambda*a = 0, a.x = 0.2 gives x = (-0.12632167, 0.18206011),
    lambda = 1.02196 > 0, and objective -0.30678673.
    """

    program = QuadraticProgram(
        quadratic=np.array([[2.93, 1.19], [1.19, 3.33]]),
        linear=np.array([1.38, -1.29]),
        constant=0.0,
        bounds=Bounds(np.array([-2.65, -1.0]), np.array([1.11, 0.65])),
        inequality_matrix=np.array([[-1.05, 0.37]]),
        inequality_rhs=np.array([0.2]),
    )
    result = solve_quadratic_program(program, initial_design=np.array([-2.45, 0.37]))
    assert result.status == OptimizationStatus.OPTIMAL
    assert program.bounds.contains(result.initial_point).all()
    assert_allclose(result.point, [-0.12632167, 0.18206011], atol=1e-7)
    assert result.objective_value == pytest.approx(-0.30678673, abs=5e-8)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_quadratic_feasibility_repair_uses_constraint_and_coordinate_units(row_unit: float) -> None:
    """An infeasible wide-coordinate start is repaired independently of affine (linear terms plus a
    constant) row units."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12, 1.0]),
        inequality_matrix=np.array([[row_unit * 1e-12, 0.0]]),
        inequality_rhs=np.array([0.75 * row_unit]),
    )
    result = solve_quadratic_program(program, [9e11, 0.5])
    assert result.success
    assert result.initial_point[0] <= 7.5e11 + 100.0
    np.testing.assert_allclose(result.point, [7.5e11, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-0.75, abs=1e-9)


def test_rank_deficient_equalities_preserve_the_convex_optimum() -> None:
    """Redundant affine equalities preserve the convex quadratic optimum.

    An affine function contains linear terms plus a constant.
    Dependent equality rows describe the same feasible set.
    They must not alter the Karush-Kuhn-Tucker (KKT) solution.
    """
    program = QuadraticProgram(
        np.eye(2),
        np.zeros(2),
        0.0,
        Bounds([-2.0, -2.0], [2.0, 2.0]),
        equality_matrix=np.array([[1.0, 1.0], [2.0, 2.0]]),
        equality_rhs=np.array([1.0, 2.0]),
    )
    result = solve_quadratic_program(program, [1.0, 0.0])
    assert result.success
    np.testing.assert_allclose(result.point, [0.5, 0.5], atol=1e-8)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("equality", [False, True])
def test_qp_row_units_preserve_the_constrained_optimum(scale: float, equality: bool) -> None:
    """The analytic optimum x=0.5 remains fixed when constraint rows change units.

    The gradient at x=0.5 is -1, so its row multiplier times scale must equal 1.
    """
    row = np.array([[scale]])
    rhs = np.array([0.5 * scale])
    program = QuadraticProgram(
        np.array([[1.0]]),
        np.array([-2.0]),
        1.0,
        Bounds([0.0], [2.0]),
        inequality_matrix=None if equality else row,
        inequality_rhs=None if equality else rhs,
        equality_matrix=row if equality else None,
        equality_rhs=rhs if equality else None,
    )
    result = solve_quadratic_program(program, [0.25])
    assert result.success
    np.testing.assert_allclose(result.point, [0.5], atol=1e-9)
    assert result.objective_value == pytest.approx(0.25, abs=1e-9)
    multiplier = result.equality_multipliers[0] if equality else result.inequality_multipliers[0]
    assert scale * multiplier == pytest.approx(1.0, abs=1e-9)


def test_working_equality_fixes_the_tiny_curvature_coordinate() -> None:
    """The equality x = 0 blocks the tiny-curvature direction, and y = 1 minimizes y**2 - 2*y.

    The multiplier 2e-20 balances the remaining slope -2e-20 of the fixed coordinate.
    """
    program = QuadraticProgram(
        np.diag([1e-20, 1.0]),
        np.array([-2e-20, -2.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
        equality_matrix=np.array([[1.0, 0.0]]),
        equality_rhs=np.array([0.0]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    assert_allclose(result.point, [0.0, 1.0], rtol=0.0, atol=1e-10)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)
    assert_allclose(result.equality_multipliers, [2e-20], rtol=1e-9, atol=0.0)


def test_contradictory_quadratic_program_reports_infeasibility() -> None:
    """The row 0 * x <= -1 has no solution, so the result is a structured infeasible outcome.

    Phase I of the repair proves it (its artificial sum stays positive) and keeps that evidence.
    """
    program = QuadraticProgram(
        quadratic=np.array([[1.0]]),
        linear=np.array([0.0]),
        constant=0.0,
        bounds=Bounds([0], [1]),
        inequality_matrix=np.array([[0.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    result = solve_quadratic_program(program, [0.0])
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success
    assert result.feasible is False
    assert result.preparation_result is not None
    assert result.preparation_result.status is OptimizationStatus.INFEASIBLE


def test_start_repair_budget_returns_a_status_with_its_pivot_count() -> None:
    """The clipped start x = -2.5 violates x >= 1, and its repair needs one Phase I pivot.

    A zero repair budget returns the clipped start with MAX_ITERATIONS instead of raising, marks
    it infeasible, and keeps the repair simplex result. The default budget repairs the start,
    reports the pivot separately, and reaches x = 1.
    """
    program = QuadraticProgram(
        np.array([[1.0]]),
        np.array([0.0]),
        0.0,
        Bounds([-3.0], [3.0]),
        inequality_matrix=np.array([[-1.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    stopped = solve_quadratic_program(
        program, [-2.5], options=ActiveSetOptions(feasibility_max_iterations=0)
    )
    assert stopped.status is OptimizationStatus.MAX_ITERATIONS
    assert not stopped.success
    assert "feasibility_max_iterations" in stopped.message
    assert stopped.n_iterations == 0
    assert stopped.preparation_iterations == 0
    assert stopped.feasible is False
    assert stopped.preparation_result is not None
    assert stopped.preparation_result.status is OptimizationStatus.MAX_ITERATIONS
    assert_allclose(stopped.point, [-2.5], rtol=0.0, atol=0.0)
    repaired = solve_quadratic_program(program, [-2.5])
    assert repaired.status is OptimizationStatus.OPTIMAL
    assert repaired.preparation_iterations >= 1
    assert repaired.preparation_result is not None
    assert repaired.preparation_result.n_iterations == repaired.preparation_iterations
    assert_allclose(repaired.point, [1.0], rtol=0.0, atol=1e-9)


def test_qp_certificate_rejects_a_multiplier_on_an_inactive_row() -> None:
    """At x = 0 of min -x on [0, 1], a multiplier 0.5 on the redundant row x <= 1 hides descent.

    It balances half of the gradient, but the row is inactive. The gap -lambda @ r - m adds the
    complementarity term 0.5 and the remaining decrease 0.5, so the gap 1 rejects the claim.
    """
    message = _quadratic_optimality_message(
        np.zeros((1, 1)),
        np.array([-1.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([1.0]),
        np.empty((0, 1)),
        np.empty(0),
        np.array([0.5]),
        np.empty(0),
        1e-10,
    )
    assert message is not None
    assert "gap" in message


def test_rotated_equality_gradient_does_not_create_a_flat_descent_ray() -> None:
    """A large gradient normal to a rotated equality leaves only rounding in its tangent space.

    The objective 1e6 * a @ x is zero on the plane a @ x = 0, so every feasible design is optimal.
    The rounding left by cancelling the normal gradient is not a descent slope, so a solve over
    an infinite box must not report an unbounded ray.
    """
    rng = np.random.default_rng(1)
    for _ in range(5):
        row = rng.normal(size=3)
        program = QuadraticProgram(
            np.zeros((3, 3)),
            1e6 * row,
            0.0,
            Bounds([-np.inf] * 3, [np.inf] * 3),
            equality_matrix=row.reshape(1, -1),
            equality_rhs=np.array([0.0]),
        )
        result = solve_quadratic_program(program, np.zeros(3))
        assert result.status is OptimizationStatus.OPTIMAL
        assert result.objective_value == pytest.approx(0.0, abs=1e-6)


def test_semidefinite_qp_follows_a_null_space_descent_direction() -> None:
    """A linear convex quadratic model reaches the bounding optimum.

    Zero curvature permits linear descent until a real bound becomes active.
    """
    result = solve_quadratic_program(
        QuadraticProgram(np.zeros((1, 1)), np.array([-1.0]), 0.0, Bounds([0.0], [1.0])), [0.5]
    )
    assert result.success
    np.testing.assert_allclose(result.point, [1.0], atol=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)


@pytest.mark.parametrize("first_unit", [1e-12, 1.0, 1e12])
def test_semidefinite_qp_retains_material_null_descent_across_coordinate_units(
    first_unit: float,
) -> None:
    """A tiny null-space slope over a wide box must reach its bounding optimum."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12 / first_unit, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12 * first_unit, 1.0]),
    )
    result = solve_quadratic_program(program, [5e11 * first_unit, 0.5])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, [1e12 * first_unit, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)
    np.testing.assert_allclose(result.history[-1].point, result.point, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_semidefinite_qp_coupled_limit_respects_scaled_constraint_rows(row_unit: float) -> None:
    """A real affine (linear terms plus a constant) restriction blocks the null-space descent at its
    analytic limit.
    """
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12, 1.0]),
        inequality_matrix=np.array([[row_unit * 1e-12, 0.0]]),
        inequality_rhs=np.array([0.75 * row_unit]),
    )
    result = solve_quadratic_program(program, [5e11, 0.5])
    assert result.success
    np.testing.assert_allclose(result.point, [7.5e11, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-0.75, abs=1e-9)


def test_scaled_semidefinite_qp_keeps_retention_and_iteration_budget_independent() -> None:
    """A one-iteration cap cannot turn a partial null-space step into an optimum."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]), np.array([-1e-12, 0.0]), 0.0, Bounds([0.0, -1.0], [1e12, 1.0])
    )
    result = solve_quadratic_program(
        program, [5e11, 0.5], options=ActiveSetOptions(max_iterations=1, save_tableau=False)
    )
    assert result.n_iterations <= 1
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert not result.history
    assert result.objective_value < -0.5


@pytest.mark.parametrize(
    "quadratic,linear,expected,objective",
    [
        (np.diag([0.1, 0.2]), np.array([-0.3, -0.5]), [1.5, 1.25], -0.5375),
        (
            np.array([[2.0, 0.1], [0.1, 1.5]]),
            np.array([-1.0, -2.0]),
            [0.21739130434782608, 0.6521739130434783],
            -0.7608695652173912,
        ),
    ],
)
def test_positive_curvature_certifies_an_unbounded_coordinate_optimum(
    quadratic: FloatArray,
    linear: FloatArray,
    expected: list[float],
    objective: float,
) -> None:
    """Positive curvature bounds the effect of small remaining gradients without requiring finite
    coordinate bounds.
    """
    program = QuadraticProgram(quadratic, linear, 0.0, Bounds([-np.inf, -np.inf], [np.inf, np.inf]))
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, expected, rtol=1e-9, atol=1e-10)
    assert result.objective_value == pytest.approx(objective, abs=1e-9)


@pytest.mark.parametrize(
    "linear,constant,expected,objective",
    [
        ([-1e-20, -1.0], 0.0, [0.5, 0.5], -0.25),
        ([-2e-20, 0.0], 1e-20, [1.0, 0.0], 0.0),
        ([-1e-10, -1.0], 0.0, [5e9, 0.5], -0.5),
    ],
)
def test_anisotropic_positive_curvature_is_never_an_unbounded_ray(
    linear: list[float],
    constant: float,
    expected: list[float],
    objective: float,
) -> None:
    """Strictly positive tiny curvature retains its finite literal minimizer.

    Strictly positive curvature gives a finite stationary point along that direction.
    """
    program = QuadraticProgram(
        np.diag([1e-20, 1.0]),
        np.array(linear),
        constant,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, expected, rtol=1e-9, atol=1e-10)
    assert result.objective_value == pytest.approx(objective, abs=1e-28 if constant else 1e-10)


@pytest.mark.parametrize("unit", [1e-10, 1.0, 1e10])
def test_anisotropic_positive_curvature_preserves_equivalent_coordinate_units(unit: float) -> None:
    """Coordinate-unit changes preserve the same material convex optimum."""
    program = QuadraticProgram(
        np.diag([1e-20 / unit**2, 1.0]),
        np.array([-1e-10 / unit, -1.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, [5e9 * unit, 0.5], rtol=1e-9, atol=1e-10)
    assert result.objective_value == pytest.approx(-0.5, abs=1e-10)


def test_true_flat_curvature_still_exposes_an_unbounded_linear_ray() -> None:
    """A zero eigenvalue keeps its mathematically unbounded tiny linear slope.

    A nonzero linear improvement along zero curvature has no finite unconstrained minimum.
    """
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-20, 0.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success


def test_rank_deficient_positive_curvature_retains_an_unrestricted_optimum() -> None:
    """A flat tangent with no linear gain does not invent an unbounded ray."""
    program = QuadraticProgram(
        np.ones((2, 2)), np.array([-1.0, -1.0]), 0.0, Bounds([-np.inf, -np.inf], [np.inf, np.inf])
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    assert np.sum(result.point) == pytest.approx(0.5, abs=1e-9)
    assert result.objective_value == pytest.approx(-0.25, abs=1e-9)


@pytest.mark.parametrize(
    "quadratic", [np.diag([-1e-20, 1.0]), np.array([[1e20, 1.0], [1.0, 0.99e-20]])]
)
def test_convex_qp_rejects_material_indefiniteness_hidden_by_coefficient_units(
    quadratic: FloatArray,
) -> None:
    """Reject negative curvature even when another coefficient has a much larger magnitude."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(quadratic, np.zeros(2), 0.0, Bounds([0.0, -1.0], [1e12, 1.0]))


def test_convex_qp_rejects_pair_coupling_before_spectral_norm_overflow() -> None:
    """Reject invalid unit-diagonal coupling before spectral-norm overflow changes the tolerance."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[1.0, 1e308, 1e308], [1e308, 1.0, 1e308], [1e308, 1e308, 1.0]]),
            np.zeros(3),
            0.0,
            Bounds([-1.0] * 3, [1.0] * 3),
        )


def test_convex_qp_rejects_a_representable_negative_subnormal_diagonal() -> None:
    """A negative coefficient with a material wide-box effect remains nonconvex."""
    smallest = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.diag([-smallest, 1.0]),
            np.zeros(2),
            0.0,
            Bounds([-1e162, -1.0], [1e162, 1.0]),
        )


@pytest.mark.parametrize("zero_diagonal", [False, True])
def test_convex_qp_rejects_asymmetric_subnormal_negative_curvature(zero_diagonal: bool) -> None:
    """Reject symmetric coupling whose half-coefficient cannot be represented."""
    smallest = np.nextafter(0.0, 1.0)
    block = (
        [[0.0, smallest], [0.0, smallest]]
        if zero_diagonal
        else [[2.0 * smallest, 5.0 * smallest], [0.0, 2.0 * smallest]]
    )
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(np.array(block), np.zeros(2), 0.0, Bounds([-1e162] * 2, [1e162] * 2))


@pytest.mark.parametrize("scale", [np.nextafter(0.0, 1.0), 1e-20])
def test_convex_qp_rejects_an_indefinite_tiny_block_beside_unit_curvature(scale: float) -> None:
    """Reject negative curvature in a tiny block even when another block has unit curvature."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[1.0, 0.0, 0.0], [0.0, scale, 2.0 * scale], [0.0, 2.0 * scale, scale]]),
            np.zeros(3),
            0.0,
            Bounds([-1.0, -1e162, -1e162], [1.0, 1e162, 1e162]),
        )


def test_symmetric_quadratic_model_rejects_an_unrepresentable_subnormal_midpoint() -> None:
    """Reject a symmetric quadratic coefficient that cannot be represented without value loss."""
    smallest = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[2.0 * smallest, smallest], [0.0, 2.0 * smallest]]),
            np.zeros(2),
            0.0,
            Bounds([-1e162] * 2, [1e162] * 2),
        )


def test_quadratic_program_stores_the_symmetric_mean_without_overflow() -> None:
    """The coupling terms 1.6e308 and 8e307 average to 1.2e308, although their sum overflows."""
    program = QuadraticProgram(
        np.array([[1.6e308, 1.6e308], [8e307, 1.6e308]]),
        np.zeros(2),
        0.0,
        Bounds([-1.0, -1.0], [1.0, 1.0]),
    )
    assert np.all(np.isfinite(program.quadratic))
    assert_allclose(
        program.quadratic, [[1.6e308, 1.2e308], [1.2e308, 1.6e308]], rtol=1e-14, atol=0.0
    )


def test_quadratic_program_keeps_a_representable_subnormal_coupling_mean() -> None:
    """The coupling terms 2s and 4s average to 3s, where s is the smallest subnormal number."""
    smallest = np.nextafter(0.0, 1.0)
    program = QuadraticProgram(
        np.array([[4.0 * smallest, 2.0 * smallest], [4.0 * smallest, 4.0 * smallest]]),
        np.zeros(2),
        0.0,
        Bounds([-1.0, -1.0], [1.0, 1.0]),
    )
    assert program.quadratic[0, 0] > 0.0
    assert 2.0 * smallest < program.quadratic[0, 1] < 4.0 * smallest
    assert 2.0 * smallest < program.quadratic[1, 0] < 4.0 * smallest


def test_convex_qp_accepts_exact_subnormal_antisymmetric_cancellation() -> None:
    """Opposite offdiagonal coefficients cancel and retain a valid convex scalar optimum.

    Only the symmetric matrix part contributes to a real scalar quadratic form.
    """
    smallest = np.nextafter(0.0, 1.0)
    program = QuadraticProgram(
        np.array([[0.0, smallest], [-smallest, smallest]]),
        np.array([0.0, -2.0 * smallest]),
        0.0,
        Bounds([-1.0, -1.0], [1.0, 1.0]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    assert result.point[1] == pytest.approx(1.0, abs=1e-9)
    assert result.objective_value < 0.0


def test_native_qp_removes_huge_antisymmetric_terms_from_all_objective_records() -> None:
    """Mathematically cancelling coefficients preserve literal initial/final/batched values.

    Antisymmetric terms cancel mathematically before objective products are formed.
    """
    program = QuadraticProgram(
        np.array([[1.0, 1e308], [-1e308, 1.0]]),
        np.array([-2.0, -2.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    result = solve_quadratic_program(program, [0.25, -0.75])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [1.0, 1.0], atol=1e-9)
    assert result.initial_objective_value == pytest.approx(1.625, abs=1e-9)
    assert result.objective_value == pytest.approx(-2.0, abs=1e-9)
    assert result.history[-1].objective_value == pytest.approx(-2.0, abs=1e-9)
    np.testing.assert_allclose(
        result.problem.objective(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]])),
        [0.0, -2.0, 3.0],
        atol=1e-9,
    )


def test_scipy_adapter_reuses_the_coherent_symmetric_quadratic_model() -> None:
    """Python model evaluation remains consistent when a SciPy adapter consumes it."""
    program = QuadraticProgram(
        np.array([[1.0, 1e308], [-1e308, 1.0]]),
        np.array([-2.0, -2.0]),
        0.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
    )
    native = solve_quadratic_program(program, [0.25, -0.75])
    adapted = scipy_minimize(
        native.problem, options=ScipyMinimizeOptions(gradient=lambda point: 2.0 * point - 2.0)
    )
    assert adapted.success
    np.testing.assert_allclose(adapted.point, [1.0, 1.0], atol=1e-7)
    assert adapted.initial_objective_value == pytest.approx(1.625, abs=1e-9)
    assert adapted.objective_value == pytest.approx(-2.0, abs=1e-9)
    assert adapted.history[-1].objective_value == pytest.approx(-2.0, abs=1e-9)


def test_standard_quadratic_conversion_preserves_the_objective() -> None:
    """The half-quadratic convention converts to the Python model exactly once.

    The conversion accounts for the one-half multiplier in the source quadratic convention.
    """
    from designopt.point.coefficients import ProgramCoefficients

    coefficients = ProgramCoefficients(
        np.array([[2.0]]),
        np.array([-2.0]),
        1.0,
        np.empty((0, 1)),
        np.empty(0),
        np.empty((0, 1)),
        np.empty(0),
    )
    program = QuadraticProgram.from_coefficients(coefficients, Bounds([0.0], [2.0]))
    result = solve_quadratic_program(program, [0.2])
    np.testing.assert_allclose(result.point, [1.0], atol=1e-9)
    assert result.objective_value == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_half_quadratic_conversion_rejects_a_lost_nonzero_coefficient(sign: float) -> None:
    """Reject convention conversion that loses a nonzero quadratic coefficient.

    The one-half convention must preserve represented curvature or report that conversion is
    unavailable.
    """
    coefficients = ProgramCoefficients(
        quadratic=np.diag([sign * np.nextafter(0.0, 1.0), 1.0]),
        linear=np.zeros(2),
        constant=0.0,
        equality=np.empty((0, 2)),
        equality_bound=np.empty(0),
        inequality=np.empty((0, 2)),
        inequality_bound=np.empty(0),
    )
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram.from_coefficients(coefficients, Bounds([-1e162, -1.0], [1e162, 1.0]))
