# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check convex quadratic program models and active-set solutions.

Covers Karush-Kuhn-Tucker (KKT) optima, start repair, curvature checks, and certificates.

"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designoptpy.point.coefficients import ProgramCoefficients
from designoptpy.point.methods._quadratic_evidence import _quadratic_optimality_message
from designoptpy.point.methods.active_set import (
    ActiveSetOptions,
    _satisfies_stationarity,
    solve_quadratic_program,
)
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import QuadraticProgram
from designoptpy.point.results import OptimizationStatus


def test_active_set_quadratic_program_repairs_start_and_finds_optimum() -> None:
    """An infeasible start is repaired, and the active-set method reaches the optimum."""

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
    # The unconstrained minimum is x = 2; x <= 1 makes x = 1 optimal with objective 1.
    assert_allclose(result.point, np.array([1.0]), atol=1e-8)
    assert result.objective_value == pytest.approx(1.0, abs=5e-9)


def test_start_repair_keeps_a_free_coordinate_at_its_start_value() -> None:
    """Start repair moves only the violated coordinate and keeps a free one at its start."""
    program = QuadraticProgram(
        np.eye(2),
        np.array([0.0, -10.0]),
        25.0,
        Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
        inequality_matrix=np.array([[-1.0, 0.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    # Repair solves for the displacement from the start. A free displacement starts Phase I
    # at zero, so (0, 5) becomes (1, 5), also the optimum of x1**2 + (x2 - 5)**2.
    result = solve_quadratic_program(program, [0.0, 5.0])
    assert result.preparation_iterations == 1
    assert_allclose(result.initial_point, [1.0, 5.0], rtol=0.0, atol=1e-12)
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [1.0, 5.0], rtol=0.0, atol=1e-10)


def test_overflowing_quadratic_step_returns_a_numerical_failure() -> None:
    """An overflowing Newton step returns NUMERICAL_ERROR and keeps the feasible start."""
    # The Newton step of tiny * x**2 - huge * x overflows.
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
    """A start repaired onto a bound corner still reaches the constrained optimum."""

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
    # The KKT system 2Qx + c + lambda*a = 0, a.x = 0.2 of the active row gives this x,
    # lambda = 1.02196 > 0, and the objective -0.30678673.
    assert_allclose(result.point, [-0.12632167, 0.18206011], atol=1e-7)
    assert result.objective_value == pytest.approx(-0.30678673, abs=5e-8)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_quadratic_feasibility_repair_uses_constraint_and_coordinate_units(row_unit: float) -> None:
    """Start repair from a wide-coordinate start gives the same optimum for every row unit."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]),
        np.array([-1e-12, 0.0]),
        0.0,
        Bounds([0.0, -1.0], [1e12, 1.0]),
        inequality_matrix=np.array([[row_unit * 1e-12, 0.0]]),
        inequality_rhs=np.array([0.75 * row_unit]),
    )
    # Positive row scaling keeps the inequality x <= 7.5e11 and the optimum objective -0.75.
    result = solve_quadratic_program(program, [9e11, 0.5])
    assert result.success
    assert result.initial_point[0] <= 7.5e11 + 100.0
    np.testing.assert_allclose(result.point, [7.5e11, 0.0], rtol=1e-9, atol=1e-12)
    assert result.objective_value == pytest.approx(-0.75, abs=1e-9)


def test_rank_deficient_equalities_preserve_the_convex_optimum() -> None:
    """Redundant equality rows neither change the convex optimum nor cause a singular failure."""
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
    """Constraint row units change neither the optimum x = 0.5 nor the physical multiplier."""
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
    # The gradient at x = 0.5 is -1, so the row multiplier times its scale is 1.
    multiplier = result.equality_multipliers[0] if equality else result.inequality_multipliers[0]
    assert scale * multiplier == pytest.approx(1.0, abs=1e-9)


def test_working_equality_fixes_the_tiny_curvature_coordinate() -> None:
    """The equality x = 0 holds a tiny-curvature coordinate, and y reaches its minimum 1."""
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
    # The multiplier 2e-20 balances the remaining slope -2e-20 of the fixed coordinate.
    assert_allclose(result.equality_multipliers, [2e-20], rtol=1e-9, atol=0.0)


def test_contradictory_quadratic_program_reports_infeasibility() -> None:
    """The impossible row 0 * x <= -1 gives INFEASIBLE with the repair Phase I evidence."""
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


def test_start_repair_does_not_report_a_feasible_model_as_infeasible() -> None:
    """Repair reports NUMERICAL_ERROR, not INFEASIBLE, when Phase I ends at rounding noise."""
    # The exact solution is (2**20, 2**20), but Phase I ends at a rounding-level positive
    # objective, so its infeasibility certificate is uncertain.
    program = QuadraticProgram(
        quadratic=np.eye(2),
        linear=np.zeros(2),
        constant=0.0,
        bounds=Bounds([-np.inf, -np.inf], [np.inf, np.inf]),
        equality_matrix=np.array([[1.0, 2.0], [3.0, 9.0], [4.0, 11.0]]),
        equality_rhs=1048576.0 * np.array([3.0, 12.0, 15.0]),
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.preparation_result is not None
    assert result.preparation_result.status is OptimizationStatus.NUMERICAL_ERROR


def test_start_repair_budget_returns_a_status_with_its_pivot_count() -> None:
    """An exhausted repair budget returns MAX_ITERATIONS with the repair pivot count."""
    program = QuadraticProgram(
        np.array([[1.0]]),
        np.array([0.0]),
        0.0,
        Bounds([-3.0], [3.0]),
        inequality_matrix=np.array([[-1.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    # The clipped start x = -2.5 violates x >= 1, and its repair needs one Phase I pivot.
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
    """The optimality gap rejects a multiplier on an inactive row that hides descent."""
    # At x = 0 of min -x on [0, 1], the multiplier 0.5 on the inactive row x <= 1 balances
    # half the gradient. Complementarity 0.5 plus the remaining decrease 0.5 gives the gap 1.
    message, _ = _quadratic_optimality_message(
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
    """An unresolved slope proves neither a descent ray nor optimality on an unbounded plane."""
    # One rounded coefficient prevents exact cancellation with the equality gradient.
    row = np.array([1.0, 0.5, -0.5])
    linear = 1e6 * row
    linear[1] = np.nextafter(linear[1], np.inf)
    program = QuadraticProgram(
        np.zeros((3, 3)),
        linear,
        0.0,
        Bounds(np.full(3, -np.inf), np.full(3, np.inf)),
        equality_matrix=row.reshape(1, -1),
        equality_rhs=np.array([0.0]),
    )
    result = solve_quadratic_program(program, np.zeros(3))
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.optimality_certificate is not None
    assert result.optimality_certificate.dual_lower_bound is None


@pytest.mark.parametrize("scale, upper", [(2.0**34, (2.0, 2.0)), (2.0**54, (3.5, 3.1))])
def test_large_curvature_cannot_hide_descent_along_the_diagonal(
    scale: float, upper: tuple[float, float]
) -> None:
    """A flat direction keeps its full linear improvement in the reported lower bound."""
    program = QuadraticProgram(
        scale * np.array([[1.0, -1.0], [-1.0, 1.0]]),
        np.array([-1.0, -1.0]),
        0.0,
        Bounds(np.ones(2), np.array(upper)),
        inequality_matrix=np.array([[-1.0, -1.0]]),
        inequality_rhs=np.zeros(1),
    )
    result = solve_quadratic_program(program, np.ones(2))
    # The quadratic vanishes at the last feasible point on the diagonal.
    diagonal_value = -2.0 * min(upper)
    proof = result.optimality_certificate
    assert proof is not None and proof.primal_feasible
    assert proof.dual_lower_bound is not None and proof.dual_lower_bound <= diagonal_value
    assert (
        proof.duality_gap is not None
        and proof.duality_gap >= result.objective_value - diagonal_value
    )
    if result.objective_value > diagonal_value:
        assert not proof.certified and not result.success
        assert result.status is OptimizationStatus.NUMERICAL_ERROR


@pytest.mark.parametrize("scale", [1e-160, 1.0, 1e7, 1e160])
def test_equality_units_preserve_the_gap_on_an_unbounded_box(scale: float) -> None:
    """A rescaled equality can supply missing curvature without squaring its units."""
    # Substituting y = -x gives x**2 + 7*x. The second row is redundant.
    program = QuadraticProgram(
        np.diag([1.0, 0.0]),
        np.array([0.0, -7.0]),
        0.0,
        Bounds(np.full(2, -np.inf), np.full(2, np.inf)),
        equality_matrix=np.array([[scale, scale], [0.0, 0.0]]),
        equality_rhs=np.zeros(2),
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = solve_quadratic_program(program, [-3.5, 3.5])
    assert result.status is OptimizationStatus.OPTIMAL
    proof = result.optimality_certificate
    assert proof is not None and proof.certified
    assert proof.dual_lower_bound == pytest.approx(-12.25)


def test_semidefinite_qp_follows_a_null_space_descent_direction() -> None:
    """Zero curvature with a linear slope descends until a bound becomes active."""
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
    """A tiny null-space slope over a wide box reaches its bound optimum in every unit."""
    # The slope times the coordinate width is 1, so the improvement is material in every unit.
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
    """A scaled constraint row stops null-space descent at its limit x = 7.5e11."""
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
    """A one-iteration cap returns MAX_ITERATIONS for a partial flat step without history."""
    program = QuadraticProgram(
        np.diag([0.0, 1.0]), np.array([-1e-12, 0.0]), 0.0, Bounds([0.0, -1.0], [1e12, 1.0])
    )
    result = solve_quadratic_program(
        program, [5e11, 0.5], options=ActiveSetOptions(max_iterations=1, retain_history=False)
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
    """Positive curvature certifies a finite optimum without finite coordinate bounds."""
    # The expected point solves 2Qx + c = 0; positive definite Q makes it the unique minimum.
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
    """Tiny positive curvature keeps its finite minimizer and is not an unbounded ray."""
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
    """Equivalent coordinate units of an anisotropic convex model give the same optimum."""
    # The first-coordinate unit u scales its linear term by 1/u and its curvature by 1/u**2.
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
    """Zero curvature with a nonzero linear slope returns UNBOUNDED."""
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
    """A flat direction without linear gain gives an optimum, not an unbounded ray."""
    program = QuadraticProgram(
        np.ones((2, 2)), np.array([-1.0, -1.0]), 0.0, Bounds([-np.inf, -np.inf], [np.inf, np.inf])
    )
    result = solve_quadratic_program(program, [0.0, 0.0])
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    # The objective depends only on x + y; completing the square gives x + y = 0.5.
    assert np.sum(result.point) == pytest.approx(0.5, abs=1e-9)
    assert result.objective_value == pytest.approx(-0.25, abs=1e-9)


@pytest.mark.parametrize(
    "quadratic", [np.diag([-1e-20, 1.0]), np.array([[1e20, 1.0], [1.0, 0.99e-20]])]
)
def test_convex_qp_rejects_material_indefiniteness_hidden_by_coefficient_units(
    quadratic: FloatArray,
) -> None:
    """The model rejects negative curvature beside a much larger coefficient."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(quadratic, np.zeros(2), 0.0, Bounds([0.0, -1.0], [1e12, 1.0]))


def test_convex_qp_rejects_pair_coupling_before_spectral_norm_overflow() -> None:
    """The model rejects indefinite coupling whose spectral norm overflows."""
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[1.0, 1e308, 1e308], [1e308, 1.0, 1e308], [1e308, 1e308, 1.0]]),
            np.zeros(3),
            0.0,
            Bounds([-1.0] * 3, [1.0] * 3),
        )


def test_convex_qp_rejects_a_representable_negative_subnormal_diagonal() -> None:
    """The model rejects a negative subnormal diagonal that is material over a wide box."""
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
    """The model rejects subnormal asymmetric coupling with a nonconvex or lossy symmetric part."""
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
    """The model rejects a tiny indefinite block beside a unit-curvature block."""
    # The two-variable block has the eigenvalues 3s and -s for the positive scale s.
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[1.0, 0.0, 0.0], [0.0, scale, 2.0 * scale], [0.0, 2.0 * scale, scale]]),
            np.zeros(3),
            0.0,
            Bounds([-1.0, -1e162, -1e162], [1.0, 1e162, 1e162]),
        )


def test_symmetric_quadratic_model_rejects_an_unrepresentable_subnormal_midpoint() -> None:
    """The model rejects a symmetric coefficient whose subnormal half is not representable."""
    # Half the smallest positive float64 value is not representable.
    smallest = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticProgram(
            np.array([[2.0 * smallest, smallest], [0.0, 2.0 * smallest]]),
            np.zeros(2),
            0.0,
            Bounds([-1e162] * 2, [1e162] * 2),
        )


def test_quadratic_program_stores_the_symmetric_mean_without_overflow() -> None:
    """The symmetric mean of 1.6e308 and 8e307 is 1.2e308, although their sum overflows."""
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
    """The symmetric mean of the subnormal couplings 2s and 4s stays strictly between them."""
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
    """Exactly cancelling subnormal antisymmetric terms keep a valid convex optimum."""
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
    """Huge cancelling antisymmetric terms do not affect stored or batched objective values."""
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
    """The SciPy adapter evaluates the same symmetric model as the native solver."""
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
    """Conversion from the half-quadratic convention applies the factor one-half once."""
    from designoptpy.point.coefficients import ProgramCoefficients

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
    """Half-quadratic conversion rejects a nonzero coefficient that halving would lose."""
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


def test_active_set_stationarity_allows_the_rounding_floor_of_the_largest_scale() -> None:
    """The stationarity test accepts rounding at the largest scale in a coordinate with no terms."""
    hessian = np.diag([1.0, 0.0])
    linear = np.array([1.0, 0.0])
    point = np.array([-1.0, 0.0])
    empty = np.empty((0, 2))
    no_multipliers = np.empty(0)
    gradient = hessian @ point + linear
    # The residual terms |H| @ |x| + |c| are [2, 0]; no constraint rows add terms.
    scale = np.abs(hessian) @ np.abs(point) + np.abs(linear)
    # Coordinate 1 has local scale 0. The rounding floor 8 * 2 * eps * 2 is about 7e-15.
    for correction, expected in ((1e-17, True), (1e-3, False)):
        assert (
            _satisfies_stationarity(
                gradient,
                np.array([0.0, correction]),
                empty,
                no_multipliers,
                np.abs(point),
                scale,
                np.diag(hessian),
                1e-10,
            )
            is expected
        )


@pytest.mark.parametrize(
    "reuse_working_set_svd,cholesky_tangent_step",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_tangent_factorization_options_keep_the_kkt_solution(
    reuse_working_set_svd: bool, cholesky_tangent_step: bool
) -> None:
    """Every tangent-step factorization option returns the analytic optimum and multipliers."""
    program = QuadraticProgram(
        np.eye(4),
        np.array([-6.0, -2.0, 0.0, 0.0]),
        10.0,
        Bounds(np.full(4, -10.0), np.full(4, 10.0)),
        inequality_matrix=np.array([[1.0, 0.0, 0.0, 0.0]]),
        inequality_rhs=np.array([1.0]),
        equality_matrix=np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]]),
        equality_rhs=np.array([1.0, 2.0]),
    )
    options = ActiveSetOptions(
        reuse_working_set_svd=reuse_working_set_svd, cholesky_tangent_step=cholesky_tangent_step
    )
    result = solve_quadratic_program(program, np.zeros(4), options=options)
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    # The optimum of ||x - (3, 1, 0, 0)||**2 has the gradient (-4, 0, 1, 1), so the
    # inequality multiplier is 4.
    np.testing.assert_allclose(result.point, [1.0, 1.0, 0.5, 0.5], atol=1e-12)
    assert result.objective_value == pytest.approx(4.5, abs=1e-12)
    assert result.inequality_multipliers[0] == pytest.approx(4.0, abs=1e-12)
    # In units of the width 20, both equality rows are (0, 0, 1, 1) with minimum-norm
    # multipliers -10; in caller units they are -10 / 20 and -10 / 40.
    np.testing.assert_allclose(result.equality_multipliers, [-0.5, -0.25], atol=1e-12)


def test_cholesky_tangent_step_leaves_flat_and_tiny_curvature_to_the_eigenvalue_path() -> None:
    """The Cholesky option keeps the flat ray, the tiny-curvature optimum, and a flat optimum."""
    options = ActiveSetOptions(cholesky_tangent_step=True)
    free = Bounds([-np.inf, -np.inf], [np.inf, np.inf])
    flat = QuadraticProgram(np.diag([0.0, 1.0]), np.array([-1e-20, 0.0]), 0.0, free)
    assert solve_quadratic_program(flat, [0.0, 0.0], options=options).status is (
        OptimizationStatus.UNBOUNDED
    )
    # The condition number 1e20 fails the Cholesky certificate.
    tiny = QuadraticProgram(np.diag([1e-20, 1.0]), np.array([-1e-20, -1.0]), 0.0, free)
    result = solve_quadratic_program(tiny, [0.0, 0.0], options=options)
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [0.5, 0.5], rtol=1e-9, atol=1e-10)
    # Flat along x - y without slope there; the solver reaches x + y = 0.5.
    semidefinite = QuadraticProgram(np.ones((2, 2)), np.array([-1.0, -1.0]), 0.0, free)
    result = solve_quadratic_program(semidefinite, [0.0, 0.0], options=options)
    assert result.status is OptimizationStatus.OPTIMAL
    assert np.sum(result.point) == pytest.approx(0.5, abs=1e-9)


def _square_program_on_zero_to_four() -> QuadraticProgram:
    """Return the program ``x^2 - 2x`` on [0, 4], whose optimum is -1 at x = 1."""
    return QuadraticProgram(
        quadratic=np.array([[1.0]]),
        linear=np.array([-2.0]),
        constant=0.0,
        bounds=Bounds([0.0], [4.0]),
    )


def test_quadratic_certificate_reports_the_gap_of_accepted_and_rejected_optima() -> None:
    """The final certificate is returned, in caller units, for accepted and rejected optima."""
    program = _square_program_on_zero_to_four()
    accepted = solve_quadratic_program(program, [0.0])
    assert accepted.status is OptimizationStatus.OPTIMAL
    assert_allclose(accepted.point, [1.0], rtol=0.0, atol=1e-12)
    certificate = accepted.optimality_certificate
    assert certificate is not None
    assert certificate.certified and certificate.primal_feasible
    assert certificate.duality_gap is not None and certificate.dual_lower_bound is not None
    assert abs(certificate.duality_gap) <= 1e-12
    assert_allclose(certificate.dual_lower_bound, -1.0, rtol=0.0, atol=1e-12)

    # lagrange_tolerance=1.0 keeps the active lower bound, so the solver claims x = 0.
    # In y = x / 4, the Hessian is 32 and the linear term -8, so rho = -8 and the box
    # support is -8. The curvature bound is -0.5 * 64 / 32 = -1, so m = -1. The gap
    # -m = 1 is the true excess of the objective 0 over the optimum -1.
    rejected = solve_quadratic_program(
        program, [0.0], options=ActiveSetOptions(lagrange_tolerance=1.0)
    )
    assert rejected.status is OptimizationStatus.NUMERICAL_ERROR
    assert_allclose(rejected.point, [0.0], rtol=0.0, atol=1e-12)
    certificate = rejected.optimality_certificate
    assert certificate is not None
    assert not certificate.certified and certificate.primal_feasible
    assert certificate.minimum_change_bound is not None
    assert certificate.duality_gap is not None and certificate.dual_lower_bound is not None
    assert_allclose(certificate.minimum_change_bound, -1.0, rtol=0.0, atol=1e-12)
    assert_allclose(certificate.duality_gap, 1.0, rtol=0.0, atol=1e-12)
    assert_allclose(certificate.dual_lower_bound, -1.0, rtol=0.0, atol=1e-12)


def test_quadratic_iteration_limit_returns_no_certificate() -> None:
    """A run stopped at its iteration limit carries no optimality certificate."""
    # One iteration from x = 4 does not reach a stationary point, so no certificate runs.
    result = solve_quadratic_program(
        _square_program_on_zero_to_four(), [4.0], options=ActiveSetOptions(max_iterations=1)
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.optimality_certificate is None
