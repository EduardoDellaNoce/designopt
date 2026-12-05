# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check dense simplex optima, infeasibility, unboundedness, and pivot budgets.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point.methods.simplex import (
    SimplexIteration,
    SimplexOptions,
    _CallerModel,
    _simplex_coordinate_scale,
    _simplex_feasibility_message,
    _unbounded_claim_failure,
    _verified_contradiction,
    simplex,
)
from designoptpy.point.problem import Bounds
from designoptpy.point.results import OptimizationStatus


@pytest.mark.parametrize(
    ("coefficient", "rhs", "cost"),
    [
        (1e-12, 1.0, -1.0),
        (1e-12, 1.0, -2.0),
        (1.0, 1e12, -1.0),
        (1.0, 1e12, -2.0),
        (1.0, 1.0, -1.0),
        (1e12, 1.0, -1.0),
    ],
)
def test_scaled_inequality_returns_the_analytic_endpoint(
    coefficient: float, rhs: float, cost: float
) -> None:
    """A negative cost selects x = rhs / a under a * x <= rhs and x >= 0, for every row scale."""
    result = simplex([cost], 0.0, [[coefficient]], [rhs], None, None, [0.0], None)
    endpoint = rhs / coefficient
    assert result.success
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [endpoint], rtol=1e-10, atol=0.0)
    assert result.objective_value == pytest.approx(cost * endpoint, rel=1e-10, abs=0.0)
    assert result.point[0] >= 0.0
    assert coefficient * result.point[0] <= rhs * (1.0 + 1e-10)


@pytest.mark.parametrize(
    "cost,lower,upper,expected",
    [
        ([1.0], [0.0], [1.0], [0.0]),
        ([1.0], [2.0], [4.0], [2.0]),
        ([1.0, -1.0], [0.0, 0.0], [1.0, 2.0], [0.0, 2.0]),
    ],
)
def test_simplex_recovers_the_optimal_basic_design(
    cost: list[float], lower: list[float], upper: list[float], expected: list[float]
) -> None:
    """Separable bound-only programs return the design coordinates, not slack columns."""
    result = simplex(cost, 0.0, None, None, None, None, lower, upper)
    assert result.success
    np.testing.assert_allclose(result.point, expected, atol=1e-9)
    assert result.objective_value == pytest.approx(np.dot(cost, expected), abs=1e-9)


def test_duplicate_columns_return_an_optimal_feasible_sum() -> None:
    """Duplicate columns return a nonnegative optimum with sum one and objective -1."""
    result = simplex([-1.0, -1.0], 0.0, [[1.0, 1.0]], [1.0], None, None, [0.0, 0.0], None)
    assert result.success
    assert result.status is OptimizationStatus.OPTIMAL
    assert np.all(result.point >= -1e-10)
    np.testing.assert_allclose(np.sum(result.point), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(result.objective_value, -1.0, rtol=1e-10, atol=1e-10)


def test_dense_simplex_returns_an_optimal_feasible_design() -> None:
    """The dense simplex returns the analytic optimum -1 and finite pivot records."""

    result = simplex(
        np.array([-1.0, -1.0]),
        0.0,
        np.array([[1.0, 1.0], [1.0, 0.0]]),
        np.array([1.0, 1.0]),
        None,
        None,
        np.zeros(2),
        None,
    )
    assert result.status == OptimizationStatus.OPTIMAL
    assert result.objective_value == pytest.approx(-1.0, abs=5e-9)
    assert np.all(result.point >= -1e-9)
    assert float(np.sum(result.point)) <= (1.0 + 1e-9)
    assert result.history
    for iteration in result.history:
        assert isinstance(iteration, SimplexIteration)
        assert np.all(np.isfinite(iteration.point))


def test_dense_simplex_accepts_degenerate_zero_ratio_pivots() -> None:
    """Degenerate zero-ratio pivots keep feasibility and never increase the objective."""

    result = simplex(
        np.array([-1.0, -1.0]),
        0.0,
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([1.0, 1.0, 1.0]),
        None,
        None,
        np.zeros(2),
        None,
        options=SimplexOptions(max_iterations=10),
    )
    assert result.status == OptimizationStatus.OPTIMAL
    assert np.all(result.point >= -1e-9)
    assert np.all(result.point <= 1.0 + 1e-9)
    assert float(np.sum(result.point)) <= (1.0 + 1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=5e-10)
    assert np.all(np.diff(result.objective_history) <= 1e-9)

    limited = simplex(
        np.array([-1.0, -1.0]),
        0.0,
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([1.0, 1.0, 1.0]),
        None,
        None,
        np.zeros(2),
        None,
        options=SimplexOptions(max_iterations=1),
    )
    assert limited.status in (OptimizationStatus.MAX_ITERATIONS, OptimizationStatus.OPTIMAL)
    assert limited.n_iterations <= 1


def test_dense_simplex_uses_phase_one_and_removes_dependent_artificials() -> None:
    """Phase I removes dependent artificial rows and keeps the feasible optimum (0, 1)."""

    result = simplex(
        np.array([1.0, 0.0]),
        0.0,
        None,
        None,
        np.array([[1.0, 1.0], [2.0, 2.0]]),
        np.array([1.0, 2.0]),
        np.zeros(2),
        np.full(2, 2.0),
        options=SimplexOptions(max_iterations=30),
    )
    assert result.status == OptimizationStatus.OPTIMAL
    assert result.phase_one_status == OptimizationStatus.OPTIMAL
    assert result.phase_two_status == OptimizationStatus.OPTIMAL
    assert_allclose(result.point, np.array([0.0, 1.0]), atol=1e-10)
    assert 1 in [item.phase for item in result.history]


def test_simplex_removes_dependent_equalities_without_losing_primal_feasibility() -> None:
    """Redundant equalities keep the feasible optimal sum one."""
    result = simplex(
        [-1.0, -1.0], 0.0, None, None, [[1.0, 1.0], [2.0, 2.0]], [1.0, 2.0], [0.0, 0.0], None
    )
    assert result.success
    assert np.all(result.point >= -1e-9)
    assert np.sum(result.point) == pytest.approx(1.0, abs=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)


def test_contradictory_bound_and_inequality_report_infeasibility() -> None:
    """A contradictory lower bound and inequality report INFEASIBLE without success."""
    result = simplex([1.0], 0.0, [[1.0]], [-1.0], None, None, [0.0], None)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success


def test_dense_simplex_reports_infeasible_and_unbounded_models() -> None:
    """Phase I infeasibility and an unbounded improving ray report distinct statuses."""

    infeasible = simplex(
        np.array([1.0]),
        0.0,
        None,
        None,
        np.array([[-1.0]]),
        np.array([1.0]),
        np.array([0.0]),
        None,
    )
    unbounded = simplex(
        np.array([-1.0]),
        0.0,
        None,
        None,
        None,
        None,
        np.array([0.0]),
        None,
        options=SimplexOptions(max_iterations=10),
    )
    assert infeasible.status == OptimizationStatus.INFEASIBLE
    assert not infeasible.success
    assert infeasible.phase_two_status is None
    assert unbounded.status == OptimizationStatus.UNBOUNDED
    assert not unbounded.success
    assert unbounded.n_iterations >= 0
    assert unbounded.n_iterations <= 10
    assert np.all(np.isfinite(unbounded.point))
    assert unbounded.problem.bounds.contains(unbounded.point)[0]
    assert np.isposinf(unbounded.problem.bounds.upper[0])


def test_simplex_does_not_discard_a_small_unbounded_improving_direction() -> None:
    """A tiny improving reduced cost on an unbounded coordinate gives UNBOUNDED."""
    result = simplex([-1e-20, -1.0], 0.0, None, None, None, None, [0.0, 0.0], [np.inf, 1.0])
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success


def test_simplex_keeps_an_unblocked_column_material_under_a_subnormal_objective() -> None:
    """An unblocked improving column stays material when the gain tolerance overflows."""
    # The direction [1, 1] lowers the objective without a limit, so no optimum exists.
    result = simplex(
        [-1e-309, 1e-309 - 5e-324],
        0.0,
        [[1.0, -1.0]],
        [1.0],
        None,
        None,
        [0.0, 0.0],
        [np.inf, np.inf],
    )
    assert result.status is not OptimizationStatus.OPTIMAL


def test_simplex_certificate_pivot_budget_end_reaches_the_final_check() -> None:
    """A budget that ends after a certificate pivot lets the final check decide the status."""
    result = simplex(
        [-7.5e-11, -7.5e-11, 1.0],
        0.0,
        [[1e-5, -1.0, 0.0]],
        [1e-5],
        None,
        None,
        [0.0] * 3,
        [1.0] * 3,
        options=SimplexOptions(max_iterations=1),
    )
    assert result.status is OptimizationStatus.NUMERICAL_ERROR


@pytest.mark.parametrize(
    ("linear", "expected_point"),
    [([-1.0, 1e12], [1.0, 0.0]), ([1e12, -1.0], [0.0, 1.0])],
)
def test_simplex_large_worsening_cost_does_not_hide_a_unit_improvement(
    linear: list[float], expected_point: list[float]
) -> None:
    """A large worsening cost does not hide an independent unit improvement."""
    result = simplex(linear, 0.0, None, None, None, None, [0.0, 0.0], [1.0, 1.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, expected_point, rtol=0.0, atol=1e-10)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)
    assert result.history[-1].objective_value == pytest.approx(-1.0, abs=1e-10)


@pytest.mark.parametrize("first_unit", [1e-12, 1.0, 1e12])
def test_simplex_wide_box_costs_account_for_full_coordinate_movement(first_unit: float) -> None:
    """A small slope over a wide box contributes its full objective unit."""
    # Each full coordinate motion contributes -1, so the optimum is -2 for every unit.
    result = simplex(
        [-1e-12 / first_unit, -1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0, 0.0],
        [1e12 * first_unit, 1.0],
    )
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [1e12 * first_unit, 1.0], rtol=1e-10, atol=0.0)
    assert result.objective_value == pytest.approx(-2.0, abs=1e-10)
    assert result.history[-1].objective_value == pytest.approx(-2.0, abs=1e-10)
    np.testing.assert_allclose(result.history[-1].point, result.point, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("coordinate_units", [(1.0, 1.0), (1e-12, 1e12), (1e12, 1e-12)])
def test_simplex_coupled_optimum_is_invariant_under_row_and_coordinate_units(
    row_unit: float, coordinate_units: tuple[float, float]
) -> None:
    """Equivalent row and coordinate units keep the hand-computed coupled optimum."""
    first_unit, second_unit = coordinate_units
    # The first coordinate uses one of the 1.5 row units. The remaining half goes to the
    # second coordinate, so the cost is -2 - 0.5 = -2.5.
    result = simplex(
        [-2e-12 / first_unit, -1.0 / second_unit],
        0.0,
        [[row_unit * 1e-12 / first_unit, row_unit / second_unit]],
        [1.5 * row_unit],
        None,
        None,
        [0.0, 0.0],
        [1e12 * first_unit, second_unit],
    )
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(
        result.point, [1e12 * first_unit, 0.5 * second_unit], rtol=1e-9, atol=0.0
    )
    assert result.objective_value == pytest.approx(-2.5, abs=1e-9)


@pytest.mark.parametrize("row_unit", [1e-12, 1.0, 1e12])
def test_simplex_constraint_implied_wide_ranges_preserve_material_costs(row_unit: float) -> None:
    """A small slope over a range that only an inequality limits still reaches its vertex."""
    # Without a finite bound width the coordinate scale is one. The cost times the
    # row-limited step is one objective unit, so the reduced cost stays material.
    result = simplex(
        [-1e-12, -1.0],
        0.0,
        [[row_unit * 1e-12, 0.0], [0.0, row_unit]],
        [row_unit, row_unit],
        None,
        None,
        [0.0, 0.0],
        None,
    )
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [1e12, 1.0], rtol=1e-9, atol=0.0)
    assert result.objective_value == pytest.approx(-2.0, abs=1e-9)


def test_simplex_solves_finite_bounds_whose_width_overflows() -> None:
    """min x on [-1e308, 1e308] is optimal at the lower bound, though the width overflows."""
    # Scaling before shifting keeps the tableau range [0, 2] finite.
    result = simplex([1.0], 0.0, None, None, None, None, [-1e308], [1e308])
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.success
    assert result.feasible is True
    assert result.point[0] == pytest.approx(-1e308, rel=1e-12)


def test_simplex_reports_primal_feasibility_after_phase_two() -> None:
    """Phase II ends report the primal check, and a Phase I stop leaves feasibility None."""
    optimal = simplex([-1.0], 0.0, None, None, None, None, [0.0], [2.0])
    budget = simplex(
        [-1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0],
        [2.0],
        options=SimplexOptions(max_iterations=0),
    )
    unbounded = simplex([-1.0], 0.0, None, None, None, None, [0.0], None)
    infeasible = simplex([1.0], 0.0, [[1.0]], [-1.0], None, None, [0.0], None)
    assert optimal.feasible is True
    assert budget.status is OptimizationStatus.MAX_ITERATIONS and budget.feasible is True
    assert unbounded.status is OptimizationStatus.UNBOUNDED and unbounded.feasible is True
    assert infeasible.status is OptimizationStatus.INFEASIBLE and infeasible.feasible is None


@pytest.mark.parametrize(
    ("candidate", "upper", "row", "tolerance", "feasible"),
    [
        (5e-7, 1.0, True, 1e-6, True),
        (-0.1, 1e9, False, 1e-9, True),
        (-2.0, 1e9, False, 1e-9, False),
        (1.0 + 2.5e-6, 1.0, False, 1e-6, True),
    ],
    ids=["row-near-zero", "wide-lower-bound", "wide-lower-violation", "upper-bound-as-row"],
)
def test_final_feasibility_allowance_uses_the_coordinate_scale(
    candidate: float, upper: float, row: bool, tolerance: float, feasible: bool
) -> None:
    """The final primal check scales every allowance by the coordinate bound width."""
    # With bound width s, a bound allows t * (s + |bound| + |x|) and a row allows
    # t * (|b| + |A| @ (|x| + s)). On [0, 1] with t = 1e-6, the row x <= 0 allows about
    # 1e-6. On [0, 1e9] with t = 1e-9, the lower bound allows about 1.
    bounds = Bounds(np.array([0.0]), np.array([upper]))
    # The solver appends each finite upper bound as one inequality row.
    inequalities = np.vstack(([[1.0]] if row else np.zeros((0, 1)), [[1.0]]))
    rhs = np.array(([0.0] if row else []) + [upper])
    message = _simplex_feasibility_message(
        np.array([candidate]),
        inequalities,
        rhs,
        np.zeros((0, 1)),
        np.zeros(0),
        bounds,
        _simplex_coordinate_scale(bounds),
        tolerance,
    )
    assert (message is None) is feasible


@pytest.mark.parametrize(
    ("pivot_rule", "expected_point", "expected_objective"),
    [("dantzig", [0.0, 1.0], -2.0), ("bland", [1.0, 0.0], -1.0)],
)
def test_pivot_rule_selects_the_documented_entering_column(
    pivot_rule: Literal["dantzig", "bland"],
    expected_point: list[float],
    expected_objective: float,
) -> None:
    """One pivot on min -x1 - 2*x2 over [0, 1]**2 shows which column each rule enters."""
    # Dantzig enters the largest reduced cost (x2); Bland enters the lowest index (x1).
    result = simplex(
        [-1.0, -2.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0, 0.0],
        [1.0, 1.0],
        options=SimplexOptions(max_iterations=1, pivot_rule=pivot_rule),
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert_allclose(result.point, expected_point, rtol=0.0, atol=1e-12)
    assert result.objective_value == pytest.approx(expected_objective, abs=1e-12)


def test_zero_pivot_budget_reports_an_incomplete_feasible_start() -> None:
    """A zero pivot budget does not certify an improvable feasible start."""
    # The start x = 0 is feasible, but its negative reduced cost admits improvement.
    result = simplex(
        [-1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0],
        [2.0],
        options=SimplexOptions(max_iterations=0),
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert result.n_iterations == 0
    assert 0.0 <= result.point[0] <= 2.0


def test_simplex_shares_one_budget_between_feasibility_and_optimization() -> None:
    """Phase I and Phase II share one pivot budget."""
    # Phase I may spend the only pivot to satisfy x + y = 1, which leaves Phase II none.
    result = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[1.0, 1.0]],
        [1.0],
        [0.0, 0.0],
        None,
        options=SimplexOptions(max_iterations=1),
    )
    assert result.n_iterations <= 1
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert np.sum(result.point) == pytest.approx(1.0, abs=1e-9)


def test_simplex_artificial_cleanup_consumes_the_remaining_pivot_budget() -> None:
    """An artificial-variable cleanup pivot consumes the shared pivot budget."""
    # One pivot cannot both remove the zero artificial and optimize the free cost direction.
    limited = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[-1.0, 0.0]],
        [0.0],
        [0.0, 0.0],
        [np.inf, 1.0],
        options=SimplexOptions(max_iterations=1),
    )
    solved = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[-1.0, 0.0]],
        [0.0],
        [0.0, 0.0],
        [np.inf, 1.0],
        options=SimplexOptions(max_iterations=2),
    )
    assert limited.n_iterations <= 1
    assert limited.status is OptimizationStatus.MAX_ITERATIONS
    assert not limited.success
    assert solved.success
    np.testing.assert_allclose(solved.point, [0.0, 1.0], atol=1e-9)


@pytest.mark.parametrize("max_iterations", [1, 2, 100])
@pytest.mark.parametrize("lower", [[0.0, 0.0], [-np.inf, 0.0]], ids=["shifted", "free"])
@pytest.mark.parametrize(
    ("retain_tableau", "history_limit"),
    [(False, None), (True, 0), (True, 1)],
    ids=["no-tableau", "limit-0", "limit-1"],
)
def test_simplex_retention_controls_keep_the_result_and_the_pivot_count(
    max_iterations: int, lower: list[float], retain_tableau: bool, history_limit: int | None
) -> None:
    """Record retention controls keep every result field and limit only the pivot records."""
    # The cleanup program of the previous test needs Phase I, a cleanup pivot, and Phase II.
    # A budget of one stops Phase II; two pivots solve it; 100 leaves budget unused.
    arguments = ([0.0, -1.0], 0.0, None, None, [[-1.0, 0.0]], [0.0], lower, [np.inf, 1.0])
    default = simplex(*arguments, options=SimplexOptions(max_iterations=max_iterations))
    controlled = simplex(
        *arguments,
        options=SimplexOptions(
            max_iterations=max_iterations,
            retain_tableau=retain_tableau,
            history_limit=history_limit,
        ),
    )
    assert len(default.history) == default.n_iterations
    assert controlled.n_iterations == default.n_iterations
    assert controlled.status is default.status
    assert controlled.phase_one_status is default.phase_one_status
    assert controlled.phase_two_status is default.phase_two_status
    np.testing.assert_array_equal(controlled.point, default.point)
    assert controlled.objective_value == default.objective_value
    if history_limit == 0:
        assert controlled.history == ()
    elif history_limit == 1:
        # history_limit=1 keeps the newest record, whose absolute number is the pivot count.
        assert len(controlled.history) == min(1, default.n_iterations)
        if default.n_iterations > 0:
            assert controlled.history[0].iteration == default.n_iterations
    else:
        assert len(controlled.history) == default.n_iterations
        assert all(
            isinstance(record, SimplexIteration) and record.tableau is None
            for record in controlled.history
        )


@pytest.mark.parametrize(
    ("retain_tableau", "history_limit", "error"),
    [(1, None, TypeError), (True, -1, ValueError), (True, True, TypeError)],
    ids=["integer-tableau-switch", "negative-limit", "boolean-limit"],
)
def test_simplex_rejects_invalid_retention_controls(
    retain_tableau: int | bool, history_limit: int | bool | None, error: type[Exception]
) -> None:
    """A non-Boolean tableau switch or a negative or Boolean record cap raises."""
    # A Boolean is not a count, and an integer is not a switch.
    with pytest.raises(error):
        SimplexOptions(
            retain_tableau=retain_tableau,  # type: ignore[arg-type]
            history_limit=history_limit,
        )


def test_simplex_scaled_coordinates_keep_one_total_pivot_budget() -> None:
    """Coordinate scaling grants no extra pivot beyond the one-pivot budget."""
    result = simplex(
        [-1e-12, -1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0, 0.0],
        [1e12, 1.0],
        options=SimplexOptions(max_iterations=1),
    )
    assert result.n_iterations <= 1
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)


def test_infeasible_status_needs_a_certificate_that_holds_on_the_supplied_rows() -> None:
    """A positive Phase I objective made of cancellation noise does not prove infeasibility."""
    rows = [[1.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    free_lower = [-np.inf, -np.inf]
    free_upper = [np.inf, np.inf]
    # The exact solution is [2^20, 2^20]; certificate multipliers cancel only to rounding.
    uncertain = simplex(
        [0.0, 0.0], 0.0, None, None, rows, [2097152.0, 3145728.0, 5242880.0], free_lower, free_upper
    )
    assert uncertain.status is OptimizationStatus.NUMERICAL_ERROR
    # Moving the third right-hand side by one makes the rows truly infeasible.
    proven = simplex(
        [0.0, 0.0], 0.0, None, None, rows, [2097152.0, 3145728.0, 5242881.0], free_lower, free_upper
    )
    assert proven.status is OptimizationStatus.INFEASIBLE


@pytest.mark.parametrize("fixed", [[1e16, -1e16, 1.0], [1.0, 1e16, -1e16]])
def test_lower_bound_shift_keeps_small_products_when_large_products_cancel(
    fixed: list[float],
) -> None:
    """Fixed coordinates meet x1 + x2 + x3 = 1 exactly, in every coordinate order."""
    # Sequential addition gives 1 + 1e16 - 1e16 = 0 and would shift the right-hand side.
    result = simplex([0.0, 0.0, 0.0], 0.0, None, None, [[1.0, 1.0, 1.0]], [1.0], fixed, fixed)
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, fixed, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("first_column_sign", "lower"),
    [(1.0, [-np.inf, -np.inf]), (-1.0, [0.0, 0.0])],
)
def test_distant_feasible_point_is_not_reported_infeasible(
    first_column_sign: float, lower: list[float]
) -> None:
    """Rows with a small coefficient remainder admit a distant point, so no contradiction."""
    # [-2^52, 2^52] (or its mirror [2^52, 2^52]) satisfies both rows exactly.
    rows = [
        [first_column_sign * 8.0, 8.0 + 2.0**-49],
        [first_column_sign * 5.0, 5.0 + 2.0**-50],
    ]
    result = simplex([0.0, 0.0], 0.0, None, None, rows, [8.0, 4.0], lower, [np.inf, np.inf])
    assert result.status is OptimizationStatus.NUMERICAL_ERROR


def test_real_rows_keep_their_infeasibility_proof_on_nonnegative_coordinates() -> None:
    """Real rows on ``x >= 0`` still prove infeasibility, although their multipliers round."""
    # Both coordinates end Phase I basic. The coefficient margin gives the residue a sign
    # that points to the finite lower bound.
    rows = [[0.1, 0.7], [0.3, 0.9], [0.4, 1.6]]
    result = simplex([0.0, 0.0], 0.0, None, None, rows, [1.0, 2.0, 5.0], [0.0, 0.0], None)
    assert result.status is OptimizationStatus.INFEASIBLE


def test_unbounded_status_needs_its_check_on_the_supplied_model() -> None:
    """A ray with a zero slope is refused, and a true ray from a rounded origin is accepted."""
    # The objective equals -(2 * A[0] + A[1]) / 3, so its minimum on A @ x <= 0 is zero.
    cone = simplex(
        [2.0, -1.0, 1.0],
        0.0,
        [[-2.0, 0.0, 1.0], [-2.0, 3.0, -5.0]],
        [0.0, 0.0],
        None,
        None,
        [0.0, 0.0, 0.0],
        None,
    )
    assert cone.status is OptimizationStatus.NUMERICAL_ERROR
    # Free descent along x2; 3 * x1 = 1 has only a rounded origin.
    rounded_origin = simplex(
        [0.0, -1.0],
        0.0,
        None,
        None,
        [[3.0, 0.0]],
        [1.0],
        [-np.inf, -np.inf],
        [np.inf, np.inf],
    )
    assert rounded_origin.status is OptimizationStatus.UNBOUNDED


def test_large_right_sides_reach_the_exact_solution_after_cleanup() -> None:
    """Rounding above the absolute tolerance on large right-hand sides does not stop the run."""
    # The rows have the exact solution [2^24, 2^19].
    result = simplex(
        [0.0, 0.0],
        0.0,
        None,
        None,
        [[-4.0, 5.0], [5.0, 2.0], [4.0, 5.0]],
        [-64487424.0, 84934656.0, 69730304.0],
        [-np.inf, -np.inf],
        [np.inf, np.inf],
    )
    assert result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, [2.0**24, 2.0**19], rtol=1e-12)


def test_contradiction_rejects_a_coefficient_that_underflows() -> None:
    """A coefficient below the float64 range cannot disappear from a contradiction proof."""
    # 2^-1000 * x = 2^-500 holds at x = 2^500. Phase I scales its rows, so no public input
    # reaches these values, and the test calls the verifier directly.
    model = _CallerModel(
        np.zeros(1),
        np.zeros((0, 1)),
        np.empty(0),
        np.array([[2.0**-1000]]),
        np.array([2.0**-500]),
        Bounds([2.0**500], [2.0**500]),
        np.eye(1),
    )
    contradiction, _ = _verified_contradiction(np.empty(0), np.array([-(2.0**-75)]), model)
    assert contradiction is None


def test_split_overflow_keeps_the_valid_sum_correction() -> None:
    """Fixed coordinates near the float64 limit keep the small term of their shift sum."""
    fixed = [1.0, 1e308, -1e308]
    # Splitting 1e308 overflows, but the sum correction keeps the 1 of 1 + 1e308 - 1e308.
    result = simplex([0.0, 0.0, 0.0], 0.0, None, None, [[1.0, 1.0, 1.0]], [1.0], fixed, fixed)
    assert result.status is OptimizationStatus.OPTIMAL


def test_ray_check_refuses_a_rounding_level_row_slope() -> None:
    """Independent free equalities force ``x = 0``, so a rounding-level slope is no ray."""
    free = [-np.inf, -np.inf]
    # A ray goes to any distance, so a rounding-level row slope grows without limit.
    rows = [[1.0, 1.0 + 2.0**-52], [1.0, 1.0]]
    result = simplex([-1.0, 0.0], 0.0, None, None, rows, [0.0, 0.0], free, [np.inf, np.inf])
    assert result.status is not OptimizationStatus.UNBOUNDED


def test_ray_check_refuses_an_overflowing_row_sum() -> None:
    """An origin row sum beyond the float64 range cannot pass with an infinite error bound."""
    free = [-np.inf, -np.inf]
    # The solver computes the origin, so no public input reaches [1.5e308, -5e307]. The
    # direction [1, -1] has an exact zero slope, so only the origin residual 1e308 can fail.
    model = _CallerModel(
        np.array([-1.0, 0.0]),
        np.zeros((0, 2)),
        np.empty(0),
        np.array([[1.0, 1.0]]),
        np.zeros(1),
        Bounds(free, [np.inf, np.inf]),
        np.eye(2),
    )
    failure = _unbounded_claim_failure(np.array([1.5e308, -5e307]), np.array([1.0, -1.0]), model)
    assert failure is not None
    rows = [[1e308, 1e308], [1e308, float(np.nextafter(1e308, np.inf))]]
    result = simplex([-1.0, 0.0], 0.0, None, None, rows, [0.0, 0.0], free, [np.inf, np.inf])
    assert result.status is not OptimizationStatus.UNBOUNDED


def test_failed_cleanup_pivot_returns_numerical_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A nonfinite artificial-basis cleanup pivot gives NUMERICAL_ERROR, not an exception."""
    import designoptpy.point.methods.simplex as simplex_module

    def failing_pivot(tableau: np.ndarray, leaving: int, entering: int) -> np.ndarray:
        """Fail as a pivot that produces a nonfinite tableau."""
        raise FloatingPointError("injected nonfinite pivot")

    # Minimize x with x >= 0 and -x = 0: Phase I ends at once, and cleanup must pivot x in.
    monkeypatch.setattr(simplex_module, "_pivot_tableau", failing_pivot)
    result = simplex([1.0], 0.0, None, None, [[-1.0]], [0.0], [0.0], None)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.message == "injected nonfinite pivot"


def test_upper_bound_error_names_the_accepted_values() -> None:
    """A negative-infinite upper bound fails with a message that names the accepted values."""
    with pytest.raises(ValueError, match="only finite values or positive infinity"):
        simplex([1.0], 0.0, None, None, None, None, [0.0], [-np.inf])
