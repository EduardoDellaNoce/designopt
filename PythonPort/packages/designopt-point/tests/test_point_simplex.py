"""Check dense simplex optima, infeasibility, unboundedness, and pivot budgets.

One-variable bounds give analytic endpoints. Duplicate columns determine only the optimal sum.
Equivalent row and coordinate units must keep the same analytic optimum.
These cases examine results without constraining internal bases or pivot order. One case checks
the documented entering column of each pivot rule through its one-pivot partial result.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.point.methods.simplex import SimplexIteration, SimplexOptions, simplex
from designopt.point.results import OptimizationStatus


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
    """A negative cost selects x = rhs/a under a*x <= rhs and x >= 0, for every row scale.

    Equivalent row scalings keep the limiting constraint and the dual optimum.
    """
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
    """Positive nonbasic costs cannot be confused with basic slack columns."""
    result = simplex(cost, 0.0, None, None, None, None, lower, upper)
    assert result.success
    np.testing.assert_allclose(result.point, expected, atol=1e-9)
    assert result.objective_value == pytest.approx(np.dot(cost, expected), abs=1e-9)


def test_duplicate_columns_return_an_optimal_feasible_sum() -> None:
    """Identical columns give objective minus one for any nonnegative solution whose sum is one."""
    result = simplex([-1.0, -1.0], 0.0, [[1.0, 1.0]], [1.0], None, None, [0.0, 0.0], None)
    assert result.success
    assert result.status is OptimizationStatus.OPTIMAL
    assert np.all(result.point >= -1e-10)
    np.testing.assert_allclose(np.sum(result.point), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(result.objective_value, -1.0, rtol=1e-10, atol=1e-10)


def test_dense_simplex_returns_an_optimal_feasible_design() -> None:
    """The simplex result satisfies the analytic objective and primal constraints."""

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
    """A tied degenerate pivot remains feasible and cannot worsen the objective."""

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
    """Dependent equalities retain a feasible real basis after Phase I cleanup."""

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
    """Redundant artificial rows can be cleaned up and preserve a real optimum."""
    result = simplex(
        [-1.0, -1.0], 0.0, None, None, [[1.0, 1.0], [2.0, 2.0]], [1.0, 2.0], [0.0, 0.0], None
    )
    assert result.success
    assert np.all(result.point >= -1e-9)
    assert np.sum(result.point) == pytest.approx(1.0, abs=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)


def test_contradictory_bound_and_inequality_report_infeasibility() -> None:
    """The constraints x>=0 and x<=-1 cannot both hold."""
    result = simplex([1.0], 0.0, [[1.0]], [-1.0], None, None, [0.0], None)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success


def test_dense_simplex_reports_infeasible_and_unbounded_models() -> None:
    """Phase-I infeasibility and missing leaving rows have distinct states."""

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
    """An improving reduced cost requires a pivot or an unbounded result."""
    result = simplex([-1e-20, -1.0], 0.0, None, None, None, None, [0.0, 0.0], [np.inf, 1.0])
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success


@pytest.mark.parametrize(
    ("linear", "expected_point"),
    [([-1.0, 1e12], [1.0, 0.0]), ([1e12, -1.0], [0.0, 1.0])],
)
def test_simplex_large_worsening_cost_does_not_hide_a_unit_improvement(
    linear: list[float], expected_point: list[float]
) -> None:
    """A large worsening cost cannot suppress a separate bounded improving direction."""
    result = simplex(linear, 0.0, None, None, None, None, [0.0, 0.0], [1.0, 1.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, expected_point, rtol=0.0, atol=1e-10)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)
    assert result.history[-1].objective_value == pytest.approx(-1.0, abs=1e-10)


@pytest.mark.parametrize("first_unit", [1e-12, 1.0, 1e12])
def test_simplex_wide_box_costs_account_for_full_coordinate_movement(first_unit: float) -> None:
    """A small slope over a wide variable range contributes one full objective unit."""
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
    """Equivalent units preserve a unique hand-computed coupled two-variable optimum."""
    first_unit, second_unit = coordinate_units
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
    """A small slope over a range that only an inequality limits still reaches its vertex.

    The coordinate has no finite bound width, so its scale is one. The attainable-gain rule keeps
    its small reduced cost material: the cost times the row-limited step is one objective unit.
    """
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
    """min x on [-1e308, 1e308] is optimal at the lower bound, although upper - lower overflows.

    The coordinate scale is max(|lower|, |upper|), and the solver scales before it shifts, so the
    tableau keeps the finite range [0, 2].
    """
    result = simplex([1.0], 0.0, None, None, None, None, [-1e308], [1e308])
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.success
    assert result.feasible is True
    assert result.point[0] == pytest.approx(-1e308, rel=1e-12)


def test_simplex_reports_primal_feasibility_after_phase_two() -> None:
    """Phase II ends report the primal check; a Phase I stop leaves feasibility unavailable."""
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
    ("pivot_rule", "expected_point", "expected_objective"),
    [("dantzig", [0.0, 1.0], -2.0), ("bland", [1.0, 0.0], -1.0)],
)
def test_pivot_rule_selects_the_documented_entering_column(
    pivot_rule: Literal["dantzig", "bland"],
    expected_point: list[float],
    expected_objective: float,
) -> None:
    """One pivot on min -x1 - 2*x2 over [0, 1]**2 shows which column each rule enters.

    The Dantzig rule enters the largest reduced cost (x2). The Bland rule enters the
    lowest-index improving column (x1). Both stop at the pivot budget with x still improvable.
    """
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
    """A zero budget leaves the feasible start unresolved when the objective can improve."""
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
    """A feasibility pivot cannot grant phase II a second independent budget."""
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
    """A zero artificial basic variable still needs a budgeted cleanup pivot."""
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


def test_simplex_scaled_coordinates_keep_one_total_pivot_budget() -> None:
    """Coordinate conditioning grants no extra work after a bounded first pivot."""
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
