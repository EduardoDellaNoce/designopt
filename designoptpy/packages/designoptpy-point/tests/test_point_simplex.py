# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check dense simplex optima, infeasibility, unboundedness, and pivot budgets.

One-variable bounds give analytic endpoints. Duplicate columns determine only the optimal sum.
Equivalent row and coordinate units must keep the same analytic optimum.
These cases examine results without constraining internal bases or pivot order. One case checks
the documented entering column of each pivot rule through its one-pivot partial result.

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
    """A negative cost selects x = rhs/a under a*x <= rhs and x >= 0, for every row
    scale.

    Parameters
    ----------
    coefficient : float
        Positive inequality coefficient a; pytest varies its scale from 1e-12 to
        1e12. Cases: ``1e-12``, ``1.0``, ``1000000000000.0``.
    rhs : float
        Positive inequality right-hand side b, equal to 1 or 1e12 in the selected
        case. Cases: ``1.0``, ``1000000000000.0``.
    cost : float
        Linear objective coefficients; their signs select the tested box endpoint.
        Cases: ``-1.0``, ``-2.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Equivalent row scalings keep the limiting constraint and the dual optimum.

    Regression: Prevent row scaling from discarding the active inequality endpoint.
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
    """Positive nonbasic costs cannot be confused with basic slack columns.

    Parameters
    ----------
    cost : list[float]
        Linear objective coefficients; their signs select the tested box endpoint.
        Cases: ``[1.0]``, ``[1.0, -1.0]``.
    lower : list[float]
        Coordinate lower bounds. Outward negative infinity denotes an absent lower
        face. Cases: ``[0.0]``, ``[2.0]``, ``[0.0, 0.0]``.
    upper : list[float]
        Coordinate upper bounds. Outward positive infinity denotes an absent upper
        face. Cases: ``[1.0]``, ``[4.0]``, ``[1.0, 2.0]``.
    expected : list[float]
        Expected output for the selected case, computed from the literal fixture or
        analytic contract. Cases: ``[0.0]``, ``[2.0]``, ``[0.0, 2.0]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A separable linear objective reaches the lower endpoint for positive cost and
    the upper endpoint for negative cost. Slack columns represent constraints, not
    design coordinates.

    Regression: Prevent basic slack columns from being returned as design coordinates.
    """
    result = simplex(cost, 0.0, None, None, None, None, lower, upper)
    assert result.success
    np.testing.assert_allclose(result.point, expected, atol=1e-9)
    assert result.objective_value == pytest.approx(np.dot(cost, expected), abs=1e-9)


def test_duplicate_columns_return_an_optimal_feasible_sum() -> None:
    """Identical columns give objective minus one for any nonnegative solution whose
    sum is one.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The feasible sum lies in [0, 1]. Minimizing its negative forces sum one, but
    identical columns do not determine a unique coordinate split.

    Regression: Prevent duplicate columns from producing a nonoptimal or infeasible sum.
    """
    result = simplex([-1.0, -1.0], 0.0, [[1.0, 1.0]], [1.0], None, None, [0.0, 0.0], None)
    assert result.success
    assert result.status is OptimizationStatus.OPTIMAL
    assert np.all(result.point >= -1e-10)
    np.testing.assert_allclose(np.sum(result.point), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(result.objective_value, -1.0, rtol=1e-10, atol=1e-10)


def test_dense_simplex_returns_an_optimal_feasible_design() -> None:
    """The simplex result satisfies the analytic objective and primal constraints.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constraints bound x + y by one, so minimizing -x - y gives objective -1.
    Every retained pivot must still have a finite primal design.

    Regression: Prevent optimal status without the correct objective and feasible recorded designs.
    """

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
    """A tied degenerate pivot remains feasible and cannot worsen the objective.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A degenerate pivot can have zero ratio and no immediate objective decrease. It
    remains valid when primal feasibility and nonincreasing objective are preserved.

    Regression: Prevent zero-ratio pivots from breaking feasibility or increasing the objective.
    """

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
    """Dependent equalities retain a feasible real basis after Phase I cleanup.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The equality rows both impose x + y = 1. Minimizing x with nonnegative
    coordinates gives (0, 1); the dependent artificial row contributes no new
    restriction.

    Regression: Prevent dependent artificial rows from corrupting the real feasible basis.
    """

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
    """Redundant artificial rows can be cleaned up and preserve a real optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both equality rows impose the same sum one. Every nonnegative feasible split
    therefore has objective -1, regardless of the basis used.

    Regression: Prevent redundant equalities from losing the feasible optimal sum.
    """
    result = simplex(
        [-1.0, -1.0], 0.0, None, None, [[1.0, 1.0], [2.0, 2.0]], [1.0, 2.0], [0.0, 0.0], None
    )
    assert result.success
    assert np.all(result.point >= -1e-9)
    assert np.sum(result.point) == pytest.approx(1.0, abs=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-9)


def test_contradictory_bound_and_inequality_report_infeasibility() -> None:
    """The constraints x>=0 and x<=-1 cannot both hold.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Nonnegativity and x <= -1 have an empty intersection. No objective value can
    turn that model into a successful solve.

    Regression: Prevent contradictory lower bounds and inequalities from reporting success.
    """
    result = simplex([1.0], 0.0, [[1.0]], [-1.0], None, None, [0.0], None)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success


def test_dense_simplex_reports_infeasible_and_unbounded_models() -> None:
    """Phase-I infeasibility and missing leaving rows have distinct states.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The equality -x = 1 contradicts x >= 0. Without an upper restriction, minimizing
    -x on x >= 0 instead has an improving unbounded ray.

    Regression: Prevent infeasibility and unboundedness from sharing an incorrect termination state.
    """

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
    """An improving reduced cost requires a pivot or an unbounded result.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Any strictly negative slope on an unrestricted positive coordinate gives
    unbounded improvement, even when its magnitude is tiny beside another
    coefficient.

    Regression: Prevent a tiny improving reduced cost from hiding an unbounded direction.
    """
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
    """A large worsening cost cannot suppress a separate bounded improving direction.

    Parameters
    ----------
    linear : list[float]
        Linear cost vector for the selected scaled or coupled program. Cases:
        ``[-1.0, 1000000000000.0]``, ``[1000000000000.0, -1.0]``.
    expected_point : list[float]
        Analytic optimal or one-pivot partial design for the selected program.
        Cases: ``[1.0, 0.0]``, ``[0.0, 1.0]``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The coordinate with cost -1 should reach one; the coordinate with cost 1e12
    should stay zero. A worsening coefficient cannot cancel an independent improving
    direction.

    Regression: Prevent a large worsening coefficient from masking an independent unit improvement.
    """
    result = simplex(linear, 0.0, None, None, None, None, [0.0, 0.0], [1.0, 1.0])
    assert result.success and result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, expected_point, rtol=0.0, atol=1e-10)
    assert result.objective_value == pytest.approx(-1.0, abs=1e-10)
    assert result.history[-1].objective_value == pytest.approx(-1.0, abs=1e-10)


@pytest.mark.parametrize("first_unit", [1e-12, 1.0, 1e12])
def test_simplex_wide_box_costs_account_for_full_coordinate_movement(first_unit: float) -> None:
    """A small slope over a wide variable range contributes one full objective unit.

    Parameters
    ----------
    first_unit : float
        Positive coordinate-unit multiplier: 1e-12, 1, or 1e12. Cases: ``1e-12``,
        ``1.0``, ``1000000000000.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first full coordinate motion contributes -1 despite its small slope. The
    second contributes another -1, giving the unit-invariant optimum -2.

    Regression: Prevent small slopes over wide bounds from being discarded as immaterial.
    """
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
    """Equivalent units preserve a unique hand-computed coupled two-variable optimum.

    Parameters
    ----------
    row_unit : float
        Positive constraint-row multiplier: 1e-12, 1, or 1e12. Cases: ``1e-12``,
        ``1.0``, ``1000000000000.0``.
    coordinate_units : tuple[float, float]
        Two positive coordinate-unit multipliers used to represent the same feasible
        program. Cases: ``(1.0, 1.0)``, ``(1e-12, 1000000000000.0)``,
        ``(1000000000000.0, 1e-12)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    In caller-independent units, filling the first coordinate uses one of the 1.5
    available row units. The remaining half goes to the second coordinate, giving
    cost -2.5.

    Regression: Prevent equivalent row or coordinate units from changing the coupled optimum.
    """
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
    """A small slope over a range that only an inequality limits still reaches its
    vertex.

    Parameters
    ----------
    row_unit : float
        Positive constraint-row multiplier: 1e-12, 1, or 1e12. Cases: ``1e-12``,
        ``1.0``, ``1000000000000.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The coordinate has no finite bound width, so its scale is one. The attainable-
    gain rule keeps its small reduced cost material: the cost times the row-limited
    step is one objective unit.

    Regression: Prevent inequality-limited wide ranges from hiding material objective improvement.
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
    """min x on [-1e308, 1e308] is optimal at the lower bound, although upper - lower
    overflows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The coordinate scale is max(|lower|, |upper|), and the solver scales before it
    shifts, so the tableau keeps the finite range [0, 2].

    Scaling before shifting keeps the transformed interval [0, 2] finite even when
    direct width subtraction overflows. The positive cost selects the finite lower
    endpoint.

    Regression: Prevent overflowing bound subtraction from rejecting finite endpoint optima.
    """
    result = simplex([1.0], 0.0, None, None, None, None, [-1e308], [1e308])
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.success
    assert result.feasible is True
    assert result.point[0] == pytest.approx(-1e308, rel=1e-12)


def test_simplex_reports_primal_feasibility_after_phase_two() -> None:
    """Phase II ends report the primal check; a Phase I stop leaves feasibility
    unavailable.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Phase two has a primal candidate to check even after a budget or unboundedness
    stop. A phase-one infeasibility stop has not established a feasible real
    candidate.

    Regression: Prevent phase-one stops from inventing a final primal feasibility verdict.
    """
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
    """The final primal check scales every allowance by the bound width.

    Parameters
    ----------
    candidate : float
        One-variable final design in caller coordinates.
    upper : float
        Finite upper bound; the lower bound is zero, so the coordinate scale is ``upper``.
    row : bool
        True adds the inequality row ``x <= 0``.
    tolerance : float
        Positive relative tolerance of the check.
    feasible : bool
        Expected verdict of the final primal check.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The bound width is ``s``. A bound allowance is ``t * (s + |bound| + |x|)``. A row
    allowance is ``t * (|b| + |A| @ (|x| + s))``. On [0, 1] with t = 1e-6, the row
    ``x <= 0`` allows about 1e-6, so x = 5e-7 passes. On [0, 1e9] with t = 1e-9, the lower bound
    allows about 1, so x = -0.1 passes and x = -2 fails. The solver also checks a finite upper
    bound as the row ``x <= u``; both checks allow 3e-6 at x = 1 + 2.5e-6 on [0, 1].

    Regression: Prevent the final simplex check from using an allowance that ignores the
    coordinate scale.
    """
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
    """One pivot on min -x1 - 2*x2 over [0, 1]**2 shows which column each rule enters.

    Parameters
    ----------
    pivot_rule : Literal['dantzig', 'bland']
        Entering-column policy: Dantzig chooses the largest improvement; Bland
        chooses the lowest improving index. Cases: ``'dantzig'``, ``'bland'``.
    expected_point : list[float]
        Analytic optimal or one-pivot partial design for the selected program.
        Cases: ``[0.0, 1.0]``, ``[1.0, 0.0]``.
    expected_objective : float
        Analytic objective value after the single permitted pivot. Cases: ``-2.0``,
        ``-1.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The Dantzig rule enters the largest reduced cost (x2). The Bland rule enters the
    lowest-index improving column (x1). Both stop at the pivot budget with x still
    improvable.

    Regression: Prevent the selected pivot rule from entering the wrong improving coordinate.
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
    """A zero budget leaves the feasible start unresolved when the objective can
    improve.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The start is feasible, but its negative reduced cost still admits improvement.
    Zero permitted pivots therefore cannot certify optimality.

    Regression: Prevent a zero pivot budget from certifying an improvable starting design.
    """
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
    """A feasibility pivot cannot grant phase II a second independent budget.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The feasibility phase may spend the only pivot satisfying x + y = 1.
    Optimization must use the remaining shared budget, which is then zero.

    Regression: Prevent phase two from receiving a fresh budget after feasibility pivots.
    """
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
    """A zero artificial basic variable still needs a budgeted cleanup pivot.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Removing a zero artificial basic variable still requires a pivot. One pivot
    cannot both clean that basis and optimize the remaining free cost direction.

    Regression: Prevent artificial-variable cleanup pivots from bypassing the shared work cap.
    """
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
    """Record retention controls keep every result field and limit only the pivot records.

    Parameters
    ----------
    max_iterations : int
        Shared pivot budget. The cleanup pivot spends a budget of one, so Phase II stops with
        MAX_ITERATIONS; two pivots solve the program; 100 leaves the budget unused.
    lower : list[float]
        Lower bounds. A -inf lower bound selects the split solve of a free coordinate.
    retain_tableau : bool
        Tableau switch of the controlled run.
    history_limit : int | None
        Newest-record cap of the controlled run.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The program is the cleanup program of the previous test: its equality row leaves a zero
    artificial basic variable, so the run needs Phase I, a cleanup pivot, and Phase II. The
    pivot count and the budget decide the status, so every control must count the same pivots.
    ``history_limit=1`` keeps the newest record, whose absolute number is the pivot count.
    ``retain_tableau=False`` keeps one record per pivot without its tableau.

    Regression: a retention control changes the pivots, the pivot count, or the result, or the
    cap keeps the wrong records.
    """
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
    """A non-Boolean tableau switch or a negative or Boolean record cap raises at construction.

    Parameters
    ----------
    retain_tableau : int | bool
        Tableau switch; the integer 1 is invalid.
    history_limit : int | bool | None
        Record cap; -1 and True are invalid.
    error : type[Exception]
        Expected exception: TypeError for a value of the wrong kind, ValueError for a value
        outside the domain.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A Boolean is not a count, and an integer is not a switch, so both have the wrong kind.

    Regression: a non-Boolean or negative control is accepted silently.
    """
    with pytest.raises(error):
        SimplexOptions(
            retain_tableau=retain_tableau,  # type: ignore[arg-type]
            history_limit=history_limit,
        )


def test_simplex_scaled_coordinates_keep_one_total_pivot_budget() -> None:
    """Coordinate conditioning grants no extra work after a bounded first pivot.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each of the two coordinate improvements contributes one cost unit. Conditioning
    changes their units but cannot supply the second pivot under a one-pivot cap.

    Regression: Prevent coordinate scaling from granting additional pivots beyond the caller cap.
    """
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
    """A positive Phase I objective made of cancellation noise is not a proof of infeasibility.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first input has the exact solution [2^20, 2^20], and its multipliers only cancel to
    rounding level. The second input moves the third right-hand side by one, which is truly
    infeasible, so the check must not reject every large model.

    Regression: Prevent a false INFEASIBLE from a certificate that holds only in rounded rows.
    """
    rows = [[1.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    free_lower = [-np.inf, -np.inf]
    free_upper = [np.inf, np.inf]
    uncertain = simplex(
        [0.0, 0.0], 0.0, None, None, rows, [2097152.0, 3145728.0, 5242880.0], free_lower, free_upper
    )
    assert uncertain.status is OptimizationStatus.NUMERICAL_ERROR
    proven = simplex(
        [0.0, 0.0], 0.0, None, None, rows, [2097152.0, 3145728.0, 5242881.0], free_lower, free_upper
    )
    assert proven.status is OptimizationStatus.INFEASIBLE


@pytest.mark.parametrize("fixed", [[1e16, -1e16, 1.0], [1.0, 1e16, -1e16]])
def test_lower_bound_shift_keeps_small_products_when_large_products_cancel(
    fixed: list[float],
) -> None:
    """Fixed coordinates meet x1 + x2 + x3 = 1 exactly, in every coordinate order.

    Parameters
    ----------
    fixed : list[float]
        Value of each fixed coordinate, in one order.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Sequential addition gives 1 + 1e16 - 1e16 = 0, so the shifted right-hand side becomes 1 instead
    of the exact zero.

    Regression: Prevent a false INFEASIBLE from a shift product lost to sequential arithmetic.
    """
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
    """Rows with a small coefficient remainder admit a distant point, so no contradiction exists.

    Parameters
    ----------
    first_column_sign : float
        Sign of the first column. -1 turns the free problem into its mirror with ``x >= 0``.
    lower : list[float]
        Lower bounds of the two coordinates.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The point ``[-2^52, 2^52]`` (or its mirror ``[2^52, 2^52]``) satisfies both equations exactly.
    The Phase I point cannot bound a coordinate without a bound in the descending direction.

    Regression: Prevent a false INFEASIBLE from a coefficient remainder inside its error bound.
    """
    rows = [
        [first_column_sign * 8.0, 8.0 + 2.0**-49],
        [first_column_sign * 5.0, 5.0 + 2.0**-50],
    ]
    result = simplex([0.0, 0.0], 0.0, None, None, rows, [8.0, 4.0], lower, [np.inf, np.inf])
    assert result.status is OptimizationStatus.NUMERICAL_ERROR


def test_real_rows_keep_their_infeasibility_proof_on_nonnegative_coordinates() -> None:
    """General real rows on ``x >= 0`` still prove infeasibility, although their multipliers round.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both coordinates end Phase I basic, so their coefficients only cancel to rounding level. The
    coefficient margin gives them a sign that points to the finite lower bound.

    Regression: Prevent the exact-sign rule from refusing every certificate on real rows.
    """
    rows = [[0.1, 0.7], [0.3, 0.9], [0.4, 1.6]]
    result = simplex([0.0, 0.0], 0.0, None, None, rows, [1.0, 2.0, 5.0], [0.0, 0.0], None)
    assert result.status is OptimizationStatus.INFEASIBLE


def test_unbounded_status_needs_its_check_on_the_supplied_model() -> None:
    """A ray with a zero slope is refused, and a true ray from a rounded origin is accepted.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first objective equals ``-(2 * A[0] + A[1]) / 3``, so its minimum is zero on ``A @ x <= 0``.
    The second problem has a free descent along x2, and ``3 * x1 = 1`` has only a rounded origin.

    Regression: Prevent a false UNBOUNDED from a missing leaving row, and a refusal of a true ray.
    """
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
    """Rounding above the absolute tolerance on large right-hand sides does not stop the run.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The rows have the exact solution ``[2^24, 2^19]``. The final relative checks qualify the point.

    Regression: Prevent an absolute artificial-value limit from refusing a correct answer.
    """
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
    """A coefficient below the float64 range cannot disappear from a contradiction proof.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    ``2^-1000 * x = 2^-500`` with ``x = 2^500`` is feasible. No public input reaches these values,
    because Phase I scales its rows, so the test calls the verifier directly.

    Regression: Prevent a false contradiction when a product and its size estimate underflow.
    """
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
    """Fixed coordinates near the float64 limit keep the small term of their shift sum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Splitting ``1e308`` overflows, so only that product correction is unavailable. The sum
    correction still holds the term 1 of ``1 + 1e308 - 1e308``.

    Regression: Prevent a split overflow from discarding a valid sum correction.
    """
    fixed = [1.0, 1e308, -1e308]
    result = simplex([0.0, 0.0, 0.0], 0.0, None, None, [[1.0, 1.0, 1.0]], [1.0], fixed, fixed)
    assert result.status is OptimizationStatus.OPTIMAL


def test_ray_check_refuses_a_rounding_level_row_slope() -> None:
    """Independent free equalities force ``x = 0``, so no ray can pass on them.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A ray goes to any distance, so a rounding-level slope on ``x1 + (1 + 2^-52) * x2 = 0`` grows
    without limit.

    Regression: Prevent a false UNBOUNDED from a direction whose row slope lies within rounding.
    """
    free = [-np.inf, -np.inf]
    rows = [[1.0, 1.0 + 2.0**-52], [1.0, 1.0]]
    result = simplex([-1.0, 0.0], 0.0, None, None, rows, [0.0, 0.0], free, [np.inf, np.inf])
    assert result.status is not OptimizationStatus.UNBOUNDED


def test_ray_check_refuses_an_overflowing_row_sum() -> None:
    """An origin row sum beyond the float64 range cannot pass with an infinite error bound.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The origin ``[1.5e308, -5e307]`` has the residual ``1e308`` on ``x1 + x2 = 0``. No public input
    reaches this origin, because the solver computes it, so the test also calls the check directly.
    The direction ``[1, -1]`` has an exact zero slope, so only the origin can fail.

    Regression: Prevent a false UNBOUNDED when an infinite error bound accepts any residual.
    """
    free = [-np.inf, -np.inf]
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
