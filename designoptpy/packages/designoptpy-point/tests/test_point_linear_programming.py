# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check linear program models, backend solutions, and the scalar problem adapter.

Bounded linear programs give known optima, slacks, and infeasible or unbounded outcomes.
Program models own read-only copies of their coefficient arrays.
The adapter keeps the objective and affine feasibility of the coefficient model.

Here, feasible means that the configured optimization constraints are satisfied.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point.methods.linear_program import LPBackendOptions, solve_linear_program
from designoptpy.point.methods.simplex import simplex
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import (
    LinearProgram,
    QuadraticProgram,
    typed_program_to_problem,
)
from designoptpy.point.results import OptimizationStatus


def test_linear_program_honors_constant_bounds_and_inequality() -> None:
    """Check bounded linear programming (LP) results.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The coefficient interface returns the known optimum and slacks.

    For 3 - x - 2*y with x + y <= 2 and nonnegative coordinates, spending the entire
    row allowance on y gives (0, 2) and objective -1.

    Regression: Prevent backend conversion from dropping constants, bounds, or inequalities.
    """

    program = LinearProgram(
        linear=np.array([-1.0, -2.0]),
        constant=3.0,
        bounds=Bounds(np.zeros(2), np.full(2, 2.0)),
        inequality_matrix=np.array([[1.0, 1.0]]),
        inequality_rhs=np.array([2.0]),
    )
    result = solve_linear_program(program)
    assert result.status == OptimizationStatus.OPTIMAL
    assert_allclose(result.point, np.array([0.0, 2.0]), atol=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=5e-8)
    assert np.all(result.slack_values >= -1e-9)


def test_linear_program_reports_infeasible_model() -> None:
    """Contradictory linear constraints map to the common infeasible state.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The lower bound x >= 0 contradicts x <= -1. The adapter must preserve that
    mathematical infeasibility in the common status.

    Regression: Prevent contradictory linear rows from returning successful termination.
    """

    program = LinearProgram(
        linear=np.array([1.0]),
        constant=0.0,
        bounds=Bounds(np.array([0.0]), np.array([1.0])),
        inequality_matrix=np.array([[1.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    result = solve_linear_program(program)
    assert result.status == OptimizationStatus.INFEASIBLE
    assert not result.success


def test_free_unbounded_lp_retains_its_status() -> None:
    """Missing solver candidates use a finite diagnostic anchor.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    HiGHS reports one status for the whole solve, so both simplex phase statuses are
    unavailable (None) rather than derived from that one status.

    Regression: Prevent missing candidates from losing unbounded status or inventing phases.
    """
    result = solve_linear_program(LinearProgram(np.array([1.0]), 0.0, Bounds([-np.inf], [np.inf])))
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success
    assert np.all(np.isfinite(result.point))
    assert result.phase_one_status is None
    assert result.phase_two_status is None


def test_highs_and_simplex_report_slack_in_one_layout() -> None:
    """Both linear program (LP) solvers return slack [b - A @ x, x - lower, upper - x]
    at the same optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimizing 3 - x - 2*y with x + y <= 2, 0 <= x <= 2, and y >= 0 gives (0, 2).
    The slack is 0 for the row, (0, 2) above the lower bounds, and (2, inf) below
    the upper bounds.

    Regression: Prevent backend-dependent slack ordering or signs at the same optimum.
    """
    program = LinearProgram(
        linear=np.array([-1.0, -2.0]),
        constant=3.0,
        bounds=Bounds(np.zeros(2), np.array([2.0, np.inf])),
        inequality_matrix=np.array([[1.0, 1.0]]),
        inequality_rhs=np.array([2.0]),
    )
    highs = solve_linear_program(program)
    dense = simplex(
        program.linear,
        program.constant,
        program.inequality_matrix,
        program.inequality_rhs,
        None,
        None,
        program.bounds.lower,
        program.bounds.upper,
    )
    assert highs.status is dense.status is OptimizationStatus.OPTIMAL
    assert_allclose(highs.slack_values, [0.0, 0.0, 2.0, 2.0, np.inf], atol=1e-9)
    assert_allclose(dense.slack_values, highs.slack_values, atol=1e-9)


def test_highs_and_simplex_accept_the_same_free_coordinates() -> None:
    """Lower bounds of -inf make both coordinates free; both solvers reach (-3, 1).

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimizing x - y with -x <= 3, x <= 2, and y <= 1 gives x = -3 and y = 1. The
    solution lies on the row for x and at the upper bound for y. The simplex writes each
    coordinate as the difference of two nonnegative parts. Its result uses the caller's
    coordinates, with the slack entry x - lower = inf.

    Regression: Prevent free-coordinate conversion from changing solutions or bound slacks.
    """
    program = LinearProgram(
        linear=np.array([1.0, -1.0]),
        constant=0.0,
        bounds=Bounds([-np.inf, -np.inf], [2.0, 1.0]),
        inequality_matrix=np.array([[-1.0, 0.0]]),
        inequality_rhs=np.array([3.0]),
    )
    highs = solve_linear_program(program)
    dense = simplex(
        program.linear,
        program.constant,
        program.inequality_matrix,
        program.inequality_rhs,
        None,
        None,
        program.bounds.lower,
        program.bounds.upper,
    )
    assert highs.status is dense.status is OptimizationStatus.OPTIMAL
    assert_allclose(dense.point, [-3.0, 1.0], atol=1e-9)
    assert dense.objective_value == pytest.approx(-4.0, abs=1e-9)
    assert_allclose(dense.slack_values, [0.0, np.inf, np.inf, 5.0, 0.0], atol=1e-9)
    assert_allclose(dense.slack_values, highs.slack_values, atol=1e-9)


def test_lp_backend_controls_solve_literal_problem() -> None:
    """Scoped HiGHS controls retain a known coefficient optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Minimizing -x on [0, 2] selects the upper endpoint two. Backend controls may
    change the solve path but not this analytic optimum.

    Regression: Prevent explicit HiGHS controls from breaking a bounded coefficient solve.
    """
    program = LinearProgram(linear=np.array([-1.0]), constant=0.0, bounds=Bounds([0], [2]))
    result = solve_linear_program(
        program,
        options=LPBackendOptions(
            method="highs-ds",
            backend_options={"presolve": False, "primal_feasibility_tolerance": 1e-8},
        ),
    )
    np.testing.assert_allclose(result.point, [2.0], atol=1e-8)
    assert result.success


def test_program_coefficients_are_independent_of_caller_mutation() -> None:
    """Coefficient models own read-only copies of every retained numerical array.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The program retains copies because its coefficients define an immutable
    mathematical model. Later caller edits must not change which endpoint minimizes
    that model.

    Regression: Prevent caller mutations from changing retained coefficients or solutions.
    """
    linear = np.array([1.0])
    matrix = np.array([[1.0]])
    program = LinearProgram(
        linear, 0.0, Bounds([0.0], [1.0]), inequality_matrix=matrix, inequality_rhs=np.array([0.5])
    )
    linear[0] = -1.0
    matrix[0, 0] = -1.0
    result = solve_linear_program(program)
    np.testing.assert_allclose(result.point, [0.0], atol=1e-9)
    with pytest.raises(ValueError):
        program.linear[0] = 3.0

    # Both retained constraint coefficients determine this optimum.
    matrix = np.array([[1.0]])
    rhs = np.array([0.5])
    constrained = LinearProgram(
        [-1.0], 0.0, Bounds([0.0], [1.0]), inequality_matrix=matrix, inequality_rhs=rhs
    )
    matrix[0, 0] = 2.0
    rhs[0] = 0.25
    result = solve_linear_program(constrained)
    assert result.success
    np.testing.assert_allclose(result.point, [0.5], atol=1e-9)
    np.testing.assert_allclose(constrained.inequality_matrix, [[1.0]], atol=1e-12)
    np.testing.assert_allclose(constrained.inequality_rhs, [0.5], atol=1e-12)
    with pytest.raises(ValueError):
        constrained.inequality_matrix[0, 0] = 3.0
    with pytest.raises(ValueError):
        constrained.inequality_rhs[0] = 3.0


@pytest.mark.parametrize("quadratic", [False, True])
def test_program_adapter_retains_objective_and_affine_feasibility(quadratic: bool) -> None:
    """Replay sees the same inequality/equality evidence as the coefficient model.

    Parameters
    ----------
    quadratic : bool
        True adds the identity quadratic term; False tests the linear program
        adapter. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Affine feasibility is g <= 0 and h = 0. Quadratic replay adds 0.5*x.T*x while
    preserving the same inequality and equality rows.

    Regression: Prevent program replay from changing objective values or affine feasibility.
    """
    kwargs = dict(
        linear=np.array([-1.0, 0.0]),
        constant=2.0,
        bounds=Bounds([0.0, 0.0], [1.0, 1.0]),
        inequality_matrix=[[1.0, 0.0]],
        inequality_rhs=[0.5],
        equality_matrix=[[0.0, 1.0]],
        equality_rhs=[0.25],
    )
    program = (
        QuadraticProgram(quadratic=np.eye(2), **kwargs) if quadratic else LinearProgram(**kwargs)
    )
    problem = typed_program_to_problem(program)
    points = np.array([[0.5, 0.25], [0.75, 0.25], [0.5, 0.5]])
    np.testing.assert_array_equal(
        problem.evaluate_constraints(points).feasible(), [True, False, False]
    )
    expected = [1.8125, 1.875, 2.0] if quadratic else [1.5, 1.25, 1.5]
    np.testing.assert_allclose(problem.objective(points), expected, atol=1e-12)
