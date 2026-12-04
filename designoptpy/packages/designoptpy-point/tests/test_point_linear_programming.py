# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check linear program solutions, slacks, statuses, coefficient ownership, and adapter."""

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
    """Linear programming keeps the constant, the bounds, and the inequality row."""

    program = LinearProgram(
        linear=np.array([-1.0, -2.0]),
        constant=3.0,
        bounds=Bounds(np.zeros(2), np.full(2, 2.0)),
        inequality_matrix=np.array([[1.0, 1.0]]),
        inequality_rhs=np.array([2.0]),
    )
    result = solve_linear_program(program)
    assert result.status == OptimizationStatus.OPTIMAL
    # Spending the row allowance x + y <= 2 on y gives (0, 2) and 3 - 4 = -1.
    assert_allclose(result.point, np.array([0.0, 2.0]), atol=1e-9)
    assert result.objective_value == pytest.approx(-1.0, abs=5e-8)
    assert np.all(result.slack_values >= -1e-9)


def test_linear_program_reports_infeasible_model() -> None:
    """The contradictory bound x >= 0 and row x <= -1 report INFEASIBLE."""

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
    """A free unbounded program reports UNBOUNDED, a finite point, and no phase statuses."""
    result = solve_linear_program(LinearProgram(np.array([1.0]), 0.0, Bounds([-np.inf], [np.inf])))
    assert result.status is OptimizationStatus.UNBOUNDED
    assert not result.success
    assert np.all(np.isfinite(result.point))
    # HiGHS reports one status for the whole solve, so phase statuses are unavailable.
    assert result.phase_one_status is None
    assert result.phase_two_status is None


def test_highs_and_simplex_report_slack_in_one_layout() -> None:
    """HiGHS and the simplex return slack [b - A @ x, x - lower, upper - x] in one layout."""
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
    # The optimum (0, 2) leaves row slack 0, lower slacks (0, 2), upper slacks (2, inf).
    assert_allclose(highs.slack_values, [0.0, 0.0, 2.0, 2.0, np.inf], atol=1e-9)
    assert_allclose(dense.slack_values, highs.slack_values, atol=1e-9)


def test_highs_and_simplex_accept_the_same_free_coordinates() -> None:
    """HiGHS and the simplex reach the same solution and slacks with free coordinates."""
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
    # x - y is minimal on the row -x <= 3 and the bound y <= 1.
    # The simplex splits each free coordinate into two nonnegative parts.
    assert_allclose(dense.point, [-3.0, 1.0], atol=1e-9)
    assert dense.objective_value == pytest.approx(-4.0, abs=1e-9)
    assert_allclose(dense.slack_values, [0.0, np.inf, np.inf, 5.0, 0.0], atol=1e-9)
    assert_allclose(dense.slack_values, highs.slack_values, atol=1e-9)


def test_lp_backend_controls_solve_literal_problem() -> None:
    """Explicit HiGHS controls keep the optimum 2 of -x on [0, 2]."""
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
    """Programs keep read-only copies of their coefficients, independent of caller mutation."""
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
    """The problem adapter keeps the objective and the affine feasibility of the program."""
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
    # The quadratic program adds 0.5 * x.T @ x to the linear values.
    expected = [1.8125, 1.875, 2.0] if quadratic else [1.5, 1.25, 1.5]
    np.testing.assert_allclose(problem.objective(points), expected, atol=1e-12)
