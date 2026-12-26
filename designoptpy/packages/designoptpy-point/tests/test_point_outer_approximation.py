# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check outer approximation bounds, feasibility searches and callback accounting."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
)
from designoptpy.point.benchmarks import mixed_integer_nonlinear
from designoptpy.point.methods.outer_approximation import (
    OuterApproximationIteration,
    OuterApproximationOptions,
    outer_approximation,
)
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("solver", ["sqp", "interior-point"])
def test_master_closes_the_quarter_disk_gap(solver: Literal["sqp", "interior-point"]) -> None:
    """The master must keep integrality and reach the reference nonlinear design."""
    reference = mixed_integer_nonlinear()
    options = OuterApproximationOptions(assume_convex=True, local_solver=solver)
    result = outer_approximation(
        reference.problem,
        options=options,
        gradient_function=lambda scalar, x: -np.ones(2),
        jacobian_function=lambda problem, x: (2 * x[None, :], np.empty((0, 2))),
    )
    assert result.status is OptimizationStatus.OPTIMAL and result.success
    np.testing.assert_allclose(result.point, reference.design, atol=1e-6)
    assert result.objective_value == pytest.approx(reference.value)
    assert result.lower_bound is not None and result.lower_bound <= reference.value
    assert result.absolute_gap is not None and 0 <= result.absolute_gap <= options.absolute_gap
    assert result.relative_gap == pytest.approx(result.absolute_gap / abs(result.objective_value))
    assert result.counts.subproblems == len(result.local_runs) + result.n_iterations
    for run in result.local_runs:
        problem = run.result.problem
        assert problem.bounds.lower[0] == problem.bounds.upper[0] == run.start[0]
        assert problem.objective is reference.problem.objective
        assert problem.constraints is reference.problem.constraints


@pytest.mark.parametrize("missing", ["convexity", "gradient", "jacobian"])
def test_unchecked_master_gives_only_local_evidence(missing: str) -> None:
    """An estimated zero gap must never become a global certificate."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [0],
        [0],
        [3],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] ** 2 - 9),
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=missing != "convexity"),
        gradient_function=None if missing == "gradient" else lambda scalar, x: -np.ones(1),
        jacobian_function=None
        if missing == "jacobian"
        else lambda problem, x: (2 * x[None, :], np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.CONVERGED and result.objective_value == -3
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    assert result.heuristic_gap == pytest.approx(0)
    assert result.lower_bound is result.absolute_gap is result.relative_gap is None


@pytest.mark.parametrize(
    ("assume", "tolerance", "expected"),
    [
        (True, 0.0, OptimizationStatus.INFEASIBLE),
        (False, 0.0, OptimizationStatus.STALLED),
        (True, 0.5, OptimizationStatus.OPTIMAL),
    ],
)
def test_feasibility_search_keeps_the_equality_tolerance(
    assume: bool, tolerance: float, expected: OptimizationStatus
) -> None:
    """The empty exact equality admits two assignments with a half-unit allowance."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [0],
        [3],
        integer_variables=[0],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 1.5, tolerance=tolerance),
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=assume),
        gradient_function=lambda scalar, x: np.ones(1),
        jacobian_function=lambda problem, x: (np.empty((0, 1)), np.ones((1, 1))),
    )
    assert result.status is expected
    recovery = result.local_runs[result.feasibility_runs[0]].result
    assert recovery.objective_value == (1.5 - tolerance) ** 2
    assert recovery.merit_function(recovery.point)[0] == recovery.objective_value
    if tolerance:
        assert result.feasible and result.objective_value == result.lower_bound == 1
    else:
        assert not result.feasible and result.lower_bound is None


@pytest.mark.parametrize("solver", ["sqp", "interior-point"])
def test_large_finite_violation_reaches_the_master(
    solver: Literal["sqp", "interior-point"],
) -> None:
    """Squaring a large excess must not prevent a checked infeasibility result."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [0],
        [0],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: np.full(len(x), 1e155), tolerance=0),
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=True, local_solver=solver),
        gradient_function=lambda scalar, x: np.ones(1),
        jacobian_function=lambda problem, x: (np.zeros((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.INFEASIBLE and result.feasible is False
    recovery = result.local_runs[result.feasibility_runs[0]].result
    assert 0 < recovery.objective_value < np.inf
    assert recovery.merit_function(recovery.point)[0] == recovery.objective_value


def test_recovery_probe_overflow_keeps_the_attempt() -> None:
    """An overflowing squared excess must preserve the work of both local solves."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)),
        [0, 0],
        [0, -1],
        [0, 1],
        integer_variables=[0],
        constraints=NonlinearConstraints(
            inequality=lambda x: 1 + 1e200 * x[:, 1] ** 2, tolerance=0
        ),
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=True),
        gradient_function=lambda scalar, x: np.zeros(2),
        jacobian_function=lambda problem, x: (np.array([[0, 2e200 * x[1]]]), np.empty((0, 2))),
    )
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.counts.subproblems == len(result.local_runs) == 2
    assert result.feasibility_runs == (1,)
    recovery = result.local_runs[1].result
    assert recovery.status is OptimizationStatus.NUMERICAL_ERROR
    assert recovery.counts.objective > 1
    assert recovery.initial_objective_value == 1
    assert recovery.merit_function(recovery.initial_point)[0] == 1


def test_unrepresentable_linear_excess_leaves_feasibility_unknown() -> None:
    """A row above the largest float must not appear feasible after rounding."""
    limit = np.finfo(float).max
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        np.ones(2),
        np.ones(2),
        np.ones(2),
        integer_variables=[0],
        linear_constraints=LinearConstraints(
            2,
            inequality_matrix=np.array([[limit, 1.0]]),
            inequality_rhs=np.zeros(1),
            tolerance=limit,
        ),
    )
    result = outer_approximation(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
    assert result.initial_objective_value == 1 and np.isnan(result.objective_value)
    assert result.feasible is None and result.final_constraints is None


def test_cut_rounding_preserves_the_incumbent() -> None:
    """Rounding the tangent offset 1 + 2**-54 to nearest would exclude the true cost."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] - 1 - 2**-54, [1], [1], [2], integer_variables=[0]
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=True),
        gradient_function=lambda scalar, x: np.ones(1),
    )
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.lower_bound is not None and result.lower_bound <= -(2**-54)


def test_cancelled_linear_violation_cannot_supply_an_incumbent() -> None:
    """The exact row sum is one even when floating arithmetic reports zero."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        np.ones(3),
        np.ones(3),
        np.ones(3),
        integer_variables=[0],
        linear_constraints=LinearConstraints(
            3,
            inequality_matrix=np.array([[1e16, 1, -1e16]]),
            inequality_rhs=np.zeros(1),
            tolerance=0,
        ),
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=True),
        gradient_function=lambda scalar, x: np.array([1.0, 0.0, 0.0]),
    )
    assert not result.success and result.feasible is False
    assert result.absolute_gap is None


def test_local_stationarity_cannot_close_a_large_master_gap() -> None:
    """A small slope over a long interval can hide a large objective error."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -1e-8 * x[:, 1], [0, 0], [0, 0], [0, 1e8], integer_variables=[0]
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=True, max_iterations=1),
        gradient_function=lambda scalar, x: np.array([0.0, -1e-8]),
    )
    assert result.local_runs[0].result.status is OptimizationStatus.CONVERGED
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.lower_bound is not None and result.lower_bound <= -1.0
    assert result.absolute_gap is not None and result.absolute_gap > 0.9


def test_denied_feasibility_solve_restores_the_violation_callback() -> None:
    """A denied feasibility batch must retain its status and release the row cap."""
    rows = [0, 0]

    def objective(x: FloatArray) -> FloatArray:
        rows[0] += len(x)
        return x[:, 0]

    def equality(x: FloatArray) -> FloatArray:
        rows[1] += len(x)
        return x[:, 0] - 1

    problem = OptimizationProblem.from_bounds(
        objective,
        [0],
        [0],
        [3],
        integer_variables=[0],
        constraints=NonlinearConstraints(equality=equality, tolerance=0),
        evaluation_budget=EvaluationBudget(4),
    )
    result = outer_approximation(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert [result.counts.objective, result.counts.constraints] == rows and sum(rows) == 4
    recovery = result.local_runs[result.feasibility_runs[0]].result
    assert recovery.status is OptimizationStatus.MAX_EVALUATIONS
    assert recovery.merit_function(np.zeros(1))[0] == 1


def test_callback_precedes_the_master_gap_test_without_history() -> None:
    """Stopping a completed master still preserves its checked bound."""

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, OuterApproximationIteration)
        return record.lower_bound == 0

    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2, [0], [0], [2], integer_variables=[0]
    )
    result = outer_approximation(
        problem,
        options=OuterApproximationOptions(assume_convex=True, history_limit=0, stop_callback=stop),
        gradient_function=lambda scalar, x: 2 * x,
    )
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert not result.history and result.n_iterations == 1 and result.absolute_gap == 0


def test_invalid_gap_and_convexity_controls_are_rejected() -> None:
    """Invalid options must identify the offending field before the solve."""
    with pytest.raises(ValueError, match="absolute_gap"):
        OuterApproximationOptions(absolute_gap=np.inf)
    with pytest.raises(TypeError, match="assume_convex"):
        OuterApproximationOptions(assume_convex=1)  # type: ignore[arg-type]
