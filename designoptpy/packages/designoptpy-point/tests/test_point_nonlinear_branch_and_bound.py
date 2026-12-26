# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check nonlinear branch-and-bound certificates, local evidence and stopping rules."""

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
from designoptpy.point.methods.nonlinear_branch_and_bound import (
    NonlinearBranchAndBoundIteration,
    NonlinearBranchAndBoundOptions,
    nonlinear_branch_and_bound,
)
from designoptpy.point.methods.sequential_quadratic_programming import SqpOptions
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("solver", ["sqp", "interior-point"])
def test_quarter_disk_has_a_checked_global_gap(solver: Literal["sqp", "interior-point"]) -> None:
    """The nonlinear tangent bound must cover every integer slice, including the disk tip."""
    reference = mixed_integer_nonlinear()
    options = NonlinearBranchAndBoundOptions(assume_convex=True, local_solver=solver)
    result = nonlinear_branch_and_bound(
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
    assert result.heuristic_gap is not None and result.heuristic_gap > 0.09
    assert len(result.local_runs) == result.n_iterations
    for run in result.local_runs:
        assert run.result.problem.objective is reference.problem.objective
        assert run.result.problem.constraints is reference.problem.constraints
        assert run.result.problem.bounds.contains(run.result.point)[0]


@pytest.mark.parametrize("missing", ["convexity", "gradient", "jacobian"])
def test_unchecked_nodes_cannot_discard_other_assignments(missing: str) -> None:
    """A local endpoint at the wrong integer must leave the better sibling available."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [0],
        [0],
        [3],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] ** 2 - 9),
    )
    result = nonlinear_branch_and_bound(
        problem,
        options=NonlinearBranchAndBoundOptions(
            assume_convex=missing != "convexity",
            local_options=SqpOptions(max_iterations=0),
        ),
        gradient_function=None if missing == "gradient" else lambda scalar, x: -np.ones(1),
        jacobian_function=None
        if missing == "jacobian"
        else lambda problem, x: (2 * x[None, :], np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.CONVERGED and result.objective_value == -3
    assert result.lower_bound is result.absolute_gap is result.relative_gap is None
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    assert result.local_runs[0].result.status is OptimizationStatus.MAX_ITERATIONS


def test_small_stationarity_error_does_not_close_a_large_gap() -> None:
    """A tiny descent rate across a wide box leaves a large objective error."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -1e-8 * x[:, 1],
        [0, 0],
        [0, 0],
        [0, 1e8],
        integer_variables=[0],
    )
    result = nonlinear_branch_and_bound(
        problem,
        options=NonlinearBranchAndBoundOptions(assume_convex=True),
        gradient_function=lambda scalar, x: np.array([0.0, -1e-8]),
    )
    assert result.local_runs[0].result.status is OptimizationStatus.CONVERGED
    assert result.lower_bound is not None and result.lower_bound <= -1.0
    assert result.absolute_gap is not None and result.absolute_gap > 0.9
    assert result.status is OptimizationStatus.STALLED and not result.success


def test_affine_equality_uses_both_signs_and_the_source_tolerance() -> None:
    """Every integer violates x = 1.5 strictly, while tolerance 0.5 admits 1 and 2."""
    for tolerance, expected in [
        (0.0, OptimizationStatus.INFEASIBLE),
        (0.5, OptimizationStatus.OPTIMAL),
    ]:
        problem = OptimizationProblem.from_bounds(
            lambda x: x[:, 0],
            [0],
            [0],
            [3],
            integer_variables=[0],
            linear_constraints=LinearConstraints(
                1,
                equality_matrix=np.array([[1.0]]),
                equality_rhs=np.array([1.5]),
                tolerance=tolerance,
            ),
        )
        result = nonlinear_branch_and_bound(
            problem,
            options=NonlinearBranchAndBoundOptions(assume_convex=True),
            gradient_function=lambda scalar, x: np.ones(1),
        )
        assert result.status is expected
        if tolerance:
            assert result.lower_bound == result.objective_value == 1
        else:
            assert not result.feasible and result.lower_bound is None


@pytest.mark.parametrize(("offset", "tolerance"), [(1.0, 0.0), (3.0, 3.0)])
def test_linear_rounding_cannot_create_a_certificate(offset: float, tolerance: float) -> None:
    """A sum near 1e16 rounds 1 down to zero and 3 up to 4 before subtraction."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [1, 1],
        [1, 1],
        [1, 1],
        integer_variables=[0],
        linear_constraints=LinearConstraints(
            2,
            inequality_matrix=np.array([[1e16, offset]]),
            inequality_rhs=np.array([1e16]),
            tolerance=tolerance,
        ),
    )
    result = nonlinear_branch_and_bound(
        problem,
        options=NonlinearBranchAndBoundOptions(
            assume_convex=True,
            local_options=SqpOptions(max_iterations=0),
        ),
        gradient_function=lambda scalar, x: np.array([1.0, 0.0]),
    )
    assert not result.feasible and not result.success and result.absolute_gap is None
    if offset > tolerance:
        assert result.constraint_violation == offset
    else:
        assert result.status is not OptimizationStatus.INFEASIBLE


@pytest.mark.parametrize("dimension", [1, 2])
def test_unrepresentable_linear_violation_leaves_qualification_unavailable(dimension: int) -> None:
    """Outward rounding and direct conversion can both overflow after finite row arithmetic."""
    largest = np.finfo(float).max
    increment = float(2**969)
    point = [1] * dimension
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        point,
        point,
        point,
        integer_variables=[0],
        linear_constraints=LinearConstraints(
            dimension,
            inequality_matrix=np.array([[largest, increment][:dimension]]),
            inequality_rhs=np.array([-increment]),
            tolerance=largest,
        ),
    )
    assert problem.evaluate_constraints(point).feasible()[0]
    result = nonlinear_branch_and_bound(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
    assert result.feasible is None and result.constraint_violation is None
    assert result.final_constraints is None
    assert result.lower_bound is result.absolute_gap is result.relative_gap is None
    assert np.isnan(result.objective_value) and result.initial_objective_value == 1
    assert result.counts.objective == 1 and not result.local_runs


def test_interrupted_local_run_keeps_the_counted_incumbent() -> None:
    """A denied local batch must retain earlier objective and constraint observations."""
    rows = [0, 0]

    def objective(x: FloatArray) -> FloatArray:
        rows[0] += len(x)
        return (x[:, 0] - 2) ** 2

    def constraint(x: FloatArray) -> FloatArray:
        rows[1] += len(x)
        return x[:, 0] - 2

    problem = OptimizationProblem.from_bounds(
        objective,
        [0],
        [0],
        [3],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=constraint),
        evaluation_budget=EvaluationBudget(3),
    )
    result = nonlinear_branch_and_bound(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.local_runs[-1].result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.feasible and result.objective_value == 4 and result.n_iterations == 0
    assert [result.counts.objective, result.counts.constraints] == rows
    assert sum(rows) == 3 and result.final_constraints is not None


def test_stop_precedes_gap_even_without_history() -> None:
    """A callback can stop a node whose bound would establish optimality."""

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, NonlinearBranchAndBoundIteration)
        return record.lower_bound == 0

    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [0],
        [2],
        integer_variables=[0],
    )
    result = nonlinear_branch_and_bound(
        problem,
        options=NonlinearBranchAndBoundOptions(
            assume_convex=True,
            history_limit=0,
            stop_callback=stop,
        ),
        gradient_function=lambda scalar, x: 2 * x,
    )
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert not result.history and result.n_iterations == 1
    assert result.absolute_gap == 0


def test_search_rejects_invalid_gap_and_local_solver_settings() -> None:
    """Invalid controls must name the field before the first objective evaluation."""
    with pytest.raises(ValueError, match="relative_gap"):
        NonlinearBranchAndBoundOptions(relative_gap=np.inf)
    with pytest.raises(TypeError, match="local_options"):
        NonlinearBranchAndBoundOptions(local_solver="interior-point", local_options=SqpOptions())
