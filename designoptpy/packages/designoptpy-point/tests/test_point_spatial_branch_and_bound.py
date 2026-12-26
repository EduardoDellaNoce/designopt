# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check spatial bounds, signed relaxations and the separation of local evidence."""

import math
from fractions import Fraction
from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import mixed_integer_nonlinear
from designoptpy.point.intervals import Interval
from designoptpy.point.methods.sequential_quadratic_programming import SqpIteration, SqpOptions
from designoptpy.point.methods.spatial_branch_and_bound import (
    SpatialBranchAndBoundIteration,
    SpatialBranchAndBoundOptions,
    spatial_branch_and_bound,
)
from designoptpy.point.problem import LinearConstraints, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


@pytest.mark.parametrize("solver", ["sqp", "interior-point"])
def test_integer_quarter_disk_has_a_checked_global_gap(
    solver: Literal["sqp", "interior-point"],
) -> None:
    """A fractional relaxation optimum must not enter the incumbent."""
    case = mixed_integer_nonlinear()
    zero, two = Interval(0, 0), Interval(2, 2)
    options = SpatialBranchAndBoundOptions(local_solver=solver)
    result = spatial_branch_and_bound(
        case.problem,
        options=options,
        gradient_function=lambda scalar, x: -np.ones(2),
        jacobian_function=lambda problem, x: (2 * x[None, :], np.empty((0, 2))),
        interval_hessians=lambda box: [
            [[zero, zero], [zero, zero]],
            [[two, zero], [zero, two]],
        ],
    )
    assert result.status is OptimizationStatus.OPTIMAL and result.bound_rigorous
    np.testing.assert_allclose(result.point, case.design, atol=1e-6)
    assert result.lower_bound is not None and result.lower_bound <= case.value
    assert result.absolute_gap is not None and 0 <= result.absolute_gap <= options.absolute_gap
    for run in result.local_runs:
        bounds = run.result.problem.bounds
        assert bounds.lower[0] == bounds.upper[0] == round(run.result.point[0])


def test_nonconvex_rows_and_signed_equalities_preserve_the_true_feasible_set() -> None:
    """A relaxed feasible start can violate both original rows."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(
            inequality=lambda x: 0.125 - x[:, 0] ** 2,
            equality=lambda x: x[:, 0] ** 2 - 0.25,
            tolerance=0,
        ),
    )
    result = spatial_branch_and_bound(
        problem,
        gradient_function=lambda scalar, x: 2 * x,
        jacobian_function=lambda problem, x: (-2 * x[None, :], 2 * x[None, :]),
        interval_hessians=lambda box: [[[Interval(a, a)]] for a in (2, -2, 2)],
    )
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.lower_bound is not None and result.lower_bound <= 0.25
    assert result.objective_value == 0.25 and result.feasible
    relaxed = result.relaxation_runs[0].result.problem
    rows = relaxed.evaluate_constraints([0])
    np.testing.assert_array_equal(rows.inequality, [[-0.875, -0.25, -0.75]])
    assert not rows.equality.size
    assert result.local_runs[0].result.problem.constraints is problem.constraints
    assert not problem.evaluate_constraints([0]).feasible()[0]


@pytest.mark.parametrize(
    ("inequality", "equality", "relaxed", "original"),
    [(None, 0, 4, 4), (3, None, 10, 10), (3, 1, 12, 12), (3, -1, 10, 8)],
)
def test_signed_multiplier_seeds_weight_the_correct_rows(
    inequality: int | None, equality: int | None, relaxed: int, original: int
) -> None:
    """Only the negative nonlinear equality loses curvature when its shift cancels the quadratic."""
    problem = OptimizationProblem.from_bounds(
        lambda x: 2 * x[:, 0] ** 2,
        [0, 0],
        [-1, -1],
        [1, 1],
        linear_constraints=LinearConstraints(
            2, equality_matrix=np.array([[0.0, 1.0]]), equality_rhs=np.zeros(1)
        ),
        constraints=NonlinearConstraints(
            inequality=lambda x: x[:, 0] ** 2 - 0.125,
            equality=lambda x: x[:, 0] + x[:, 0] ** 2,
        ),
    )
    local = SqpOptions(
        initial_inequality_multipliers=None if inequality is None else np.array([inequality]),
        initial_equality_multipliers=None if equality is None else np.array([-9, equality]),
    )
    zero = Interval(0, 0)
    result = spatial_branch_and_bound(
        problem,
        options=SpatialBranchAndBoundOptions(max_iterations=1, local_options=local),
        interval_hessians=lambda box: [[[Interval(a, a), zero], [zero, zero]] for a in (4, 2, 2)],
    )
    for run, expected in ((result.relaxation_runs[0], relaxed), (result.local_runs[0], original)):
        step = run.result.history[0]
        assert isinstance(step, SqpIteration) and step.curvature_matrix is not None
        assert step.curvature_matrix[0, 0] == pytest.approx(expected, abs=1e-6)


def test_negative_equality_plane_can_prove_infeasibility() -> None:
    """Excluding the box requires the negative sign of x squared minus two."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] ** 2 - 2),
    )
    result = spatial_branch_and_bound(
        problem,
        gradient_function=lambda scalar, x: 2 * x,
        jacobian_function=lambda problem, x: (np.empty((0, 1)), 2 * x[None, :]),
        interval_hessians=lambda box: [[[Interval(2, 2)]]] * 2,
    )
    assert result.status is OptimizationStatus.INFEASIBLE and result.bound_rigorous
    assert result.lower_bound is result.absolute_gap is None
    assert not result.feasible


@pytest.mark.parametrize("missing", ["gradient", "jacobian", "hessian", "child"])
def test_missing_evidence_prevents_certification_even_on_an_optimal_design(missing: str) -> None:
    """An unverified child must invalidate the certificate through later verified boxes."""

    def intervals(box: tuple[Interval, ...]) -> list[list[list[Interval]]]:
        checked = missing != "child" or box[0].upper != 0
        return [[[Interval(-2, -2)]], [[Interval(2, 2, bound_rigorous=checked)]]]

    problem = OptimizationProblem.from_bounds(
        lambda x: -(x[:, 0] ** 2),
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] ** 2 - 1),
    )
    result = spatial_branch_and_bound(
        problem,
        options=SpatialBranchAndBoundOptions(max_iterations=3),
        gradient_function=None if missing == "gradient" else lambda scalar, x: -2 * x,
        jacobian_function=None
        if missing == "jacobian"
        else lambda problem, x: (2 * x[None, :], np.empty((0, 1))),
        interval_hessians=None if missing == "hessian" else intervals,
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert not result.bound_rigorous and result.feasible
    assert result.lower_bound is result.absolute_gap is result.relative_gap is None
    if missing == "child":
        assert result.objective_value == -1
        root = result.history[0]
        assert isinstance(root, SpatialBranchAndBoundIteration) and root.lower_bound == -1


@pytest.mark.parametrize("left,right", [(-0.2, 1.1), (1.0, math.nextafter(1.0, 2.0))])
def test_shifted_tangent_covers_the_exact_endpoint_minimum(left: float, right: float) -> None:
    """Rounded slopes and boxes too narrow for local probes must not raise a lower bound."""
    start = max(left, 0)
    problem = OptimizationProblem.from_bounds(lambda x: -(x[:, 0] ** 2), [start], [left], [right])
    result = spatial_branch_and_bound(
        problem,
        options=SpatialBranchAndBoundOptions(
            max_iterations=1,
            absolute_gap=0,
            relative_gap=0,
            local_options=SqpOptions(max_iterations=0),
        ),
        gradient_function=lambda scalar, x: -2 * x,
        interval_hessians=lambda box: [[[Interval(-2, -2)]]],
    )
    assert not result.success and result.bound_rigorous
    assert result.lower_bound is not None and result.lower_bound <= -(Fraction(right) ** 2)
    assert result.absolute_gap is not None and result.absolute_gap > 0
    assert result.relaxation_runs[0].result.status is OptimizationStatus.MAX_ITERATIONS


def test_estimated_curvature_charges_original_callback_rows() -> None:
    """A denied estimate batch must leave a counted feasible incumbent and no bound."""
    rows = [0, 0]

    def objective(x: FloatArray) -> FloatArray:
        assert np.all(np.abs(x) <= 1)
        rows[0] += len(x)
        return x[:, 0] ** 2

    def residual(x: FloatArray) -> FloatArray:
        rows[1] += len(x)
        return x[:, 0] - 1

    problem = OptimizationProblem.from_bounds(
        objective, [0], [-1], [1], constraints=NonlinearConstraints(inequality=residual)
    )
    result = spatial_branch_and_bound(
        problem, options=SpatialBranchAndBoundOptions(max_evaluations=5)
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.bound_rigorous
    assert result.feasible and result.final_constraints is not None
    assert rows == [result.counts.objective, result.counts.constraints]
    assert sum(rows) == 5


def test_unrepresentable_shift_cannot_certify_an_optimum() -> None:
    """Finite Hessian entries can still produce an overflowing quadratic correction."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [0], [-2], [2])
    result = spatial_branch_and_bound(
        problem,
        options=SpatialBranchAndBoundOptions(max_iterations=1),
        gradient_function=lambda scalar, x: 2 * x,
        interval_hessians=lambda box: [[[Interval(-1e308, 1e308)]]],
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.bound_rigorous and result.lower_bound is None


def test_zero_shifts_need_no_representable_box_width() -> None:
    """A zero Jacobian correction must not multiply an infinite displacement by zero."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)),
        [1e308],
        [-1e308],
        [1e308],
        constraints=NonlinearConstraints(inequality=lambda x: -np.ones(len(x))),
    )
    with np.errstate(over="ignore"):
        result = spatial_branch_and_bound(
            problem,
            options=SpatialBranchAndBoundOptions(
                max_iterations=1, local_options=SqpOptions(max_iterations=1)
            ),
            gradient_function=lambda scalar, x: np.zeros(1),
            jacobian_function=lambda problem, x: (np.zeros((1, 1)), np.empty((0, 1))),
            interval_hessians=lambda box: [[[Interval(0, 0)]]] * 2,
        )
    assert result.status is OptimizationStatus.OPTIMAL and result.bound_rigorous
    assert result.absolute_gap == 0


def test_unrepresentable_linear_violation_leaves_feasibility_unknown() -> None:
    """A rounded residual at the largest tolerance can conceal a larger exact violation."""
    limit = float(np.finfo(float).max)
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [1, 1],
        [0, 0],
        [1, 1],
        linear_constraints=LinearConstraints(
            2,
            inequality_matrix=np.array([[limit, 1]]),
            inequality_rhs=np.zeros(1),
            tolerance=limit,
        ),
    )
    result = spatial_branch_and_bound(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.initial_objective_value == 1 and math.isnan(result.objective_value)
    assert result.feasible is None and result.final_constraints is None
    assert not result.success and not result.bound_rigorous


def test_invalid_box_curvature_and_search_limits_are_rejected() -> None:
    """Reject missing curvature rows before a partial Hessian set can certify a bound."""
    with pytest.raises(ValueError, match="absolute_gap"):
        SpatialBranchAndBoundOptions(absolute_gap=-1)
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [0], [0], [math.inf])
    with pytest.raises(ValueError, match="finite"):
        spatial_branch_and_bound(problem)
    bounded = OptimizationProblem.from_bounds(lambda x: x[:, 0], [0], [0], [1])
    with pytest.raises(ValueError, match="interval_hessians"):
        spatial_branch_and_bound(bounded, interval_hessians=lambda box: [])
