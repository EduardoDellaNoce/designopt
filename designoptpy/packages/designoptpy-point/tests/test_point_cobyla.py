# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check COBYLA against Powell's examples and the constraints of the returned design.

The circle and ellipsoid are problems 2 and 3 of Powell's COBYLA tests
(DAMTP report 1992/NA5, published in 1994, doi:10.1007/978-94-015-8330-5_4).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    EvaluationOptions,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    logarithmic_barrier,
)
from designoptpy.point.methods.cobyla import CobylaIteration, CobylaOptions, cobyla
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("weights", [np.array([1.0, 1.0]), np.array([1.0, 2.0, 3.0])])
def test_powell_product_on_ellipsoid(weights: FloatArray) -> None:
    """The optimum has equal contributions to the quadratic constraint and a negative product."""
    n = len(weights)
    problem = OptimizationProblem.from_bounds(
        lambda x: np.prod(x, axis=1),
        np.ones(n),
        np.full(n, -np.inf),
        np.full(n, np.inf),
        constraints=NonlinearConstraints(inequality=lambda x: x**2 @ weights - 1.0),
    )
    options = CobylaOptions(initial_radius=0.5, retain_simplex=True)
    result = cobyla(problem, options=options)
    expected = 1.0 / np.sqrt(n * weights)
    assert result.success and result.feasible
    np.testing.assert_allclose(abs(result.point), expected, atol=1e-5)
    assert result.objective_value == pytest.approx(-np.prod(expected), abs=1e-8)
    steps = [r for r in result.history if isinstance(r, CobylaIteration)]
    assert {r.step_type for r in steps} == {"trust", "geometry"}
    assert steps[-1].radius == options.final_radius
    assert result.counts.subproblems == sum(r.step_type == "trust" for r in steps)
    simplex = steps[-1].simplex
    assert simplex is not None and not simplex.flags.writeable
    assert simplex.shape == (n + 1, n)
    assert np.any(np.all(simplex == result.point, axis=1))


def test_penalty_increases_to_restore_equality_inside_bounds() -> None:
    """Feasibility requires moving uphill despite an attractive infeasible vertex."""
    rows: list[FloatArray] = []

    def objective(x: FloatArray) -> FloatArray:
        rows.extend(x.copy())
        return -10 * x[:, 0] - x[:, 1]

    problem = OptimizationProblem.from_bounds(
        objective,
        [1.0, 0.0, 2.0],
        [0.0, 0.0, 2.0],
        [2.0, np.inf, 2.0],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 0.25),
        linear_constraints=LinearConstraints(
            3, inequality_matrix=np.array([[1.0, 1.0, 0.0]]), inequality_rhs=np.array([0.6])
        ),
    )
    result = cobyla(problem)
    assert result.success and np.all(problem.bounds.contains(np.array(rows)))
    np.testing.assert_allclose(result.point, [0.25, 0.35, 2.0], atol=1e-6)
    assert result.counts.objective == result.counts.constraints == len(rows)
    last = result.history[-1]
    assert isinstance(last, CobylaIteration) and last.penalty > 10
    assert last.simplex is None
    assert result.final_constraints is not None
    assert result.final_constraints.feasible()[0]


def test_inconsistent_rows_leave_room_for_the_objective() -> None:
    """Stage two maximizes y at x = 0, the unique minimizer of max(1 + x, 1 - x)."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 1],
        [0.25, 0.0],
        [-np.inf, -np.inf],
        [np.inf, 0.5],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.column_stack((1 + x[:, 0], 1 - x[:, 0]))
        ),
    )
    result = cobyla(problem)
    np.testing.assert_allclose(result.point, [0.0, 0.5], atol=1e-7)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success and not result.feasible
    assert result.constraint_violation == pytest.approx(1.0)


def test_partial_observation_cannot_replace_the_constraint_witness() -> None:
    """An interrupted trial preserves the complete vertex and never rechecks it."""
    calls = 0

    def residuals(x: FloatArray) -> FloatArray:
        nonlocal calls
        calls += len(x)
        return x[:, 0] - 2 * calls

    problem = OptimizationProblem.from_bounds(
        lambda x: -x[:, 0],
        [0.0],
        [-2.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=residuals),
    )
    denied = cobyla(replace(problem, evaluation_budget=EvaluationBudget(total=0)))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert np.isnan(denied.objective_value) and denied.feasible is None
    assert denied.counts.objective == denied.counts.constraints == calls == 0
    result = cobyla(problem, options=CobylaOptions(max_evaluations=5))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0 and result.counts.objective == 3
    assert result.counts.constraints == calls == 2 and result.problem is problem
    np.testing.assert_array_equal(result.point, [1.0])
    assert result.objective_value == -1.0 and result.feasible
    assert result.final_constraints is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-3.0]])


def test_stop_precedes_the_radius_test_even_with_thinned_history() -> None:
    """A callback sees every iteration and can stop at the final radius."""
    iterations: list[int] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, CobylaIteration)
        iterations.append(record.iteration)
        return record.radius == 0.25

    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [0.0], [-1.0], [1.0])
    options = CobylaOptions(final_radius=0.25, history_limit=1, stop_callback=stop)
    result = cobyla(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert iterations == list(range(1, result.n_iterations + 1))
    assert result.n_iterations > 1 and len(result.history) == 1
    fixed = OptimizationProblem.from_bounds(lambda x: x[:, 0], [2.0], [2.0], [2.0])
    trivial = cobyla(fixed)
    assert trivial.success and trivial.counts.objective == 1 and not trivial.counts.subproblems


def test_unavailable_models_cannot_support_convergence() -> None:
    """A missing direction or a saturated merit prevents a radius claim."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1e16], [1e16], [1e16 + 2.0])
    collapsed = cobyla(problem)
    assert collapsed.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0.0],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x - 0.5),
    )
    barrier = EvaluationOptions(penalty_constant=1.0, inequality_barrier=logarithmic_barrier)
    saturated = cobyla(problem, options=CobylaOptions(evaluation=barrier))
    assert saturated.status is OptimizationStatus.NUMERICAL_ERROR and not saturated.success


def test_radius_schedule_validation() -> None:
    """The radius schedule requires a finite start and a positive attainable endpoint."""
    with pytest.raises(ValueError, match="initial_radius"):
        CobylaOptions(initial_radius=np.inf)
    with pytest.raises(ValueError, match="final_radius"):
        CobylaOptions(final_radius=0.0)
    with pytest.raises(ValueError, match="final_radius"):
        CobylaOptions(initial_radius=0.5, final_radius=1.0)
    with pytest.raises(ValueError, match="max_evaluations"):
        CobylaOptions(max_evaluations=0)
