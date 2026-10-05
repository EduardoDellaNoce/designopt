"""Check evaluation counts, constrained termination, and which scalarization policy each method
uses.

Independent callback counters include initial evaluations, derivative probes, and final feasibility
checks.
Stored weights must remain unchanged after callers modify their original arrays.
Constrained stationarity uses the same scalar objective as the optimization run.
This check searches linearized feasible directions for significant first-order objective decrease.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from designopt.point import Bounds, NonlinearConstraints, OptimizationProblem
from designopt.point.adapters import scipy_minimize
from designopt.point.evaluation import ScalarizationOptions, scalarize_linear
from designopt.point.methods.penalty_barrier import penalty_barrier
from designopt.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.results import OptimizationResult, OptimizationStatus


@pytest.mark.parametrize("solver", [scipy_minimize, sequential_linear_programming])
def test_counts_cover_actual_objective_and_constraint_rows(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Returned counts include initial, Jacobian, callback, and final checking work."""
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 0.7) ** 2

    def inequality(points: np.ndarray) -> np.ndarray:
        rows["constraints"] += len(points)
        batches["constraints"] += 1
        return points[:, :1] - 0.8

    problem = OptimizationProblem(
        objective, [[0.2]], Bounds([0.0], [1.0]), NonlinearConstraints(inequality=inequality)
    )
    options = (
        SlpOptions(max_iterations=1) if solver is sequential_linear_programming else {"maxiter": 2}
    )
    result = solver(problem, options=options)
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]
    assert result.counts.objective_batches == batches["objective"]
    assert result.counts.constraint_batches == batches["constraints"]
    assert rows["objective"] > 0 and rows["constraints"] > 0


def test_scipy_iteration_budget_retains_termination_reason() -> None:
    """A deliberately exhausted local solve reports a budget outcome."""
    problem = OptimizationProblem(
        lambda x: np.sum((x - 0.7) ** 2, axis=1), [[0.0]], Bounds([0.0], [1.0])
    )
    result = scipy_minimize(problem, options={"maxiter": 1})
    assert not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS


def test_barrier_rejects_finite_only_solver_before_model_work() -> None:
    """An incompatible barrier solver fails at configuration, before random trials."""

    def objective(points: np.ndarray) -> np.ndarray:
        raise AssertionError("model must not run for incompatible configuration")

    problem = OptimizationProblem(
        objective,
        [[0.2]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.8),
    )
    with pytest.raises(ValueError, match="base_optimizer"):
        penalty_barrier(problem, barrier=True, base_optimizer=steepest_descent)


def test_scalarization_snapshots_caller_weights() -> None:
    """Changing caller storage cannot change an existing scalarization policy."""
    weights = np.array([2.0, 3.0])
    options = ScalarizationOptions(weights=weights)
    weights[:] = 100.0
    np.testing.assert_allclose(scalarize_linear(np.array([[1.0, 2.0]]), options), [8.0], atol=1e-12)


def test_constrained_stationarity_uses_scalarized_vector_objective() -> None:
    """Opposing objective columns are checked using the same sum as the solve."""
    problem = OptimizationProblem(
        lambda x: np.column_stack((-x[:, 0], 2.0 * x[:, 0])),
        [[0.0]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: np.full((len(x), 1), -1.0)),
    )
    result = sequential_linear_programming(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [0.0], atol=1e-8)
    assert result.objective_value == pytest.approx(0.0, abs=1e-8)
