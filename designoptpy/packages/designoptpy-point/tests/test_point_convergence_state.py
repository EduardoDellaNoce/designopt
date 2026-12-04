# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that a custom stop rule receives the designs and objectives of each iteration."""

from typing import Literal

import numpy as np
import pytest

from designoptpy.point import (
    Bounds,
    ConstrainedOptimizationResult,
    ConstraintValues,
    ConvergenceState,
    GradientOptimizationResult,
    LocalOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    SlpIteration,
    SlpOptions,
    sequential_linear_programming,
    steepest_descent,
)


def _run(
    method: Literal["steepest_descent", "slp"], states: list[ConvergenceState]
) -> GradientOptimizationResult | ConstrainedOptimizationResult:
    """Run steepest descent or SLP with a displacement stop rule that records every state."""

    def small_displacement(state: ConvergenceState) -> bool:
        """Record the state and request a stop when no coordinate moved by more than 1e-6."""
        states.append(state)
        return bool(np.max(np.abs(state.point - state.starting_point)) <= 1e-6)

    if method == "steepest_descent":
        problem = OptimizationProblem(
            objective=lambda rows: (rows[:, 0] - 1.0) ** 2 + 4.0 * (rows[:, 1] + 0.5) ** 2,
            initial_design=np.array([2.0, 2.0]),
            bounds=Bounds(np.full(2, -3.0), np.full(2, 3.0)),
        )
        return steepest_descent(problem, convergence_function=small_displacement)
    problem = OptimizationProblem(
        objective=lambda rows: np.sum((rows - 1.0) ** 2, axis=1),
        initial_design=np.zeros(2),
        bounds=Bounds(np.full(2, -2.0), np.full(2, 2.0)),
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, 0] + rows[:, 1] - 1.0),
    )
    return sequential_linear_programming(problem, convergence_function=small_displacement)


@pytest.mark.parametrize("method", ["steepest_descent", "slp"])
def test_convergence_function_receives_consecutive_designs(
    method: Literal["steepest_descent", "slp"],
) -> None:
    """Each state holds the designs and objectives of its iteration, and the first stop decides."""
    states: list[ConvergenceState] = []
    result = _run(method, states)
    assert states
    # The default history keeps every record, so record k holds the design of iteration k and
    # record k - 1 (or the start for k = 1) holds the design before it.
    records = {record.iteration: record for record in result.history}
    tolerance = (
        LocalOptions().objective_tolerance
        if method == "steepest_descent"
        else (SlpOptions().tolerance)
    )
    for state in states:
        record = records[state.iteration]
        before = (
            result.initial_point if state.iteration == 1 else records[state.iteration - 1].point
        )
        np.testing.assert_array_equal(state.point, record.point)
        assert state.objective_value == record.objective_value
        np.testing.assert_array_equal(state.starting_point, before)
        assert state.tolerance == tolerance
        # Steepest descent passes no residuals; SLP passes the residuals of the accepted design.
        if method == "steepest_descent":
            assert state.constraints is None
        else:
            assert isinstance(record, SlpIteration)
            assert isinstance(state.constraints, ConstraintValues)
            np.testing.assert_array_equal(
                state.constraints.inequality, record.constraints.inequality
            )
    stops = [
        state
        for state in states
        if np.max(np.abs(state.point - state.starting_point)) <= 1e-6
        and (state.constraints is None or bool(state.constraints.feasible()[0]))
    ]
    # Steepest descent calls the rule only after a changed endpoint and stops at once on True.
    # SLP stops on True only at a feasible design. An earlier rule of the method can end the run.
    if stops and result.status in (OptimizationStatus.CONVERGED, OptimizationStatus.STALLED):
        assert result.n_iterations == stops[0].iteration
