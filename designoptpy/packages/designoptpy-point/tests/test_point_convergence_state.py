# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that a custom stop rule receives the designs and objectives of each iteration.

A displacement rule needs both designs of an iteration. The tests compare every state that the
rule received with the retained iteration records of the same run.

Here, feasible means that the configured optimization constraints are satisfied.
"""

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
    """Run one method with a displacement stop rule that records every state.

    Parameters
    ----------
    method : {"steepest_descent", "slp"}
        ``steepest_descent`` on ``(x1 - 1)^2 + 4 (x2 + 0.5)^2`` on [-3, 3]^2 from [2, 2], or SLP
        on ``min (x1 - 1)^2 + (x2 - 1)^2`` subject to ``x1 + x2 - 1 <= 0`` on [-2, 2]^2 from the
        origin.
    states : list[ConvergenceState]
        List that receives each state.

    Returns
    -------
    GradientOptimizationResult | ConstrainedOptimizationResult
        Result of the run.
    """

    def small_displacement(state: ConvergenceState) -> bool:
        """Record the state and request a stop when no coordinate moved by more than 1e-6.

        Parameters
        ----------
        state : ConvergenceState
            State of one completed iteration.

        Returns
        -------
        bool
            True when the largest coordinate change is at most 1e-6.
        """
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
    """Each state holds the designs and objectives of its iteration, and the first stop decides.

    Parameters
    ----------
    method : {"steepest_descent", "slp"}
        Method under test.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default history keeps every record, so record k holds the accepted design of iteration
    k, and record k - 1 (or the start for k = 1) holds the design before it. Steepest descent
    calls the rule only after a changed endpoint and passes no residuals; SLP passes the
    residuals of the accepted design. A true decision stops steepest descent at once, and stops
    SLP when the design is also feasible, unless an earlier rule of the method ends the run.

    Regression: the criterion cannot see designs, or sees designs that are not the ones the
    iteration used.
    """
    states: list[ConvergenceState] = []
    result = _run(method, states)
    assert states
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
    if stops and result.status in (OptimizationStatus.CONVERGED, OptimizationStatus.STALLED):
        assert result.n_iterations == stops[0].iteration
