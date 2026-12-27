# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check minimax bounds and the meaning of signed goal weights."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods.goal_attainment import (
    goal_attainment_problem,
    goal_outcomes,
    minimax_problem,
)
from designoptpy.point.methods.sequential_quadratic_programming import (
    sequential_quadratic_programming,
)
from designoptpy.point.problem import EvaluationBudget, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def _opposed(points: FloatArray) -> FloatArray:
    """Two lines meet at the minimax solution x = 0.5."""
    return np.column_stack((points[:, 0], 1 - points[:, 0]))


def test_minimax_tie_and_positive_goal_relaxation() -> None:
    """The optimal upper bound equals the tied value, even after shifting both goals."""
    original = OptimizationProblem.from_bounds(_opposed, [0.2], [0], [1])
    minimax = minimax_problem(original)
    worst = sequential_quadratic_programming(pickle.loads(pickle.dumps(minimax)))
    assert worst.success and worst.feasible and worst.stationarity_evidence is not None
    assert_allclose(worst.point, [0.5, 0.5], atol=1e-6)
    with pytest.raises(ValueError, match="goal_attainment_problem"):
        goal_outcomes(worst)

    goals = goal_attainment_problem(original, [0.75, 0.75], [1, 1])
    result = sequential_quadratic_programming(pickle.loads(pickle.dumps(goals)))
    assert result.success and result.feasible and result.stationarity_evidence is not None
    assert_allclose(result.point, [0.5, -0.25], atol=1e-6)
    assert goal_outcomes(result) == (True, True)


def test_signed_weights_keep_hard_limits_and_allow_missed_goals() -> None:
    """A feasible negative gamma can leave a negative-weight goal unmet."""
    original = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], np.full(len(x), 0.5), x[:, 0] + 0.5)),
        [0.5],
        [0.5],
        [1],
    )
    weights = np.array([1.0, 0.0, -1.0])
    problem = goal_attainment_problem(original, [1, 0.5, 0.75], weights)
    weights[:] = 1
    constraints = problem.evaluate_constraints([[0.5, -0.5], [0.75, 0.5]])
    assert_allclose(constraints.inequality, [[0, 0, -0.25], [-0.75, 0, 1]])
    result = sequential_quadratic_programming(problem)
    assert result.feasible
    assert_allclose(result.point, [0.5, -0.5], atol=1e-6)
    assert goal_outcomes(result) == (True, True, False)


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_goal_observation_is_separate_from_the_solve(budget: int) -> None:
    """The report spends one fresh row only when the solver returned a candidate."""
    rows = 0

    def objectives(points: FloatArray) -> FloatArray:
        nonlocal rows
        rows += len(points)
        return _opposed(points) + rows

    original = OptimizationProblem.from_bounds(
        objectives, [0.5], [0], [1], evaluation_budget=EvaluationBudget(total=budget)
    )
    problem = goal_attainment_problem(original, [2, 2], [1, 0])
    result = sequential_quadratic_programming(problem)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective + result.counts.constraints == budget
    assert rows == result.counts.constraints == int(budget == 2)
    expected = ((None, None), (True, True), (False, False))
    assert goal_outcomes(result) == expected[budget]
    assert rows == result.counts.constraints + int(budget > 0)


def test_goal_dimensions_and_nonfinite_data() -> None:
    """Invalid goals, weights and objective widths must fail before broadcasting."""
    original = OptimizationProblem.from_bounds(_opposed, [0.5], [0], [1])
    with pytest.raises(ValueError, match="goals"):
        goal_attainment_problem(original, [np.inf, 1], [1, 1])
    with pytest.raises(ValueError, match="weights"):
        goal_attainment_problem(original, [1, 1], [1])
    with pytest.raises(ValueError, match="weights"):
        goal_attainment_problem(original, [1, 1], [np.nan, 1])
    problem = goal_attainment_problem(original, [1, 1, 1], [1, 1, 1])
    with pytest.raises(ValueError, match="objective"):
        problem.evaluate_constraints(problem.initial_design)
