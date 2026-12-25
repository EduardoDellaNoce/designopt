# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalarized problem handles and separate vector objective observations."""

import unittest

import numpy as np

from designoptrs import (
    PointBounds,
    goal_attainment_problem,
    goal_outcomes,
    minimax_problem,
)
from designoptrs.contracts import FloatArray


class GoalAttainmentTests(unittest.TestCase):
    """Keep the original coordinates and goal outcomes across the Python boundary."""

    def test_goal_observation_sees_one_original_row(self) -> None:
        """A fresh observation reports a missed goal even with negative gamma."""
        calls: list[tuple[int, ...]] = []

        def objectives(points: FloatArray) -> FloatArray:
            calls.append(points.shape)
            x = points[:, 0]
            return np.column_stack((x, 1 - x, np.full_like(x, 0.25), np.full_like(x, 0.125)))

        bounds = PointBounds([0.0], [1.0])
        goals = goal_attainment_problem([1, 1, 0.25, 0], [1, 1, 0, -1])
        result = goals.solve(objectives, [0.2], bounds, vectorized=True)
        np.testing.assert_allclose(result["point"], [0.5, -0.5], atol=1e-7)
        calls.clear()
        met = goal_outcomes(goals, objectives, bounds, result, vectorized=True)
        self.assertEqual(met, [True, True, True, False])
        self.assertEqual(calls, [(1, 1)])

        denied = goals.solve(objectives, [0.2], bounds, evaluation_budget=0, vectorized=True)
        missing = goal_outcomes(goals, objectives, bounds, denied, vectorized=True)
        self.assertEqual(missing, [None] * 4)
        self.assertEqual(calls, [(1, 1)])

    def test_minimax_tie_and_invalid_goal_reports(self) -> None:
        """Reject a minimax goal report and preserve the original callback exception."""
        bounds = PointBounds([0.0], [1.0])
        minimax = minimax_problem()
        result = minimax.solve(lambda x: [x[0], 1 - x[0]], [0.2], bounds)
        np.testing.assert_allclose(result["point"], [0.5, 0.5], atol=1e-7)

        def fail(_: FloatArray) -> FloatArray:
            raise LookupError("observation failed")

        with self.assertRaisesRegex(ValueError, "goal_attainment_problem"):
            goal_outcomes(minimax, fail, bounds, result)
        with self.assertRaisesRegex(ValueError, "weights"):
            goal_attainment_problem([1, 1], [1])
        goals = goal_attainment_problem([1, 1], [1, 1])
        observed = goals.solve(lambda x: [x[0], 1 - x[0]], [0.2], bounds)
        with self.assertRaisesRegex(LookupError, "observation failed"):
            goal_outcomes(goals, fail, bounds, observed)
