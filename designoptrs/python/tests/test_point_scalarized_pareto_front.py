# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalarized tradeoffs, callback row counts and transformed constraints."""

import unittest

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    PointBounds,
    achievement_problem,
    chebyshev_problem,
    epsilon_constraint_problem,
    scalarized_pareto_front,
)
from designoptrs.contracts import FloatArray, ScalarizedParetoIteration


class ScalarizedParetoFrontTests(unittest.TestCase):
    """Preserve the distinction between original and transformed coordinates."""

    def test_transformed_rows_retain_original_constraints(self) -> None:
        """Only the transformed problem sees the extra coordinate."""
        bounds = PointBounds([0.0], [1.0])

        def objectives(points: FloatArray) -> FloatArray:
            self.assertEqual(points.shape, (2, 1))
            return np.column_stack((points[:, 0], 1 - points[:, 0]))

        def constraints(points: FloatArray) -> list[ConstraintResiduals]:
            self.assertEqual(points.shape, (2, 1))
            return [ConstraintResiduals([x - 0.75], [x - 0.5]) for x in points[:, 0]]

        scalar = chebyshev_problem([0, 0], [2, 1], augmentation=0)
        rows = scalar.evaluate(
            objectives,
            [0.2],
            bounds,
            [[0.25, 0.5], [0.5, 1]],
            constraints=constraints,
            inequality_tolerances=[0.01],
            equality_tolerances=[0.02],
            vectorized=True,
        )
        np.testing.assert_array_equal(rows["initial_point"], [0.2, 0])
        np.testing.assert_array_equal(rows["lower"], [0, -np.inf])
        np.testing.assert_array_equal(rows["upper"], [1, np.inf])
        np.testing.assert_array_equal(rows["objective"], [0.5, 1])
        np.testing.assert_array_equal(
            rows["inequality"], [[-0.5, 0, 0.25], [-0.25, 0, -0.5]]
        )
        np.testing.assert_array_equal(rows["equality"], [[-0.25], [0]])
        epsilon = epsilon_constraint_problem([0.25], primary=1)
        result = epsilon.solve(lambda x: [x[0], 1 - x[0]], [0.2], bounds)
        np.testing.assert_allclose(result["point"], [0.25], atol=1e-7)

    def test_model_budget_wins_an_exact_tie(self) -> None:
        """Count original objective rows inside constraints and retain local evidence."""
        bounds = PointBounds([0.0], [1.0])
        observed: list[ScalarizedParetoIteration] = []
        calls: list[int] = []

        def objectives(points: FloatArray) -> FloatArray:
            calls.append(len(points))
            return np.column_stack((points[:, 0], 1 - points[:, 0]))

        def progress(record: ScalarizedParetoIteration) -> bool:
            observed.append(record)
            return False

        front = scalarized_pareto_front(
            objectives,
            [0.2],
            bounds,
            options={
                "partitions": 2,
                "history_limit": 1,
                "local_solver": "sqp",
                "local_options": {},
            },
            progress=progress,
            vectorized=True,
        )
        self.assertEqual(front["status"], "evaluations_completed")
        self.assertFalse(front["success"])
        self.assertTrue(front["local_counts_complete"])
        self.assertTrue(front["history"][0]["local_counts_complete"])
        self.assertTrue(front["subproblems"][0]["local_counts_complete"])
        self.assertEqual(front["counts"]["objective"], sum(calls))
        self.assertEqual(front["counts"]["objective_batches"], len(calls))
        self.assertEqual(
            [row["method"] for row in observed], [None, None] + ["chebyshev"] * 3
        )
        self.assertEqual([row["iteration"] for row in front["history"]], [5])
        np.testing.assert_allclose(front["payoff_table"], [[0, 1], [1, 0]], atol=1e-7)
        for i, index in enumerate(front["archive_indices"]):
            run = front["subproblems"][index]
            self.assertTrue(run["result"]["feasible"])
            np.testing.assert_array_equal(
                run["objectives"], front["pareto_objectives"][i]
            )
        tied = scalarized_pareto_front(
            objectives,
            [0.2],
            bounds,
            options={"partitions": 2, "max_iterations": 5},
            evaluation_budget=front["counts"]["total"],
            vectorized=True,
        )
        self.assertEqual(tied["status"], "max_evaluations")
        self.assertTrue(tied["budget_exhausted"])
        np.testing.assert_array_equal(
            tied["pareto_objectives"], front["pareto_objectives"]
        )

    def test_callback_failure_and_option_validation(self) -> None:
        """Retain the original exception and reject invalid settings before evaluation."""
        bounds = PointBounds([0.0], [1.0])

        def fail(_: FloatArray) -> FloatArray:
            raise LookupError("original model failed")

        with self.assertRaisesRegex(ValueError, "partitions"):
            scalarized_pareto_front(fail, [0.2], bounds, options={"partitions": 0})
        scalar = achievement_problem([0.25, 0.25], [1, 1])
        with self.assertRaisesRegex(LookupError, "original model failed"):
            scalar.evaluate(fail, [0.2], bounds, [[0.5, 0.25]])
