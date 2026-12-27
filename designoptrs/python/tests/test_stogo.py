# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check stochastic global optimization (StoGO) through the native Python interface."""

from __future__ import annotations

import unittest
from collections.abc import Generator
from typing import cast

import numpy as np

from designoptrs import PointBounds, solve, stogo
from designoptrs.contracts import FloatArray, StogoIteration, StogoResult


class StogoTests(unittest.TestCase):
    """Distinguish heuristic box estimates from local search evidence."""

    def test_progress_and_gradient_probes_survive_history_thinning(self) -> None:
        """All visits reach progress and keep local records when only the last box is saved."""
        rows = 0
        visits: list[StogoIteration] = []

        def objective(points: FloatArray) -> FloatArray:
            nonlocal rows
            rows += len(points)
            return -points[:, 0]

        def gradient(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            value = yield point
            self.assertEqual(value, -point[0])
            return np.array([-1.0])

        def stop(visit: StogoIteration) -> bool:
            visits.append(visit)
            return visit["iteration"] == 3

        result = stogo(
            objective,
            [0.25],
            PointBounds([0.0], [1.0]),
            options={"starts_per_box": 1, "history_limit": 1, "seed": 3},
            vectorized=True,
            gradient=gradient,
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["counts"]["objective"], rows)
        self.assertEqual(result["counts"]["subproblems"], 3)
        self.assertEqual([box["parent_iteration"] for box in visits], [None, 1, 1])
        self.assertEqual(
            [box["estimated_lower_bound"] for box in visits], [-1.0, -0.5, -1.0]
        )
        self.assertEqual([box["iteration"] for box in result["history"]], [3])
        self.assertIsNotNone(result["initial_rng_state"])
        np.testing.assert_array_equal(result["history"][0]["bounds"].lower, [0.5])
        runs = result["local_runs"]
        self.assertEqual(len(runs), 3)
        # The second visit fell out of history. Its upper face explains the local optimum.
        self.assertTrue(runs[1]["result"]["success"])
        np.testing.assert_array_equal(result["local_bounds"][1].upper, [0.5])
        np.testing.assert_array_equal(runs[1]["result"]["point"], [0.5])
        for index, box in enumerate(visits):
            self.assertEqual(box["local_run_indices"], [index])
            np.testing.assert_array_equal(box["starts"][0], runs[index]["start"])
            self.assertEqual(
                runs[index]["result"]["details"]["kind"], "limited-memory-bfgs"
            )

    def test_workflow_uses_the_smaller_row_cap(self) -> None:
        """The workflow budget can stop finite differences before any local search."""
        result = solve(
            lambda x: float(x[0] ** 2),
            [0.5],
            PointBounds([0.0], [1.0]),
            solver="stogo",
            options={"max_evaluations": 10, "gradient_step": np.array([1e-5])},
            evaluation_budget=1,
        )
        self.assertEqual(result["details"]["kind"], "stogo")
        search = cast(StogoResult, result["details"]["result"])
        self.assertEqual(search["status"], "max_evaluations")
        self.assertTrue(search["budget_exhausted"])
        self.assertEqual(search["objective_value"], 0.25)
        self.assertIsNone(search["initial_rng_state"])
        self.assertEqual(search["local_runs"], [])

    def test_gradient_error_keeps_its_identity(self) -> None:
        """A Python gradient failure must reach the caller unchanged."""
        error = RuntimeError("gradient failed")

        def fail(point: FloatArray) -> FloatArray:
            raise error

        with self.assertRaises(RuntimeError) as caught:
            stogo(
                lambda x: float(x[0]), [0.5], PointBounds([0.0], [1.0]), gradient=fail
            )
        self.assertIs(caught.exception, error)
