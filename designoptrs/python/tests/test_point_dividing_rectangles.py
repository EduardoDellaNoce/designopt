# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check DIRECT constraint observations and stop signals across the Python binding."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, PointBounds, dividing_rectangles
from designoptrs.contracts import DividingRectanglesIteration, FloatArray


class DividingRectanglesTests(unittest.TestCase):
    """Exercise the standalone solver with scalar and batched callbacks."""

    def test_only_complete_center_evidence_supports_a_gap(self) -> None:
        """The barrier skips two infeasible objectives while the auxiliary policy observes them."""
        bounds = PointBounds([0.0], [6.0])

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            return [ConstraintResiduals([4.0 - x]) for x in points[:, 0]]

        for policy in ("barrier", "auxiliary-function"):
            result = dividing_rectangles(
                lambda points: points[:, 0],
                bounds,
                constraints=residuals,
                vectorized=True,
                options={
                    "constraint_handling": policy,
                    "max_iterations": 1,
                    "lipschitz_constant": 1.0,
                    "gap_tolerance": 5.0,
                    "retain_trials": True,
                },
            )
            witness = result["final_constraints"]
            assert witness is not None
            np.testing.assert_array_equal(witness.inequality, [-1.0])
            self.assertEqual(result["counts"]["constraints"], 3)
            self.assertEqual(result["objective_value"], 5.0)
            trials = result["history"][0]["trial_objectives"]
            if policy == "barrier":
                self.assertEqual(result["counts"]["objective"], 1)
                self.assertIsNone(result["lower_bound"])
                self.assertIsNone(result["gap"])
                self.assertFalse(result["success"])
                np.testing.assert_array_equal(trials, [np.inf, 5.0])
            else:
                self.assertEqual(result["counts"]["objective"], 3)
                self.assertEqual(result["lower_bound"], 0.0)
                self.assertEqual(result["gap"], 5.0)
                self.assertEqual(result["status"], "optimal")
                np.testing.assert_array_equal(trials, [1.0, 5.0])

    def test_progress_exception_reaches_the_caller(self) -> None:
        """The caller receives the original exception even without retained history."""

        def stop(record: DividingRectanglesIteration) -> bool:
            np.testing.assert_array_equal(
                record["potentially_optimal_centers"], [[3.0]]
            )
            self.assertEqual(record["rectangle_count"], 3)
            raise RuntimeError("interrupt rectangle selection")

        with self.assertRaisesRegex(RuntimeError, "interrupt rectangle selection"):
            dividing_rectangles(
                lambda point: float(point[0]),
                PointBounds([0.0], [6.0]),
                options={"retain_history": False},
                progress=stop,
            )
