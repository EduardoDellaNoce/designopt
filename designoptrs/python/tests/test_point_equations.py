# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect square equation evidence and progress through the Python interface."""

import unittest

import numpy as np

from designoptrs import PointBounds, powell_hybrid
from designoptrs.contracts import FloatArray, PowellHybridIteration


class EquationTests(unittest.TestCase):
    """Check Powell hybrid trials and residual row accounting."""

    def test_progress_can_stop_at_a_root(self) -> None:
        """A callback can edit its copy without changing the retained observation."""

        def stop(trial: PowellHybridIteration) -> bool:
            self.assertTrue(trial["step_accepted"])
            self.assertIsNone(trial["jacobian"])
            trial["point"][:] = 99
            return True

        result = powell_hybrid(
            lambda x: x - 1.0,
            [0.0],
            jacobian=lambda x: np.eye(x.size),
            options={"common": {"max_iterations": 1, "retain_derivatives": False}},
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["residual_norm"], 0.0)
        np.testing.assert_array_equal(result["point"], [1.0])
        np.testing.assert_array_equal(result["history"][0]["point"], [1.0])

    def test_stationarity_requires_budget_for_a_fresh_check(self) -> None:
        """Only a completed bounded Jacobian sweep can establish residual stationarity."""
        for limit, status in [(4, "max_evaluations"), (6, "residual_stationary")]:
            with self.subTest(limit=limit):
                result = powell_hybrid(
                    lambda x: x - 1.0,
                    [0.0],
                    bounds=PointBounds([0.0], [0.25]),
                    evaluation_budget=limit,
                    options={"restart_after": 1, "common": {"max_evaluations": 7}},
                )
                self.assertEqual(result["status"], status)
                self.assertFalse(result["success"])
                self.assertEqual(result["counts"]["objective"], limit)
                self.assertEqual(result["counts"]["gradient"], 2)
                self.assertEqual(result["gradient_norm"], None if limit == 4 else 0.0)
                np.testing.assert_array_equal(result["final_residuals"], [-0.75])

    def test_callback_exception_preserves_the_original_error(self) -> None:
        """A residual callback failure must not become a numerical stop."""

        def fail(point: FloatArray) -> FloatArray:
            raise RuntimeError(f"unavailable at {point[0]}")

        with self.assertRaisesRegex(RuntimeError, "unavailable at 1"):
            powell_hybrid(fail, [1.0])
