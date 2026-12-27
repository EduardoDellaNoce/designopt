# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check secant evidence and callback copies through the native Python binding."""

import unittest

import numpy as np

from designoptrs import broyden
from designoptrs.contracts import BroydenIteration, FloatArray


class BroydenTests(unittest.TestCase):
    """Check the native Broyden options and the returned records."""

    def test_inverse_update_and_progress_copy(self) -> None:
        """Mutating the progress record cannot alter the accepted point or model."""
        calls: list[int] = []

        def residual(x: FloatArray) -> FloatArray:
            self.assertEqual(x.shape, (2,))
            return x - 1 + np.array([0.5, 0.0]) * x**2

        def stop(record: BroydenIteration) -> bool:
            calls.append(record["iteration"])
            record["point"][:] = -1.0
            return len(calls) == 2

        result = broyden(
            residual,
            [0.0, 0.0],
            jacobian=lambda x: np.diag([1 + x[0], 1.0]),
            progress=stop,
            options={
                "common": {"history_limit": 1},
                "update": "bad",
                "max_backtracks": 0,
                "initial_allowance": 0.2,
                "sufficient_decrease": 1e-3,
                "update_tolerance": 0.0,
            },
        )
        self.assertEqual(calls, [1, 2])
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(len(result["history"]), 1)
        second = result["history"][0]
        self.assertEqual(second["update"], "bad")
        self.assertEqual(second["allowance"], 0.1)
        np.testing.assert_allclose(second["point"], [8 / 13, 1.0])
        assert second["model"] is not None
        np.testing.assert_allclose(second["model"], [[10 / 13, -2 / 13], [0.0, 1.0]])
        self.assertIsNone(result["gradient_norm"])

    def test_budget_stops_during_jacobian(self) -> None:
        """An interrupted numerical sweep keeps the initial observation only."""
        result = broyden(
            lambda x: x + 1,
            [0.0],
            evaluation_budget=2,
            options={"common": {"max_evaluations": 4}},
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["counts"]["objective"], 2)
        self.assertEqual(result["history"], [])
        self.assertIsNone(result["gradient_norm"])
        np.testing.assert_array_equal(result["final_residuals"], [1.0])

    def test_invalid_controls(self) -> None:
        """Reject unknown updates and Boolean backtrack limits before model work."""
        with self.assertRaisesRegex(ValueError, "update"):
            broyden(lambda x: x, [0.0], options={"update": "inverse"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            broyden(lambda x: x, [0.0], options={"max_backtracks": True})
