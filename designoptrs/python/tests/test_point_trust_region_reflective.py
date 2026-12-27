# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reflective steps through the native Python binding."""

import unittest

import numpy as np

from designoptrs import PointBounds, optimize_least_squares
from designoptrs.contracts import TrustRegionReflectiveIteration


class ReflectiveTests(unittest.TestCase):
    """Check trial evidence and interior feasibility at the binding boundary."""

    def test_reflection_and_callback_stop(self) -> None:
        """A reflected trial keeps its own history even if the callback edits its copy."""
        matrix = np.array([[1.0, 1.0], [0.0, 1.0]])

        def stop(trial: TrustRegionReflectiveIteration) -> bool:
            """Inspect the reflected ray and edit only the callback copy."""
            self.assertEqual(trial["step_kind"], "reflected")
            self.assertEqual(trial["bound_penalty"], 0.0)
            trial["point"][:] = 99
            return True

        result = optimize_least_squares(
            "trust-region-reflective",
            lambda x: matrix @ x - [1.0, 2.0],
            [0.0, 0.0],
            bounds=PointBounds([-0.1, -np.inf], [np.inf, np.inf]),
            jacobian=lambda _: matrix,
            options={"initial_radius": 3.0, "subproblem": "exact"},
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["method"], "trust-region-reflective")
        self.assertIsNone(result["gradient_norm"])
        expected = np.array([-0.1, 0.2]) + (6.3 / 13.0) * np.array([1.0, 2.0])
        np.testing.assert_allclose(result["point"], expected)
        trial = result["history"][0]
        np.testing.assert_allclose(trial["point"], expected)
        self.assertAlmostEqual(trial["agreement_ratio"], 1.0)

    def test_interior_and_probe_budget(self) -> None:
        """A partial common option record preserves the one-probe budget boundary."""
        result = optimize_least_squares(
            "trust-region-reflective",
            lambda x: x - 2.0,
            [0.0],
            bounds=PointBounds([0.0], [1.0]),
            options={"subproblem": "two-dimensional", "common": {"max_evaluations": 2}},
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["counts"]["objective"], 2)
        self.assertGreater(result["initial_point"][0], 0.0)
        self.assertIsNone(result["gradient_norm"])
