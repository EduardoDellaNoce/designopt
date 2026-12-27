# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check robust least-squares options and results through the native Python binding."""

import unittest
from typing import Literal

import numpy as np

from designoptrs import optimize_least_squares


class RobustResidualTests(unittest.TestCase):
    """Verify that both solvers receive the common loss controls."""

    def test_loss_cost_and_counts(self) -> None:
        """A reduced budget preserves cost and count evidence for the observed design."""
        methods: tuple[Literal["gauss-newton", "levenberg-marquardt"], ...] = (
            "gauss-newton", "levenberg-marquardt"
        )
        for method in methods:
            result = optimize_least_squares(
                method,
                lambda x: x - np.array([0.0, 0.0, 6.0]),
                [2.0],
                jacobian=lambda x: np.ones((3, 1)),
                options={"common": {"loss": "huber", "loss_scale": 2.0, "max_evaluations": 1}},
            )
            self.assertEqual(result["status"], "max_evaluations")
            self.assertEqual(result["objective_value"], 10.0)
            self.assertEqual(result["inlier_count"], 2)
            self.assertEqual(result["outlier_count"], 1)
            norm = result["gradient_norm"]
            assert norm is not None
            self.assertAlmostEqual(norm, 2.0)
        empty = optimize_least_squares(
            "gauss-newton", lambda x: x, [2.0], options={"common": {"max_evaluations": 0}}
        )
        self.assertIsNone(empty["inlier_count"])
        self.assertIsNone(empty["outlier_count"])

    def test_invalid_scale_and_underflow(self) -> None:
        """The binding preserves scale and row weight errors."""
        with self.assertRaisesRegex(ValueError, "loss_scale"):
            optimize_least_squares(
                "gauss-newton", lambda x: x, [2.0], options={"common": {"loss_scale": 0.0}}
            )
        with self.assertRaisesRegex(ValueError, "underflowed"):
            optimize_least_squares(
                "gauss-newton", lambda x: x, [2.0],
                options={"common": {"loss": "arctan", "loss_scale": 1e-200}},
            )
