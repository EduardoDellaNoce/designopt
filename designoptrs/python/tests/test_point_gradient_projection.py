"""Verify Rosen gradient projection on a curved equality through the Python binding."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, optimize_constrained


class GradientProjectionTests(unittest.TestCase):
    """Check how the projection and the correction appear in the step record."""

    def test_restore_tangent_to_circle(self) -> None:
        """A tangent trial leaves the unit circle and requires restoration before acceptance."""
        for limit in (0, 8):
            result = optimize_constrained(
                "gradient-projection",
                lambda x: float(-np.sum(x)),
                lambda x: ConstraintResiduals(equality=[x @ x - 1.0]),
                [0.0, 1.0],
                DesignBox([-3.0, -3.0], [3.0, 3.0]),
                equality_tolerances=[1e-6],
                options={
                    "max_backtracks": 0,
                    "max_restorations": limit,
                    "retain_derivatives": False,
                },
                callbacks={
                    "gradient": lambda x: -np.ones(2),
                    "jacobian": lambda x: (np.empty((0, 2)), 2.0 * x[None, :]),
                },
            )
            if limit == 0:
                self.assertEqual(result["status"], "no_feasible_step")
                self.assertEqual(result["n_iterations"], 0)
                continue
            self.assertTrue(result["success"], result["message"])
            record = result["history"][0]
            self.assertIsNone(record["linearization"])
            step = record["gradient_projection"]
            assert step is not None and step["direction"] is not None
            np.testing.assert_allclose(step["direction"], [1.0, 0.0], atol=1e-12)
            self.assertGreater(step["restorations"], 0)
            np.testing.assert_allclose(step["step"], record["point"] - [0.0, 1.0])
            kkt = result["kkt"]
            assert kkt is not None
            np.testing.assert_allclose(kkt["equality_multipliers"], [np.sqrt(0.5)])
