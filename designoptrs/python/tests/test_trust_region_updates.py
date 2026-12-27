"""Check symmetric rank-one (SR1) models through the native Python interface."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import DesignBox, trust_region
from designoptrs.contracts import TrustRegionIteration


class TrustRegionUpdateTests(unittest.TestCase):
    """Verify the curvature option and both routes for trial evidence."""

    def test_rejection_updates_the_next_model(self) -> None:
        """Progress and history must preserve the inertia tuple and skip decision."""
        seen: list[TrustRegionIteration] = []

        def observe(trial: TrustRegionIteration) -> bool:
            """Record each completed trial."""
            seen.append(trial)
            return False

        result = trust_region(
            lambda x: float(2 * x[0] ** 2),
            [-1.0],
            DesignBox([-5.0], [5.0]),
            options={"hessian": "sr1", "initial_radius": 8.0},
            gradient=lambda x: 4.0 * x,
            progress=observe,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["counts"]["hessian"], 0)
        for first, second in (seen, result["history"]):
            self.assertFalse(first["step_accepted"])
            self.assertIs(first["hessian_update_skipped"], False)
            self.assertIs(second["hessian_update_skipped"], True)
            self.assertEqual(second["hessian_inertia"], (1, 0, 0))
            np.testing.assert_array_equal(second["hessian"], [[4.0]])
