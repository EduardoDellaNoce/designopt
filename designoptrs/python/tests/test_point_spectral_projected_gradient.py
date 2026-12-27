# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect row accounting and retained spectral search evidence in Python."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, PointBounds, spectral_projected_gradient
from designoptrs.contracts import FloatArray, SpectralProjectedGradientIteration


class SpectralProjectedGradientTests(unittest.TestCase):
    """Check direct callbacks, nested records and a denied final gradient."""

    def test_nonmonotone_trial_reaches_progress_and_history(self) -> None:
        """A callback sees the uphill step and its original constraint observation."""
        steps: list[int] = []

        def observe(record: SpectralProjectedGradientIteration) -> bool:
            steps.append(record["iteration"])
            return len(steps) == 2

        result = spectral_projected_gradient(
            lambda x: float(0.5 * x[0] ** 2 + 3.0 * x[1] ** 2),
            [10.0, 1.0],
            PointBounds.unbounded(2),
            options={"spectral_step": "alternating", "memory": 2, "history_limit": 1},
            gradient=lambda x: x * [1.0, 6.0],
            constraints=lambda x: ConstraintResiduals(inequality=[x[0] - 12.0]),
            progress=observe,
        )
        self.assertEqual(steps, [1, 2])
        self.assertEqual(result["status"], "stopped")
        self.assertIsNone(result["projected_gradient_norm"])
        (step,) = result["history"]
        self.assertAlmostEqual(step["spectral_step"], 34 / 79)
        self.assertEqual(step["reference_value"], 53.0)
        self.assertGreater(step["objective_value"], 24.5)
        search = step["line_search"]
        assert search is not None
        self.assertEqual(search["history"][0]["working_interval"], (0.0, 1.0))
        accepted = search["accepted_evaluation"]
        assert accepted is not None and accepted["constraints"] is not None
        np.testing.assert_array_equal(accepted["point"], result["point"])
        self.assertAlmostEqual(
            accepted["constraints"].inequality[0], result["point"][0] - 12.0
        )

    def test_batched_probes_obey_the_row_cap(self) -> None:
        """A denied final sweep leaves the new point without a gradient norm."""
        batches: list[int] = []

        def objective(points: FloatArray) -> FloatArray:
            batches.append(points.shape[0])
            return 0.5 * points[:, 0] ** 2

        result = spectral_projected_gradient(
            objective,
            [1.0],
            PointBounds([-2.0], [2.0]),
            vectorized=True,
            options={
                "first_derivative_stencil": "three-point",
                "max_evaluations": 4,
                "evaluation_batch_size": None,
                "retain_derivative_records": True,
                "retain_evaluations": False,
            },
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertIsNone(result["projected_gradient_norm"])
        self.assertEqual(batches, [1, 2, 1])
        self.assertEqual(result["counts"]["objective"], sum(batches))
        (step,) = result["history"]
        self.assertIsNone(step["evaluation"])
        gradient_record = step["gradient_record"]
        assert gradient_record is not None
        self.assertEqual(gradient_record["evaluation_points"].shape, (2, 1))
