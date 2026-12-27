# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Gaussian distribution evidence in the native Python interface."""

import unittest
from typing import Literal

import numpy as np

from designoptrs import DesignBox, optimize_population_domain
from designoptrs.contracts import FloatArray, NaturalEvolutionStrategyOptions


class NaturalEvolutionStrategy(unittest.TestCase):
    """Verify the two distribution shapes and checked options."""

    def test_recorded_mean_and_shape(self) -> None:
        """A vectorized generation records the natural draws in free-coordinate order."""
        mode: Literal["full", "separable"]
        for mode in ("full", "separable"):
            batches: list[int] = []

            def cost(points: FloatArray) -> FloatArray:
                """Return the squared distance to the origin for each sample."""
                batches.append(len(points))
                return np.sum(points**2, axis=1)

            options: NaturalEvolutionStrategyOptions = {
                "covariance": mode,
                "initial_step_size": 0.1,
                "max_iterations": 1,
                "history": {"populations": False},
            }
            result = optimize_population_domain(
                "natural-evolution-strategy",
                cost,
                DesignBox([-1, 2, -1], [1, 2, 1]),
                initial=[[0.5, 2, 0.5]],
                options=options,
                vectorized=True,
                seed=5,
            )
            self.assertEqual(batches, [1, 6])
            self.assertEqual(result["status"], "max_iterations")
            self.assertFalse(result["success"])
            record = result["history"][0]
            self.assertIsNone(record["population"])
            details = record["details"]
            assert details is not None and details["kind"] == "natural-evolution-strategy"
            self.assertEqual(details["free_indices"], [0, 2])
            self.assertEqual(details["natural_samples"].shape, (6, 2))
            self.assertEqual(details["shape_factor"].shape, (2, 2) if mode == "full" else (2,))
            expected = np.eye(2) if mode == "full" else np.ones(2)
            np.testing.assert_array_equal(details["starting_shape_factor"], expected)
            np.testing.assert_array_equal(details["starting_mean"], [0.75, 0.75])
            self.assertAlmostEqual(float(details["utilities"].sum()), 0.0)
            shift = details["utilities"] @ details["natural_samples"]
            np.testing.assert_allclose(details["mean"], 0.75 + 0.1 * shift)

    def test_invalid_covariance(self) -> None:
        """An unknown covariance cannot silently select the full update."""
        with self.assertRaisesRegex(ValueError, "covariance"):
            optimize_population_domain(
                "natural-evolution-strategy",
                lambda x: float(x[0]),
                DesignBox([-1], [1]),
                initial=[[0]],
                options={"covariance": "diagonal"},  # type: ignore[arg-type]
            )
