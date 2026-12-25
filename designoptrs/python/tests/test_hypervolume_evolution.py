# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check survivor selection and constraint evidence through the Python binding."""

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, hypervolume_evolution
from designoptrs.contracts import FloatArray, HypervolumeEvolutionIteration


class HypervolumeEvolution(unittest.TestCase):
    """Check one generation and its progress callback."""

    def test_progress_preserves_observations_and_exclusive_areas(self) -> None:
        """A child replaces the smallest contributor and retains its own residual."""
        batches: list[int] = []
        seen: list[HypervolumeEvolutionIteration] = []
        observations = iter(
            (
                np.array([[0.0, 0.0], [2.0, 6.0], [3.0, 3.0]]),
                np.array([[6.0, 1.0]]),
            )
        )

        def objectives(points: FloatArray) -> FloatArray:
            """Supply a controlled pair of objective batches on integer designs."""
            np.testing.assert_array_equal(points, np.rint(points))
            batches.append(len(points))
            return next(observations)

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            """Mark the parent batch and the single child with distinct residuals."""
            return [ConstraintResiduals([-float(len(points))]) for _ in points]

        def stop(step: HypervolumeEvolutionIteration) -> bool:
            """Request a stop after saving the first completed selection."""
            seen.append(step)
            return True

        result = hypervolume_evolution(
            objectives,
            DesignBox([0.0], [3.0]),
            constraints=residuals,
            inequality_tolerances=[0.0],
            integer_variables=[0],
            options={"population_size": 3, "hypervolume_reference_point": [7.0, 7.0]},
            progress=stop,
            vectorized=True,
        )
        self.assertEqual(batches, [3, 1])
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["budget_exhausted"])
        self.assertEqual(result["counts"]["constraints"], 5)
        self.assertEqual(len(seen), 1)
        for step in (seen[0], result["history"][0]):
            self.assertEqual(step["candidate_indices"], [1, 2, 3])
            self.assertEqual(step["removed_index"], 1)
            areas = step["contributions"]
            child = step["offspring"]
            assert areas is not None and child is not None
            np.testing.assert_array_equal(areas, [1, 9, 2])
            np.testing.assert_array_equal(child["residuals"].inequality, [-1])
        self.assertTrue(result["archive_verification_complete"])
        self.assertEqual(len(result["archive"]), 1)
        np.testing.assert_array_equal(
            result["observed_archive"][0]["residuals"].inequality, [-3]
        )

    def test_empty_sample_is_invalid_before_evaluation(self) -> None:
        """Reject an empty Monte Carlo comparison before invoking the objective."""
        with self.assertRaisesRegex(ValueError, "monte_carlo_samples"):
            hypervolume_evolution(
                lambda x: self.fail("invalid options must prevent evaluation"),
                DesignBox([0.0], [1.0]),
                options={"monte_carlo_samples": 0},
            )
