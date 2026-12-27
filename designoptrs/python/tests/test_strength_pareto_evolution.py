# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check strength Pareto evolution through the native Python interface."""

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, strength_pareto_evolution
from designoptrs.contracts import FloatArray, StrengthParetoEvolutionIteration


class StrengthParetoEvolution(unittest.TestCase):
    """Check fitness records and independent archive verification."""

    def test_pool_and_mating_parents_keep_their_own_residuals(self) -> None:
        """A callback stop retains the original pool when verification is disabled."""
        batches: list[int] = []

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            """Record the integer input rows of each evaluation."""
            batches.append(len(points))
            np.testing.assert_array_equal(points, np.rint(points))
            return [ConstraintResiduals([row[0] - 1]) for row in points]

        def stop(step: StrengthParetoEvolutionIteration) -> bool:
            """Check retained evidence before the solver returns."""
            pool = step["pool"]
            assert pool is not None
            self.assertEqual(len(pool), 5)
            for candidate in pool:
                self.assertEqual(candidate["residuals"].inequality[0], candidate["point"][0] - 1)
            return True

        result = strength_pareto_evolution(
            lambda x: np.hstack((x, x)),
            DesignBox([0.0], [2.0]),
            initial=[[0.2], [1.2], [2.0]],
            integer_variables=[0],
            constraints=residuals,
            inequality_tolerances=[0.0],
            options={"population_size": 3, "archive_size": 2, "retain_pool": True},
            verify_final_archive=False,
            progress=stop,
            vectorized=True,
        )
        self.assertEqual(batches, [3, 3])
        self.assertEqual(result["counts"]["constraints"], 6)
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["archive_verification_complete"])
        self.assertFalse(result["verify_final_archive"])
        self.assertEqual(len(result["archive"]), 1)
        self.assertEqual(len(result["final_population"] or []), 2)
        self.assertEqual(len(result["history"][0]["strength"] or []), 5)

    def test_zero_budget_and_callback_errors(self) -> None:
        """A denied evaluation must not call the objective or hide an admitted exception."""
        bounds = DesignBox([0.0], [1.0])

        def fail(point: FloatArray) -> FloatArray:
            """Reject each admitted call with a distinctive exception."""
            raise LookupError("model unavailable")

        result = strength_pareto_evolution(fail, bounds, options={"evaluation_budget": {"total": 0}})
        self.assertEqual(result["status"], "max_evaluations")
        self.assertIsNone(result["feasible"])
        self.assertFalse(result["success"])
        with self.assertRaisesRegex(LookupError, "model unavailable"):
            strength_pareto_evolution(fail, bounds)
        with self.assertRaisesRegex(ValueError, "unknown"):
            strength_pareto_evolution(fail, bounds, options={"unknown": True})  # type: ignore[arg-type]
