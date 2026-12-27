"""Exercise stochastic ranking with vectorized objectives and constraint observations."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, optimize_population_domain
from designoptrs.contracts import FloatArray


class StochasticRankingParents(unittest.TestCase):
    """Keep parent selection separate from feasible observation retention."""

    def test_infeasible_first_parent_does_not_replace_the_feasible_incumbent(self) -> None:
        """Pure objective comparisons select A first while the solver returns B."""
        batches: list[int] = []

        def residuals(rows: FloatArray) -> list[ConstraintResiduals]:
            """Record a full batch and require the first coordinate to reach three."""
            batches.append(len(rows))
            return [ConstraintResiduals([3.0 - x]) for x in rows[:, 0]]

        initial = np.array([[1.0], [3.0], [4.0]])
        result = optimize_population_domain(
            "stochastic-ranking-evolution-strategy",
            lambda rows: rows[:, 0] ** 2,
            DesignBox([0.0], [5.0]),
            initial=initial,
            constraints=residuals,
            inequality_tolerances=[0.0],
            seed=1,
            vectorized=True,
            options={
                "population": {"population_size": 3, "max_iterations": 1},
                "variant": "sres",
                "parent_count": 2,
                "objective_probability": 1.0,
            },
        )
        self.assertEqual(batches, [3, 3])
        self.assertEqual(result["counts"]["constraints"], 6)
        np.testing.assert_array_equal(result["point"], [3.0])
        self.assertTrue(result["feasible"])
        self.assertFalse(result["success"])
        step = result["history"][0]
        details = step["details"]
        assert details is not None and details["kind"] == "stochastic-ranking-evolution-strategy"
        self.assertEqual(details["selected_indices"], [0, 1])
        np.testing.assert_array_equal(details["starting_population"], initial)
        self.assertEqual(details["step_sizes"].shape, initial.shape)
        assert step["population"] is not None
        expected = [max(0.0, 3.0 - row["point"][0]) for row in step["population"]]
        np.testing.assert_allclose(details["ranking_violation"], expected)

    def test_invalid_controls_fail_before_evaluation(self) -> None:
        """An unknown field or a Boolean probability must never reach the model."""
        def unexpected(point: FloatArray) -> float:
            """Fail if invalid controls allow an evaluation."""
            self.fail(f"Unexpected objective call at {point}")

        for error, options in ((ValueError, {"variant_name": "sres"}), (TypeError, {"objective_probability": True})):
            with self.assertRaises(error):
                optimize_population_domain(
                    "stochastic-ranking-evolution-strategy", unexpected,
                    DesignBox([0.0], [5.0]), options=options,  # type: ignore[arg-type]
                )
