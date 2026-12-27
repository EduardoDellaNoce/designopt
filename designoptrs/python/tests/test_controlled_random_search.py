# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check simplex trials and evaluation limits in the native Python interface."""

import unittest

import numpy as np

from designoptrs import DesignBox, optimize_population_domain
from designoptrs.contracts import FloatArray


class ControlledRandomSearch(unittest.TestCase):
    """Check trial order and control validation."""

    def test_reflection_and_mutation_keep_their_batch_order(self) -> None:
        """A tied reflection triggers one mutation after the two initial rows."""
        batches: list[FloatArray] = []

        def sphere(points: FloatArray) -> FloatArray:
            """Record the designs that reached the vectorized objective."""
            batches.append(points.copy())
            return points[:, 0] ** 2

        result = optimize_population_domain(
            "controlled-random-search",
            sphere,
            DesignBox([-2.0], [2.0]),
            initial=[[0.0], [1.0]],
            options={"population_size": 2, "evaluation_budget": {"total": 4}},
            vectorized=True,
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertFalse(result["success"])
        self.assertEqual(result["counts"]["objective"], 4)
        self.assertEqual([len(batch) for batch in batches], [2, 1, 1])
        step = result["history"][0]
        details = step["details"]
        assert details is not None and details["kind"] == "controlled-random-search"
        self.assertEqual(details["simplex_indices"], [0, 1])
        np.testing.assert_array_equal(details["starting_population"], batches[0])
        np.testing.assert_array_equal(details["trials"], np.vstack(batches[1:]))
        self.assertEqual(details["trial_objectives"][0], 1.0)
        self.assertLess(details["trial_objectives"][1], 1.0)
        self.assertTrue(details["accepted"])
        population = step["population"]
        assert population is not None
        np.testing.assert_array_equal(population[details["worst_index"]]["point"], batches[2][0])

    def test_unknown_option_precedes_evaluation(self) -> None:
        """A misspelled row limit must fail before the first objective call."""
        with self.assertRaisesRegex(ValueError, "max_evaluationz"):
            optimize_population_domain(
                "controlled-random-search",
                lambda point: self.fail("unexpected evaluation"),
                DesignBox([0.0], [1.0]),
                options={"max_evaluationz": 4},  # type: ignore[arg-type]
            )
