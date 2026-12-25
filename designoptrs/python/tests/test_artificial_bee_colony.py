# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect colony controls and trial evidence at the native Python boundary."""

import unittest

import numpy as np

from designoptrs import DesignBox, optimize_population_domain
from designoptrs.contracts import FloatArray


class ArtificialBeeColony(unittest.TestCase):
    """Check batched visits and strict control parsing."""

    def test_scout_replacement_follows_two_batches_of_failed_visits(self) -> None:
        """A stalled cycle reports each visit and the source whose failure count resets."""
        batches: list[int] = []

        def plateau(points: FloatArray) -> FloatArray:
            """Record each batch of projected integer designs."""
            batches.append(len(points))
            np.testing.assert_array_equal(points[:, 0], np.rint(points[:, 0]))
            return np.zeros(len(points))

        result = optimize_population_domain(
            "artificial-bee-colony",
            plateau,
            DesignBox([0.0, -1.0], [3.0, 1.0]),
            integer_variables=[0],
            options={"population": {"max_iterations": 1}, "limit": 1},
            vectorized=True,
            seed=12,
        )
        self.assertEqual(batches, [20, 20, 20, 1])
        self.assertEqual(result["counts"]["objective"], sum(batches))
        self.assertEqual(result["status"], "max_iterations")
        details = result["history"][0]["details"]
        assert details is not None and details["kind"] == "artificial-bee-colony"
        self.assertEqual(details["employed_trials"].shape, (20, 2))
        self.assertEqual(details["onlooker_trials"].shape, (20, 2))
        self.assertFalse(any(details["employed_accepted"]))
        self.assertFalse(any(details["onlooker_accepted"]))
        np.testing.assert_allclose(details["onlooker_probabilities"], np.full(20, 0.05))
        failures = 1 + np.bincount(details["onlooker_sources"], minlength=20)
        scout = details["scout_source"]
        assert scout is not None
        self.assertEqual(failures[scout], max(failures))
        failures[scout] = 0
        np.testing.assert_array_equal(details["failures"], failures)

    def test_boolean_limit_is_not_a_failure_count(self) -> None:
        """An invalid limit fails before the objective can run."""
        with self.assertRaises(TypeError):
            optimize_population_domain(
                "artificial-bee-colony",
                lambda point: self.fail("unexpected evaluation"),
                DesignBox([0.0], [1.0]),
                options={"limit": True},
            )
