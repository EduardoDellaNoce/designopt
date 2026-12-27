# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check dogbox diagnostics and stop requests through the Python binding."""

import unittest

import numpy as np

from designoptrs import PointBounds, optimize_least_squares
from designoptrs.contracts import DogboxIteration


class DogboxTests(unittest.TestCase):
    """Check that the binding preserves the rectangular trust-region evidence."""

    def test_progress_gets_an_independent_trial_with_a_fixed_coordinate(self) -> None:
        """A stop preserves the accepted design even when progress edits its own copy."""

        def stop(trial: DogboxIteration) -> bool:
            self.assertEqual(trial["free_variables"].dtype, np.bool_)
            np.testing.assert_array_equal(trial["free_variables"], [True, False])
            self.assertEqual(trial["gradient_norm"], 2.0)
            self.assertIsNone(trial["jacobian"])
            self.assertIsNone(trial["gradient"])
            self.assertIsNone(trial["search_direction"])
            trial["point"][:] = 99
            return True

        result = optimize_least_squares(
            "dogbox",
            lambda x: x - np.array([2.0, -2.0]),
            [0.0, 1.0],
            bounds=PointBounds([-1.0, 1.0], [1.0, 1.0]),
            jacobian=lambda x: np.eye(2),
            options={
                "initial_radius": 0.25,
                "maximum_radius": 0.375,
                "acceptance_threshold": 0.2,
                "common": {"retain_derivatives": False},
            },
            progress=stop,
        )
        self.assertEqual(result["method"], "dogbox")
        self.assertEqual(result["status"], "stopped")
        self.assertIsNone(result["gradient_norm"])
        np.testing.assert_array_equal(result["point"], [0.25, 1.0])
        first = result["history"][0]
        np.testing.assert_array_equal(first["point"], result["point"])
        self.assertEqual(first["next_trust_radius"], 0.375)
        self.assertEqual(first["jacobian_rank"], 1)

    def test_partial_common_options_keep_one_probe_per_batch(self) -> None:
        """One probe can fit before a two-variable Jacobian exhausts the row budget."""
        result = optimize_least_squares(
            "dogbox",
            lambda x: x,
            [1.0, 1.0],
            options={"common": {"max_evaluations": 2}},
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["counts"]["objective"], 2)
        self.assertIsNone(result["gradient_norm"])
        self.assertFalse(result["history"])
