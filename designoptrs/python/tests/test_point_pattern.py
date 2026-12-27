# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect adaptive pattern-search controls and poll evidence in the native bindings."""

import unittest

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    DesignBox,
    pattern_search,
    pattern_search_defaults,
    pattern_search_with_constraints,
)
from designoptrs.contracts import ConstrainedPatternSearchIteration


class PatternSearchTests(unittest.TestCase):
    """Check both pattern-search entry points."""

    def test_triangular_poll_and_defaults(self) -> None:
        """A triangular poll refines the mesh faster than its frame."""
        options = pattern_search_defaults()
        self.assertEqual(options["poll"], "coordinate")
        self.assertEqual(options["constraint_handling"], "current")
        options.update(poll="ltmads", random_seed=42, max_iterations=2, initial_mesh_size=0.25)
        result = pattern_search(
            lambda x: float(x @ x), [0.0], DesignBox([-1.0], [1.0]), options=options
        )
        last = result["history"][-1]
        self.assertEqual(last["frame_size"], 0.125)
        self.assertEqual(last["mesh_size"], 0.0625)
        self.assertIsNone(last["infeasible_point"])
        self.assertIsNone(last["h_max"])

    def test_progress_receives_barrier_centers(self) -> None:
        """A callback sees the incumbent and barrier limit even without retained history."""

        def stop(record: ConstrainedPatternSearchIteration) -> bool:
            if record["iteration"] < 5:
                return False
            self.assertEqual(record["h_max"], 0.125)
            self.assertEqual(record["frame_size"], 0.25)
            np.testing.assert_array_equal(record["infeasible_point"], [0.375])
            return True

        result = pattern_search_with_constraints(
            lambda x: float(x[0] ** 2),
            [0.0],
            DesignBox([0.0], [1.0]),
            lambda x: ConstraintResiduals([0.5 - x[0]]),
            inequality_tolerances=[0.0],
            options={
                "search": {
                    "poll": "orthomads",
                    "constraint_handling": "progressive-barrier",
                    "initial_mesh_size": 0.125,
                    "complete_poll": True,
                    "retain_history": False,
                }
            },
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["history"], [])
        np.testing.assert_array_equal(result["point"], [0.5])
