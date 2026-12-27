# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect bounded direct search controls and evidence in the native bindings."""

import unittest

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    DesignBox,
    nelder_mead,
    pattern_search,
    pattern_search_defaults,
    pattern_search_with_constraints,
)
from designoptrs.contracts import ConstrainedPatternSearchIteration


class DirectSearchTests(unittest.TestCase):
    """Check bounded simplex and pattern search controls."""

    def test_deferred_witness_uses_one_reserved_row(self) -> None:
        """The final constraint check receives the best vertex even at the budget cap."""
        bounds = DesignBox([0.0], [1.0])
        result = nelder_mead(
            lambda x: -float(x[0]),
            [0.0],
            bounds,
            constraints=lambda x: ConstraintResiduals([x[0] - 0.01]),
            options={"defer_constraint_witness": True, "rank_check_interval": 3, "max_evaluations": 3},
        )
        self.assertEqual(result["counts"]["objective"], 2)
        self.assertEqual(result["counts"]["constraints"], 1)
        self.assertIs(result["feasible"], False)
        np.testing.assert_allclose(result["point"], [0.05])
        with self.assertRaisesRegex(ValueError, "rank_check_interval"):
            nelder_mead(lambda x: 0.0, [0.0], bounds, options={"rank_check_interval": 0})

    def test_reuse_skips_a_clipped_repeat(self) -> None:
        """An exact repeat costs no row and stays in the poll history."""
        self.assertIs(pattern_search_defaults()["reuse_poll_values"], False)
        result = pattern_search(
            lambda x: float((x[0] - 0.125) ** 2),
            [0.125],
            DesignBox([0.0], [1.0]),
            options={"reuse_poll_values": True, "initial_mesh_size": 0.25, "max_iterations": 2},
        )
        self.assertEqual(result["history"][1]["n_reused_values"], 1)
        self.assertEqual(result["counts"]["objective"], 4)

    def test_triangular_poll_and_defaults(self) -> None:
        """A triangular poll refines the mesh faster than its frame."""
        options = pattern_search_defaults()
        self.assertEqual(options["poll"], "coordinate")
        self.assertEqual(options["constraint_handling"], "current")
        options.update({"poll": "ltmads", "random_seed": 42, "max_iterations": 2, "initial_mesh_size": 0.25})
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
