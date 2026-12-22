"""Exercise the native feasible direction solver through the Python binding."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, optimize_constrained
from designoptrs.contracts import ConstrainedIteration


class FeasibleDirectionsTests(unittest.TestCase):
    """Check optional derivatives, bound-only starts and direction evidence."""

    def test_derivatives_and_progress_reach_the_first_direction(self) -> None:
        """A callback sees the analytic direction even when the solver retains no history."""
        observed: list[ConstrainedIteration] = []

        def stop(record: ConstrainedIteration) -> bool:
            observed.append(record)
            return True

        result = optimize_constrained(
            "feasible-directions",
            lambda x: float(-x[0]),
            lambda x: ConstraintResiduals([x[0] + x[1]]),
            [0.0, 0.0],
            DesignBox([-3.0, -3.0], [3.0, 3.0]),
            callbacks={
                "gradient": lambda x: np.array([-1.0, 0.0]),
                "jacobian": lambda x: (np.array([[1.0, 1.0]]), np.empty((0, 2))),
            },
            options={
                "common": {"history_limit": 0},
                "variant": "zoutendijk",
                "push_off_factors": 2.0,
                "retain_evaluations": False,
            },
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["history"], [])
        self.assertEqual(result["counts"]["analytic_gradient"], 1)
        self.assertEqual(result["counts"]["analytic_constraint_jacobian"], 1)
        self.assertEqual(len(observed), 1)
        step = observed[0]["feasible_directions"]
        assert step is not None
        self.assertIsNone(step["evaluation"])
        np.testing.assert_allclose(step["direction"], [1 / 3, -1.0])

    def test_bound_only_solution_keeps_both_checks(self) -> None:
        """The upper bound blocks further progress without a residual callback."""
        result = optimize_constrained(
            "feasible-directions",
            lambda x: float(-x[0]),
            None,
            [1.0],
            DesignBox([0.0], [1.0]),
        )
        self.assertTrue(result["success"], result["message"])
        last = result["history"][-1]
        step = last["feasible_directions"]
        lp = last["program_result"]
        evidence = result["stationarity_evidence"]
        assert step is not None and lp is not None and evidence is not None
        self.assertIsNone(step["epsilon"])
        self.assertEqual(step["step_size"], 0.0)
        self.assertEqual(lp["status"], "optimal")
        self.assertTrue(evidence["stationary"])
