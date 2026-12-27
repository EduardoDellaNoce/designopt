# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check block and local run evidence through the Python interface."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, PointBounds, simulated_annealing, solve
from designoptrs.contracts import FloatArray, SimulatedAnnealingIteration


class SimulatedAnnealingTests(unittest.TestCase):
    """Exercise progress, constrained evaluation and separate solver records."""

    def test_progress_reports_reannealing_without_history(self) -> None:
        """Progress receives every complete block even when retention is off."""
        observed: list[SimulatedAnnealingIteration] = []

        def observe(block: SimulatedAnnealingIteration) -> bool:
            observed.append(block)
            return False

        result = simulated_annealing(
            lambda x: float(x[0] ** 2),
            [1.0],
            PointBounds([1.0], [1.0]),
            options={
                "visiting": "cauchy",
                "schedule": "geometric",
                "initial_temperature": 4.0,
                "cooling_rate": 0.5,
                "reanneal_ratio": 0.4,
                "max_reanneals": 1,
                "block_size": 1,
                "retain_history": False,
            },
            progress=observe,
        )
        self.assertEqual([b["temperature"] for b in observed], [4, 2, 4, 2])
        self.assertEqual([b["iteration"] for b in observed if b["reannealed"]], [3])
        self.assertEqual(result["history"], [])
        self.assertEqual(result["status"], "evaluations_completed")
        self.assertFalse(result["success"])
        self.assertFalse(result["budget_exhausted"])
        self.assertEqual(result["initial_rng_state"]["word_pos"], 0)

    def test_workflow_row_limit_takes_precedence_over_schedule_completion(self) -> None:
        """The last trial completes cooling and can also consume the last row."""
        for cap, status in [(5, "max_evaluations"), (6, "evaluations_completed")]:
            result = solve(
                lambda x: float(x[0] ** 2),
                [1.0],
                PointBounds([1.0], [1.0]),
                solver="simulated-annealing",
                options={
                    "initial_temperature": 4.0,
                    "cooling_rate": 0.5,
                    "reanneal_ratio": 0.4,
                    "max_reanneals": 1,
                    "block_size": 1,
                },
                evaluation_budget=cap,
            )
            self.assertEqual(result["counts"]["objective"], 5)
            self.assertEqual(result["status"], status)
            self.assertFalse(result["success"])
            self.assertEqual(result["details"]["kind"], "simulated-annealing")
            assert result["details"]["result"] is not None
            self.assertEqual(result["details"]["result"]["status"], status)

    def test_outer_merit_decides_whether_to_keep_the_local_endpoint(self) -> None:
        """A lower raw objective can give a worse outer merit."""
        def constraints(points: FloatArray) -> list[ConstraintResiduals]:
            return [ConstraintResiduals([x - 1.0]) for x in points[:, 0]]

        result = simulated_annealing(
            lambda points: points[:, 0] ** 2,
            [1.0],
            PointBounds([0.0], [1.0]),
            constraints=constraints,
            vectorized=True,
            options={
                "max_iterations": 1,
                "block_size": 1,
                "step_scale": 0.025,
                "evaluation": {"inequality_lagrange": -1.5},
                "local_solver": "nelder-mead",
                "local_options": {"max_iterations": 100},
                "retain_evaluations": True,
            },
        )
        run = result["local_runs"][0]
        self.assertEqual(run["result"]["status"], "converged")
        np.testing.assert_array_equal(result["point"], run["start"])
        x = result["point"][0]
        self.assertAlmostEqual(result["objective_value"], x * x - 1.5 * (x - 1.0))
        witness = result["final_constraints"]
        assert witness is not None
        np.testing.assert_array_equal(witness.inequality, [x - 1.0])
        self.assertIsNotNone(result["history"][0]["evaluation"])
        self.assertEqual(result["counts"]["total"], run["counts"]["total"] + 6)
