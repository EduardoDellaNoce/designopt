# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check hop decisions and local solve evidence through the Python interface."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, PointBounds, basin_hopping
from designoptrs.contracts import BasinHoppingIteration, FloatArray


class BasinHoppingTests(unittest.TestCase):
    """Distinguish local evidence from the outer search outcome."""

    def test_uphill_hop_keeps_the_best_local_run(self) -> None:
        """An accepted hop changes the current endpoint while the best stays at zero."""
        observed: list[BasinHoppingIteration] = []

        def stop(hop: BasinHoppingIteration) -> bool:
            observed.append(hop)
            return True

        result = basin_hopping(
            lambda x: -float(x[0] ** 2),
            [0.0],
            PointBounds([-1.0], [1.0]),
            constraints=lambda x: ConstraintResiduals([x[0] ** 2]),
            options={
                "local_solver": "limited-memory-bfgs",
                "local_options": {"options": {"max_iterations": 0}},
                "constraint_selection": "scalar-merit",
                "evaluation": {"inequality_merit_weight": 2.0},
                "step_size": 5.0,
                "temperature": 10.0,
                "seed": 7,
                "retain_evaluations": True,
            },
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["best_run_index"], 0)
        self.assertIs(result["best_run"], result["local_runs"][0])
        self.assertTrue(observed[0]["accepted"])
        trial = result["history"][0]["trial_objective_value"]
        self.assertGreater(trial, 0.0)
        self.assertEqual(result["local_runs"][1]["result"]["objective_value"], -trial)
        evaluation = observed[0]["evaluation"]
        assert evaluation is not None
        self.assertEqual(evaluation["objective"], trial)
        witness = result["final_constraints"]
        assert witness is not None
        np.testing.assert_array_equal(witness.inequality, [0.0])

    def test_outer_solver_is_rejected_before_sampling(self) -> None:
        """The local solver cannot recursively start another basin search."""

        def unexpected(point: FloatArray) -> float:
            self.fail(f"unexpected objective call at {point}")

        with self.assertRaisesRegex(ValueError, "local_solver"):
            basin_hopping(
                unexpected,
                [0.0],
                PointBounds([-1.0], [1.0]),
                options={"local_solver": "basin-hopping"},
            )
