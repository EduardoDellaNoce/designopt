# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check simplicial graph minima and local evidence through the Python interface."""

import unittest
from typing import cast

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    PointBounds,
    simplicial_homology_global_optimization,
    solve,
)
from designoptrs.contracts import FloatArray, SimplicialHomologyIteration, SimplicialHomologyResult


class SimplicialHomologyTests(unittest.TestCase):
    """Keep local results and constrained outer observations separate."""

    def test_outer_merit_and_progress_without_history(self) -> None:
        """A low local objective cannot displace a better penalized vertex."""
        batches: list[int] = []
        grids: list[SimplicialHomologyIteration] = []

        def objective(points: FloatArray) -> FloatArray:
            batches.append(len(points))
            return np.square(points[:, 0] - 1.0)

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            return [ConstraintResiduals([x]) for x in points[:, 0]]

        def stop(grid: SimplicialHomologyIteration) -> bool:
            grids.append(grid)
            return True

        result = simplicial_homology_global_optimization(
            objective,
            np.empty((0, 1)),
            PointBounds([-2.0], [2.0]),
            vectorized=True,
            constraints=residuals,
            inequality_tolerances=[0.0],
            options={
                "initial_subdivisions": 4,
                "stable_iterations": None,
                "local_solver": "nelder-mead",
                "local_options": {"max_iterations": 100},
                "constraint_selection": "scalar-merit",
                "evaluation": {"inequality_merit_weight": 10.0},
                "retain_evaluations": True,
                "retain_history": False,
            },
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["history"], [])
        self.assertEqual(len(grids), 1)
        self.assertEqual(grids[0]["pool_size"], 1)
        np.testing.assert_array_equal(grids[0]["starts"], [[0.0]])
        self.assertIsNotNone(grids[0]["evaluation"])
        self.assertEqual(batches[0], 5)
        self.assertEqual(result["counts"]["objective"], sum(batches))
        self.assertEqual(result["counts"]["objective_batches"], len(batches))
        self.assertEqual(result["counts"]["constraints"], sum(batches))
        self.assertEqual(result["candidate_indices"], [0])
        self.assertIs(result["candidates"][0], result["local_runs"][0])
        value = result["candidates"][0]["result"]["objective_value"]
        assert value is not None
        self.assertAlmostEqual(value, 0.0)
        self.assertEqual(result["objective_value"], 1.0)
        witness = result["final_constraints"]
        assert witness is not None
        np.testing.assert_array_equal(witness.inequality, [0.0])

    def test_workflow_keeps_grid_evidence(self) -> None:
        """Repeated minima leave two candidates and four local runs in the workflow details."""
        result = solve(
            lambda x: float((x[0] ** 2 - 1.0) ** 2),
            [0.0],
            PointBounds([-2.0], [2.0]),
            solver="simplicial-homology",
            options={
                "initial_subdivisions": 4,
                "stable_iterations": 1,
                "history_limit": 1,
                "candidate_tolerance": 0.0,
                "local_options": {"max_iterations": 0},
            },
        )
        self.assertEqual(result["status"], "pool_size_stable")
        self.assertFalse(result["success"])
        self.assertEqual(result["details"]["kind"], "simplicial-homology")
        details = cast(SimplicialHomologyResult, result["details"]["result"])
        self.assertFalse(details["budget_exhausted"])
        self.assertEqual(len(details["history"]), 1)
        self.assertEqual(details["history"][0]["vertex_count"], 9)
        self.assertEqual(len(details["local_runs"]), 4)
        self.assertEqual(details["candidate_indices"], [0, 1])
        self.assertEqual(details["candidates"][0]["result"]["status"], "max_iterations")

    def test_recursive_solver_rejected_before_sampling(self) -> None:
        """Reject a nested grid search before calling the objective."""

        def objective(_: FloatArray) -> float:
            raise AssertionError("unexpected objective call")

        with self.assertRaisesRegex(ValueError, "local_solver"):
            simplicial_homology_global_optimization(
                objective,
                [0.0],
                PointBounds([-2.0], [2.0]),
                options={"local_solver": "simplicial-homology"},
            )
