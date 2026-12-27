# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Subplex batch callbacks and evidence through the Python binding."""

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, DesignBox, subplex
from designoptrs.contracts import FloatArray, SubplexIteration


class SubplexTests(unittest.TestCase):
    """Cover native Subplex callback and result conversions."""

    def test_batch_merit_and_progress(self) -> None:
        """A progress stop preserves the accepted residuals and the full cycle record."""
        batches: list[int] = []

        def objective(points: FloatArray) -> FloatArray:
            batches.append(len(points))
            return points.sum(axis=1)

        def constraints(points: FloatArray) -> list[ConstraintResiduals]:
            return [ConstraintResiduals([x[0] + 1.0]) for x in points]

        def stop(cycle: SubplexIteration) -> bool:
            self.assertEqual(cycle["subspaces"], [[0, 1]])
            cycle["point"][:] = 1.0
            return True

        result = subplex(
            objective,
            [0.0, 0.0],
            DesignBox([0.0, 0.0], [1.0, 1.0]),
            constraints=constraints,
            options={
                "initial_step": 0.125,
                "step_tolerance": 1.0,
                "retain_evaluations": True,
                "evaluation": {"inequality_merit_weight": 2.0},
            },
            vectorized=True,
            progress=stop,
        )
        self.assertIn(2, batches)
        self.assertEqual(result["counts"]["objective"], sum(batches))
        self.assertEqual(result["counts"]["constraints"], sum(batches))
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["objective_value"], 2.0)
        self.assertIsInstance(result["final_constraints"], ConstraintResiduals)
        cycle = result["history"][0]
        np.testing.assert_array_equal(cycle["point"], [0.0, 0.0])
        np.testing.assert_array_equal(cycle["steps"], [0.125, 0.125])
        evaluation = cycle["evaluation"]
        assert evaluation is not None
        self.assertIsInstance(evaluation["constraints"], ConstraintResiduals)

    def test_progress_exception(self) -> None:
        """The binding must propagate a progress exception instead of reporting a stop."""

        def fail(_: SubplexIteration) -> bool:
            raise RuntimeError("cycle interrupted")

        with self.assertRaisesRegex(RuntimeError, "cycle interrupted"):
            subplex(lambda x: float(x[0]), [0.0], DesignBox([0.0], [1.0]), progress=fail)
