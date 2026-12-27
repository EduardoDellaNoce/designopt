# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check multistart batches and nested solver records through the Python binding."""

import unittest

import numpy as np

from designoptrs import DesignBox, multistart
from designoptrs.contracts import FloatArray, MultistartIteration, MultistartOptions


class MultistartTests(unittest.TestCase):
    """Protect the link between selected starts, local runs and distinct candidates."""

    def test_batch_screening_and_progress(self) -> None:
        """A stop after screening keeps repeated runs and a separate list of distinct endpoints."""
        batches: list[int] = []

        def objective(points: FloatArray) -> FloatArray:
            batches.append(len(points))
            return np.square(points[:, 0])

        def stop(batch: MultistartIteration) -> bool:
            np.testing.assert_array_equal(batch["starts"], [[-1.0], [1.0], [-1.0]])
            return True

        result = multistart(
            objective,
            [[-1.5], [-1.0], [1.0], [1.5], [-1.0]],
            DesignBox([-2.0], [2.0]),
            options={
                "start_selection": "mlsl",
                "sigma": 1.0,
                "batch_size": 5,
                "local_solver": "nelder-mead",
                "local_options": {"initial_step": 0.0625, "max_iterations": 0},
            },
            progress=stop,
            vectorized=True,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(batches[0], 5)
        self.assertEqual(result["counts"]["objective"], sum(batches))
        self.assertEqual(result["counts"]["objective_batches"], len(batches))
        self.assertEqual(len(result["local_runs"]), 3)
        self.assertEqual(result["candidate_indices"], [0, 1])
        self.assertIs(result["candidates"][0], result["local_runs"][0])
        self.assertEqual(result["candidates"][0]["result"]["objective_value"], 0.5625)

    def test_recursive_solver_rejected_before_sampling(self) -> None:
        """Reject a nested global solver before reading its recursive options or calling the model."""
        options: MultistartOptions = {"local_solver": "multistart"}
        options["local_options"] = options

        def objective(_: FloatArray) -> float:
            raise AssertionError("unexpected objective call")

        with self.assertRaisesRegex(ValueError, "local_solver"):
            multistart(objective, [0.0], DesignBox([-1.0], [1.0]), options=options)
