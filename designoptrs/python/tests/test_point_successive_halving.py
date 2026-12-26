# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check multi-fidelity objective batches and retained evidence in Python."""

import unittest

import numpy as np

from designoptrs import DesignBox, PointBounds, successive_halving
from designoptrs.contracts import FloatArray, SuccessiveHalvingIteration


class SuccessiveHalvingTests(unittest.TestCase):
    """Cover both multi-fidelity callbacks and the two independent work limits."""

    def test_partial_promotion_keeps_observations_outside_history(self) -> None:
        """A short batch consumes its full charge but cannot trigger the progress callback."""
        calls: list[tuple[int, float]] = []
        seen: list[int] = []

        def objective(points: FloatArray, resource: float) -> FloatArray:
            calls.append((len(points), resource))
            values = points[:, :1] ** 2 + resource
            points[:] = 99.0
            return values

        def observe(rung: SuccessiveHalvingIteration) -> bool:
            seen.append(rung["iteration"])
            self.assertEqual(rung["counts"]["resource"], 9.0)
            rung["values"][:] = -1.0
            return False

        result = successive_halving(
            objective,
            PointBounds([-1.0], [1.0]),
            1.0,
            9.0,
            resource_budget=16.0,
            options={"seed": 7, "max_evaluations": None},
            progress=observe,
        )
        self.assertEqual(calls, [(9, 1.0), (2, 3.0)])
        self.assertEqual(seen, [1])
        self.assertEqual(result["status"], "max_evaluations")
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["counts"]["total"], 11)
        self.assertEqual(result["counts"]["resource"], 15.0)
        self.assertEqual(result["n_iterations"], 1)
        self.assertEqual(len(result["history"]), 1)
        first, partial = result["rungs"]
        self.assertEqual(partial["planned_size"], 3)
        self.assertTrue(np.all(np.abs(first["designs"]) <= 1.0))
        np.testing.assert_array_equal(first["values"], first["designs"][:, 0] ** 2 + 1.0)
        best = np.argsort(first["values"])[:2]
        np.testing.assert_array_equal(partial["designs"], first["designs"][best])
        np.testing.assert_array_equal(result["point"], partial["point"])
        self.assertIsNone(result["objective_value"])
        self.assertIsNotNone(result["initial_rng_state"])

    def test_single_bracket_stops_on_final_callback(self) -> None:
        """A progress stop at both limits must take priority over a budget status."""
        result = successive_halving(
            lambda x, r: x[:, 0] + r,
            DesignBox([2.0], [2.0]),
            1.0,
            4.0,
            evaluation_budget=10,
            options={
                "brackets": "single",
                "n_designs": 6,
                "reduction_factor": 2,
                "max_iterations": 3,
                "history_stride": 2,
                "history_limit": 1,
            },
            progress=lambda rung: rung["resource"] == 4.0,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertFalse(result["budget_exhausted"])
        self.assertEqual(result["objective_value"], 6.0)
        self.assertEqual(result["counts"]["resource"], 16.0)
        self.assertEqual([r["iteration"] for r in result["history"]], [3])
        self.assertEqual([r["planned_size"] for r in result["rungs"]], [6, 3, 1])

    def test_large_planned_size_is_an_exact_integer(self) -> None:
        """A row cap must preserve the exact size of a bracket larger than 64 bits."""
        result = successive_halving(
            lambda x, r: x[:, 0],
            PointBounds([0.0], [1.0]),
            1.0,
            2.0**64,
            evaluation_budget=1,
            options={"reduction_factor": 2},
        )
        self.assertEqual(result["rungs"][0]["planned_size"], 2**64)
        self.assertEqual(result["rungs"][0]["designs"].shape, (1, 1))

    def test_callback_errors_and_invalid_inputs(self) -> None:
        """A malformed objective must fail and a progress exception must propagate unchanged."""
        bounds = PointBounds([0.0], [1.0])

        def fail(rung: SuccessiveHalvingIteration) -> bool:
            raise LookupError(f"rung {rung['iteration']}")

        with self.assertRaisesRegex(ValueError, "objective"):
            successive_halving(lambda x, r: x.T, bounds, 1.0, 3.0)
        with self.assertRaisesRegex(LookupError, "rung 1"):
            successive_halving(lambda x, r: x[:, 0], bounds, 1.0, 3.0, progress=fail)
        with self.assertRaisesRegex(ValueError, "n_designs"):
            successive_halving(lambda x, r: x[:, 0], bounds, 1.0, 3.0, options={"n_designs": 2})
