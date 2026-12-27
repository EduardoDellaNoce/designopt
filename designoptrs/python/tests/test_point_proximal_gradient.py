# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check composite callbacks and proximal operators through the Python interface."""

import unittest
from collections.abc import Callable
from functools import partial

import numpy as np

from designoptrs import (
    PointBounds,
    prox_box,
    prox_l1,
    prox_l2_ball,
    prox_nonnegative,
    proximal_gradient,
)
from designoptrs.contracts import FloatArray, ProximalGradientIteration, ProximalGradientResult


class ProximalGradientTests(unittest.TestCase):
    """Check design rows, progress and stationarity evidence."""

    def test_operator_rows(self) -> None:
        """A single design must become one row and a matrix must keep its shape."""
        bounds = PointBounds([0.0, -1.0], [1.0, 1.0])
        v = [[3.0, -4.0], [0.2, 0.0]]
        np.testing.assert_array_equal(prox_box(v, 1.0, bounds=bounds), [[1.0, -1.0], [0.2, 0.0]])
        np.testing.assert_array_equal(prox_l1(v, 0.5, weight=2.0, bounds=bounds), [[1.0, -1.0], [0.0, 0.0]])
        np.testing.assert_array_equal(prox_nonnegative(v[0], 1.0), [[3.0, 0.0]])
        np.testing.assert_allclose(prox_l2_ball(v[0], 1.0, radius=2.5), [[1.5, -2.0]])
        with self.assertRaises(TypeError):
            prox_l1(v, True)

    def test_progress_at_optimum(self) -> None:
        """The callback can stop at the optimum without changing the saved record."""
        seen: list[int] = []

        def gradient(x: FloatArray) -> FloatArray:
            self.assertEqual(x.shape, (1, 2))
            return x - [3.0, -0.5]

        def stop(row: ProximalGradientIteration) -> bool:
            seen.append(row["iteration"])
            self.assertEqual(row["mapping_norm"], 0.0)
            row["point"][:] = 10.0
            return True

        result = proximal_gradient(
            lambda x: 0.5 * (gradient(x) ** 2).sum(axis=1),
            gradient,
            prox_l1,
            lambda x: np.abs(x).sum(axis=1),
            [[0.0, 0.0]],
            options={"acceleration": "none", "initial_lipschitz": 0.5, "retain_derivatives": False},
            progress=stop,
        )
        self.assertEqual(seen, [1])
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["counts"]["objective"], 3)
        self.assertEqual(result["history"][0]["gradient"].shape, (0,))
        np.testing.assert_array_equal(result["point"], [2.0, 0.0])
        np.testing.assert_array_equal(result["history"][0]["point"], [2.0, 0.0])

    def test_zero_budget(self) -> None:
        """A denied starting row must leave the evidence unavailable."""
        result = proximal_gradient(
            lambda x: self.fail("unexpected objective call"),
            np.zeros_like,
            prox_nonnegative,
            lambda x: np.zeros(len(x)),
            [0.0],
            evaluation_budget=0,
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertIsNone(result["objective_value"])
        self.assertIsNone(result["feasible"])
        self.assertIsNone(result["mapping_norm"])

    def test_lost_shrinkage(self) -> None:
        """Only lost L1 shrinkage becomes unavailable mapping evidence."""
        def solve(prox: Callable[[FloatArray, float], FloatArray]) -> ProximalGradientResult:
            return proximal_gradient(
                lambda x: np.zeros(len(x)),
                np.zeros_like,
                prox,
                lambda x: np.abs(x[:, 0]) * 1e-20,
                [1.0],
            )

        result = solve(partial(prox_l1, weight=1e-20))
        self.assertEqual(result["status"], "numerical_error")
        self.assertEqual(result["mapping_norm"], np.inf)
        self.assertIsNone(result["mapping_threshold"])

        def failed(v: FloatArray, step: float) -> FloatArray:
            raise FloatingPointError("custom callback failure")

        with self.assertRaisesRegex(FloatingPointError, "custom callback failure"):
            solve(failed)
