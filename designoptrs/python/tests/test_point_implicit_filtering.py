# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the implicit filtering evidence and accepted constraint observation."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import ConstraintResiduals, PointBounds, implicit_filtering
from designoptrs.contracts import FloatArray, ImplicitFilteringIteration


class ImplicitFilteringTests(unittest.TestCase):
    """Exercise Python callbacks and the native result conversion."""

    def test_progress_can_stop_on_the_final_stencil(self) -> None:
        """A complete stencil reaches progress before the convergence decision."""
        observed: list[ImplicitFilteringIteration] = []

        def stop(record: ImplicitFilteringIteration) -> bool:
            observed.append(record)
            return True

        result = implicit_filtering(
            lambda x: float(x[0] ** 2),
            [0.0],
            PointBounds([-1.0], [1.0]),
            options={"minimum_scale": 0.125, "retain_stencil": True},
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertTrue(observed[0]["stencil_failure"])
        np.testing.assert_array_equal(observed[0]["stencil_points"], [[-0.25], [0.25]])
        np.testing.assert_array_equal(
            result["history"][0]["stencil_objectives"], [0.0625, 0.0625]
        )

    def test_denied_trial_keeps_the_accepted_residual(self) -> None:
        """An interrupted line search returns the accepted sample and its merit terms."""
        calls: list[int] = []

        def residuals(points: FloatArray) -> list[ConstraintResiduals]:
            calls.append(len(points))
            return [ConstraintResiduals([x - len(calls)]) for x in points[:, 0]]

        result = implicit_filtering(
            lambda points: points[:, 0] ** 2,
            [0.5],
            PointBounds([0.0], [1.0]),
            constraints=residuals,
            options={"max_evaluations": 7, "evaluation": {"inequality_lagrange": 0.5}},
            vectorized=True,
        )
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["counts"]["total"], 7)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(result["objective_value"], 0.375**2 - 0.5 * 1.625)
        witness = result["final_constraints"]
        assert witness is not None
        np.testing.assert_array_equal(witness.inequality, [-1.625])
