# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check active-set evidence and model ownership through the Python interface."""

import unittest

import designoptrs as opt
import numpy as np
from designoptrs.contracts import LinearLeastSquaresIteration


class LinearFitTests(unittest.TestCase):
    """Verify both linear solvers and their shared progress and model interfaces."""

    def test_bounded_fit_retains_the_model_and_bound_contact(self) -> None:
        """A bound hit at index zero must survive history conversion and array copies."""
        fit = opt.bounded_least_squares(
            A=[[1, 1], [1, 0]],
            b=[5, 4],
            lower=[0, 0],
            upper=[2, np.inf],
            options={"max_iterations": 2, "history_stride": 3, "tolerance": 1e-9},
        )
        self.assertEqual(fit["status"], "optimal")
        self.assertEqual(fit["history"][0]["blocking_variable"], 0)
        self.assertIsNone(fit["history"][1]["blocking_variable"])
        self.assertEqual(fit["counts"]["subproblems"], 2)
        np.testing.assert_allclose(fit["point"], [2, 3])
        model = fit["model"]
        self.assertIsInstance(model, opt.LinearLeastSquares)
        model.matrix.fill(0)
        np.testing.assert_allclose(model.objective(fit["point"]), [2])
        copy = opt.LinearLeastSquares(model.matrix, model.rhs, model.bounds)
        np.testing.assert_allclose(copy.objective([[2, 1], [2, 3]]), [4, 2])

    def test_nonnegative_progress_observes_an_optimum_without_history(self) -> None:
        """A stop request overrides success but keeps the checked sign evidence."""

        def stop(step: LinearLeastSquaresIteration) -> bool:
            self.assertEqual(step["entering_variable"], 0)
            step["point"].fill(0)
            return True

        fit = opt.nonnegative_least_squares(
            [[1]], [3], options={"history_limit": 0}, progress=stop
        )
        self.assertEqual(fit["status"], "stopped")
        self.assertTrue(fit["kkt_satisfied"])
        self.assertFalse(fit["success"])
        self.assertEqual(fit["history"], [])
        np.testing.assert_array_equal(fit["point"], [3])

    def test_failed_checks_preserve_unavailable_evidence_and_exceptions(self) -> None:
        """Keep an overflow distinct from a passing check or an invalid callback."""
        fit = opt.nonnegative_least_squares([[1e308]], [-2])
        self.assertIsNone(fit["kkt_violation"])
        self.assertFalse(fit["success"])

        def fail(step: LinearLeastSquaresIteration) -> bool:
            raise RuntimeError(f"stop at {step['iteration']}")

        with self.assertRaisesRegex(RuntimeError, "stop at 1"):
            opt.bounded_least_squares([[1]], [3], [0], [1], progress=fail)
