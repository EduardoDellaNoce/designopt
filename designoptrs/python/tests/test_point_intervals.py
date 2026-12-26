# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalar conversion and Hessian evidence at the native Python boundary."""

import unittest

import designoptrs as opt
import numpy as np
from designoptrs.contracts import FloatArray


class PointIntervals(unittest.TestCase):
    """Keep the native interval guarantee through Python expressions and callbacks."""

    def test_interval_arithmetic_preserves_evidence(self) -> None:
        """A true guarantee needs exact scalar conversion and verified operations."""
        x = opt.Interval(-1, np.float64(2))
        bounds = opt.hessian_eigenvalue_bounds([[12 * x**2 - 2]], dimension=1)
        self.assertIsInstance(bounds, opt.HessianBounds)
        self.assertTrue(bounds.bound_rigorous)
        self.assertLessEqual(bounds.lower, -2)
        self.assertGreaterEqual(bounds.upper, 46)
        self.assertFalse((1 - x.sin()).bound_rigorous)
        self.assertFalse((1 / x).bound_rigorous)
        self.assertFalse((opt.Interval(0, 1, bound_rigorous=False) + 1).bound_rigorous)
        for value in (2**53 + 1, np.uint64(2**64 - 1)):
            with self.assertRaisesRegex(ValueError, "representable"):
                x + value  # type: ignore[operator]
        with self.assertRaisesRegex(ValueError, "binary64"):
            opt.Interval(0, 2**1024)
        with self.assertRaises(TypeError):
            opt.Interval(True, 1)
        with self.assertRaisesRegex(ValueError, "dimension"):
            opt.hessian_eigenvalue_bounds([[x]], dimension=2)

    def test_estimation_retains_failed_columns_and_callback_exceptions(self) -> None:
        """One vectorized batch gives one unverified range per output column."""
        batches: list[FloatArray] = []

        def values(points: FloatArray) -> FloatArray:
            batches.append(points)
            x = points[:, 0]
            return np.column_stack((x**2, np.full_like(x, np.nan)))

        first, failed = opt.estimate_hessian_bounds(values, [-1], [1])
        self.assertEqual([batch.shape for batch in batches], [(3, 1)])
        self.assertAlmostEqual(first.lower, 2)
        self.assertFalse(first.bound_rigorous)
        self.assertFalse(failed.bound_rigorous)
        self.assertEqual(failed.lower, -np.inf)

        def denied(points: FloatArray) -> FloatArray:
            raise LookupError(f"Denied {len(points)} rows")

        with self.assertRaisesRegex(LookupError, "Denied 3 rows"):
            opt.estimate_hessian_bounds(denied, [-1], [1])
