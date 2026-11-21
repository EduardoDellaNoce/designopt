"""Protect native bounded derivative conventions, stable stationarity, and guarded curvature signals."""

import unittest

import numpy as np

from designoptrs import (
    DesignBox, PointBounds, damped_bfgs_hessian_update, bfgs_inverse_update, bfgs_inverse_update_with_record,
    finite_difference_gradient, finite_difference_hessian, finite_difference_jacobian,
    finite_difference_gradient_and_hessian, fletcher_reeves_coefficient, is_negligible_step,
    objective_change_within_tolerance, projected_gradient_norm,
)
from designoptrs.contracts import FloatArray


class NativeOptimizationUtilityBehavior(unittest.TestCase):
    """Check mathematical outputs and original callback failures at public utility boundaries."""

    def test_bounded_derivatives_reuse_known_centers_and_preserve_fixed_coordinates(self) -> None:
        """Native finite differences stay inside the box and return the correct response/variable orientation."""
        calls = 0
        bounds = DesignBox([0.0, 2.0], [1.0, 2.0])

        def scalar(point: FloatArray) -> float:
            """Count a bounded quadratic observation and mutate only its owned callback copy."""
            nonlocal calls
            calls += 1
            self.assertTrue(bounds.contains(point.reshape(1, -1))[0])
            value = float(point[0] ** 2)
            point[:] = 999.0
            return value

        gradient = finite_difference_gradient(scalar, [0.25, 2.0], bounds, value_at_point=0.0625)
        np.testing.assert_allclose(gradient, [0.5, 0.0], atol=1e-7)
        self.assertEqual(calls, 2)
        hessian = finite_difference_hessian(scalar, [0.25, 2.0], bounds, value_at_point=0.0625)
        np.testing.assert_allclose(hessian, [[2.0, 0.0], [0.0, 0.0]], atol=1e-5)

        def vector(point: FloatArray) -> FloatArray:
            """Return two finite responses from each bounded owned point."""
            return np.array([point[0] ** 2, 3.0 * point[0]])

        jacobian = finite_difference_jacobian(vector, [0.25, 2.0], bounds, value_at_point=[0.0625, 0.75])
        np.testing.assert_allclose(jacobian, [[0.5, 0.0], [3.0, 0.0]], atol=1e-7)
        empty = finite_difference_jacobian(lambda point: np.empty(0), [0.25, 2.0], bounds)
        self.assertEqual(empty.shape, (0, 2))

    def test_stationarity_and_curvature_flags_preserve_small_and_rejected_evidence(self) -> None:
        """Large coordinates do not erase a nonzero gradient; unusable secant curvature stays unapplied."""
        bounds = DesignBox([1e16 - 10.0], [1e16 + 10.0])
        self.assertEqual(projected_gradient_norm([1e16], [1.0], bounds), 1.0)
        matrix, applied = bfgs_inverse_update([[1.0]], [1.0], [2.0])
        self.assertTrue(applied)
        np.testing.assert_allclose(matrix, [[0.5]])
        rejected, applied = bfgs_inverse_update([[1.0]], [1.0], [-2.0])
        self.assertFalse(applied)
        np.testing.assert_array_equal(rejected, [[1.0]])
        self.assertEqual(fletcher_reeves_coefficient([2.0], [1.0]), 4.0)
        self.assertEqual(fletcher_reeves_coefficient([2.0], [0.0]), 0.0)

    def test_derivative_exceptions_and_scalar_controls_keep_their_strict_contract(self) -> None:
        """A callback failure keeps identity; Boolean or complex scalar controls cannot coerce silently."""
        sentinel = LookupError("bounded derivative callback failed")

        def failed(point: FloatArray) -> float:
            """Raise the original fixture exception from native scalar differentiation."""
            raise sentinel

        bounds = DesignBox([0.0], [1.0])
        with self.assertRaises(LookupError) as context:
            finite_difference_gradient(failed, [0.5], bounds)
        self.assertIs(context.exception, sentinel)
        with self.assertRaises(TypeError):
            finite_difference_gradient(failed, [0.5], bounds, relative_step=True)
        with self.assertRaises(TypeError):
            bfgs_inverse_update([[1.0]], [1.0], [2.0], curvature_tolerance=1e-12 + 0.0j)  # type: ignore[arg-type]  # Test complex scalar rejection.

    def test_direct_secant_damping_and_coordinate_step_diagnostics(self) -> None:
        """Damping keeps positive model curvature. Each step coordinate has its own spacing tolerance."""
        original = np.eye(2)
        step = np.array([1.0, 0.5])
        change = np.array([2.0, 0.5])
        matrix, record = damped_bfgs_hessian_update(original, step, change)
        self.assertFalse(record["skipped"])
        self.assertEqual(record["damping"], 1.0)
        np.testing.assert_allclose(matrix @ step, change)
        np.testing.assert_array_equal(original, np.eye(2))
        damped, record = damped_bfgs_hessian_update([[1.0]], [1.0], [-1.0])
        self.assertFalse(record["skipped"])
        self.assertAlmostEqual(record["damping"], 0.4)
        np.testing.assert_allclose(damped, [[0.2]])
        skipped, record = damped_bfgs_hessian_update(original, [0.0, 0.0], change)
        self.assertTrue(record["skipped"])
        np.testing.assert_array_equal(skipped, original)
        negligible, norm, tolerance = is_negligible_step([1e-300], [[3.0], [4.0]])
        self.assertTrue(negligible)
        self.assertEqual(norm, 1e-300)
        np.testing.assert_array_equal(tolerance, [10.0 * np.spacing(4.0)])
        negligible, _, tolerance = is_negligible_step([1e-10, 0.0], [1.0, 1e6])
        self.assertFalse(negligible)
        self.assertEqual(tolerance.shape, (2,))
        empty, norm, tolerance = is_negligible_step([], [])
        self.assertTrue(empty)
        self.assertEqual(norm, 0.0)
        self.assertEqual(tolerance.shape, (0,))
        rejected, applied = bfgs_inverse_update([[1.0]], [1.0], [2.0], curvature_tolerance=1.1)
        self.assertFalse(applied)
        np.testing.assert_array_equal(rejected, [[1.0]])
        with self.assertRaises(FloatingPointError):
            damped_bfgs_hessian_update(np.eye(2), [1.0, 0.0], [1.0, 1e200])
        with self.assertRaises(ValueError):
            is_negligible_step([0.0], [[0.0, 1.0]])

    def test_extended_bounds_vector_controls_and_shared_second_order_sweep(self) -> None:
        """The combined sweep reuses its known center and accepts one-sided infinite domains."""
        calls = 0

        def scalar(point: FloatArray) -> float:
            """Count the quadratic sample in its finite design domain."""
            nonlocal calls
            calls += 1
            return float(point[0] ** 2 + 3.0 * point[1] ** 2)

        bounds = PointBounds([0.0, -np.inf], [np.inf, np.inf])
        gradient, hessian = finite_difference_gradient_and_hessian(
            scalar, [0.0, 1.0], bounds, relative_step=np.array([1e-4, 2e-4]),
            typical_x=np.array([2.0, 1.0]), value_at_point=3.0,
        )
        np.testing.assert_allclose(gradient, [0.0, 6.0], atol=1e-8)
        np.testing.assert_allclose(hessian, [[2.0, 0.0], [0.0, 6.0]], atol=1e-6)
        self.assertEqual(calls, 8)
        narrow = PointBounds([0.0], [1e-160])
        tiny_hessian = finite_difference_hessian(
            lambda point: float(point[0] ** 2), [0.0], narrow, value_at_point=0.0,
        )
        np.testing.assert_allclose(tiny_hessian, [[2.0]], atol=0.02)
        self.assertEqual(projected_gradient_norm([5e-161], [1.0], narrow), 1.0)

    def test_inverse_update_record_names_the_skip_reason_and_rebuilds_the_update(self) -> None:
        """The record keeps the plain update decision and explains a skip.

        Regression: the record form returns a different matrix or flag than bfgs_inverse_update, a skip reason
        differs from the shared names ("no-change", "curvature"), or absent terms read as zero matrices.
        """
        identity = np.eye(2)
        step, change = np.array([1.0, 0.5]), np.array([2.0, 0.25])
        plain, applied = bfgs_inverse_update(identity, step, change)
        matrix, record = bfgs_inverse_update_with_record(identity, step, change, include_terms=True)
        np.testing.assert_array_equal(matrix, plain)
        self.assertTrue(applied)
        self.assertTrue(record["applied"])
        self.assertIsNone(record["skip_reason"])
        self.assertEqual(record["curvature"], float(step @ change))
        first, second, third = record["first_term"], record["second_term"], record["third_term"]
        assert first is not None and second is not None and third is not None
        np.testing.assert_allclose(first + second - third, matrix, rtol=1e-12, atol=1e-12)
        _, without_terms = bfgs_inverse_update_with_record(identity, step, change)
        self.assertIsNone(without_terms["first_term"])
        unchanged, zero = bfgs_inverse_update_with_record(identity, np.zeros(2), change, include_terms=True)
        np.testing.assert_array_equal(unchanged, identity)
        self.assertEqual((zero["applied"], zero["skip_reason"]), (False, "no-change"))
        self.assertIsNone(zero["second_term"])
        _, negative = bfgs_inverse_update_with_record(identity, step, -change)
        self.assertEqual(negative["skip_reason"], "curvature")
        with self.assertRaisesRegex(ValueError, "curvature_tolerance"):
            bfgs_inverse_update_with_record(identity, step, change, curvature_tolerance=-1.0)

    def test_objective_change_rule_combines_absolute_and_relative_tolerances(self) -> None:
        """The shared stop rule passes small changes and rejects nonfinite values.

        Regression: the default absolute tolerance differs from 1e-6, the relative branch overflows to a false
        stop at the float64 limit, a nonfinite value passes, or a negative tolerance is accepted.
        """
        self.assertTrue(objective_change_within_tolerance(1.0, 1.0 + 5e-7))
        self.assertFalse(objective_change_within_tolerance(1.0, 1.0 + 2e-6))
        self.assertTrue(objective_change_within_tolerance(
            1000.0, 1001.0, absolute_tolerance=0.0, relative_tolerance=1e-3))
        largest = float(np.finfo(np.float64).max)
        self.assertFalse(objective_change_within_tolerance(
            -largest, largest, absolute_tolerance=0.0, relative_tolerance=1.1))
        self.assertFalse(objective_change_within_tolerance(np.nan, 1.0))
        self.assertTrue(objective_change_within_tolerance(0.0, 0.0, absolute_tolerance=0.0))
        with self.assertRaisesRegex(ValueError, "relative_tolerance must be finite and nonnegative"):
            objective_change_within_tolerance(1.0, 1.0, relative_tolerance=-1.0)


if __name__ == "__main__":
    unittest.main()
