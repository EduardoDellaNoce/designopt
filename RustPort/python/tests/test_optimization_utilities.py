"""Protect native bounded derivative conventions, stable stationarity, and guarded curvature signals."""

import unittest

import numpy as np

from designopt_rust import (
    DesignBox, bfgs_hessian_update, bfgs_inverse_update, finite_difference_gradient,
    finite_difference_hessian, finite_difference_jacobian,
    fletcher_reeves_coefficient, is_negligible_step, projected_gradient_norm,
)
from designopt_rust.contracts import FloatArray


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

    def test_direct_secant_and_step_diagnostics_preserve_native_application_and_finite_domains(self) -> None:
        """Direct BFGS satisfies its secant relation; rejected updates and tiny-step evidence stay explicit."""
        original = np.eye(2)
        step = np.array([1.0, 0.5])
        change = np.array([2.0, 0.5])
        matrix, applied = bfgs_hessian_update(original, step, change)
        self.assertTrue(applied)
        np.testing.assert_allclose(matrix @ step, change)
        np.testing.assert_array_equal(original, np.eye(2))
        rejected, applied = bfgs_hessian_update(original, step, -change)
        self.assertFalse(applied)
        rejected[:] = 999.0
        np.testing.assert_array_equal(original, np.eye(2))
        negligible, norm, tolerance = is_negligible_step([1e-300], [3.0, 4.0])
        self.assertTrue(negligible)
        self.assertEqual(norm, 1e-300)
        self.assertEqual(tolerance, 5.0 * np.sqrt(np.finfo(np.float64).eps))
        empty, norm, tolerance = is_negligible_step([], [])
        self.assertTrue(empty)
        self.assertEqual(norm, 0.0)
        self.assertGreater(tolerance, 0.0)
        large, norm, tolerance = is_negligible_step([1e300], [1e308, 1e308])
        self.assertTrue(np.isfinite(norm) and np.isfinite(tolerance))
        self.assertTrue(large)
        with self.assertRaises(RuntimeError):
            is_negligible_step([1e308] * 4, [])
        with self.assertRaises(ValueError):
            bfgs_hessian_update([[1.0]], [1.0], [2.0], curvature_tolerance=1.0)
        with self.assertRaises(TypeError):
            bfgs_hessian_update([[1.0]], [1.0], [2.0], curvature_tolerance=True)


if __name__ == "__main__":
    unittest.main()
