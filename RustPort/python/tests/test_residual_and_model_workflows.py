"""Protect residual stationarity, trust-region evidence, and simplex geometry through native bindings."""

from typing import Literal
import unittest

import numpy as np

from designopt_rust import DesignBox, nelder_mead, optimize_least_squares, trust_region
from designopt_rust.contracts import FloatArray


class NativeResidualAndModelBehavior(unittest.TestCase):
    """Check the distinct mathematical result signals and original Python failures."""

    def test_residual_methods_count_owned_callbacks_and_verify_residual_gradient(self) -> None:
        """Both native residual models solve a linear residual system with exact work counts."""
        methods: tuple[Literal["gauss_newton", "levenberg_marquardt"], ...] = ("gauss_newton", "levenberg_marquardt")
        for method in methods:
            calls = 0

            def residuals(point: FloatArray) -> FloatArray:
                """Count physical residual calls and mutate only the owned point copy."""
                nonlocal calls
                calls += 1
                values = np.array([point[0] - 2.0, 2.0 * (point[0] - 2.0)])
                point[:] = 999.0
                return values

            def jacobian(point: FloatArray) -> FloatArray:
                """Return one derivative row per residual."""
                return np.array([[1.0], [2.0]])

            result = optimize_least_squares(method, residuals, [0.0], jacobian=jacobian)
            self.assertTrue(result["success"], result["message"])
            np.testing.assert_allclose(result["point"], [2.0], atol=1e-7)
            self.assertEqual(result["counts"]["objective"], calls)
            self.assertEqual(result["jacobian_rank"], 1)
            self.assertIsNotNone(result["gradient_norm"])
        empty = optimize_least_squares("gauss_newton", lambda point: np.array([point[0]]), [1.0],
            options={"common": {"max_evaluations": 0}})
        self.assertIsNone(empty["objective_value"])
        self.assertIsNone(empty["final_residuals"])
        self.assertIsNone(empty["gradient_norm"])
        self.assertFalse(empty["success"])

    def test_trust_region_and_simplex_preserve_their_distinct_convergence_evidence(self) -> None:
        """Trust-region stationarity and simplex geometry remain separate native certificates."""
        bounds = DesignBox([0.0, 2.0], [1.0, 2.0])

        def scalar(point: FloatArray) -> float:
            """Return a bounded quadratic with one physically fixed coordinate."""
            return float((point[0] - 0.25) ** 2)

        trust = trust_region(scalar, [0.9, 2.0], bounds,
            gradient=lambda point: np.array([2.0 * (point[0] - 0.25), 0.0]),
            hessian=lambda point: np.diag([2.0, 1.0]), options={"retain_derivatives": False})
        self.assertTrue(trust["success"], trust["message"])
        self.assertIsNotNone(trust["projected_gradient_norm"])
        self.assertTrue(all(record["gradient"] is None and record["hessian"] is None for record in trust["history"]))
        simplex = nelder_mead(scalar, [0.9, 2.0], bounds, options={"retain_simplex": False, "retain_trials": False})
        self.assertTrue(simplex["success"], simplex["message"])
        np.testing.assert_allclose(simplex["point"], [0.25, 2.0], atol=1e-5)
        self.assertEqual(simplex["free_coordinates"], [0])
        self.assertEqual(simplex["counts"]["gradient"], 0)
        self.assertEqual(simplex["counts"]["hessian"], 0)
        self.assertIsNone(simplex["simplex"])
        self.assertTrue(all(not record["trial_evaluations"] for record in simplex["history"]))

    def test_residual_callback_errors_and_invalid_damping_controls_remain_explicit(self) -> None:
        """Original residual exceptions survive; invalid agreement thresholds prevent model calls."""
        sentinel = LookupError("residual callback failed")

        def failed(point: FloatArray) -> FloatArray:
            """Raise the same exception when a native residual callback is invoked."""
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_least_squares("levenberg_marquardt", failed, [1.0])
        self.assertIs(context.exception, sentinel)
        with self.assertRaises(ValueError):
            optimize_least_squares("levenberg_marquardt", failed, [1.0], options={"acceptance_threshold": 0.25})
        with self.assertRaises(TypeError):
            trust_region(lambda point: True, [0.5], DesignBox([0.0], [1.0]))


if __name__ == "__main__":
    unittest.main()
