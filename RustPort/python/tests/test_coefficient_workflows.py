"""Protect bounded callback recovery, grouped evidence, and native program validation signals."""

import unittest

import numpy as np

from designopt_rust import (
    FunctionEvaluation, extract_affine_coefficients, extract_quadratic_coefficients,
    solve_linear_program_callbacks, solve_quadratic_program_callbacks,
    validate_affine_coefficients, validate_quadratic_coefficients,
)
from designopt_rust.contracts import FloatArray


class NativeCoefficientBehavior(unittest.TestCase):
    """Check physical probe domains and observed work without asserting polynomial identity."""

    def test_callback_programs_use_bounded_rows_and_preserve_route_specific_work(self) -> None:
        """Linear and quadratic objectives recover the known x=18 constrained model on [10,20]."""
        objective_batches: list[int] = []
        constraint_batches: list[int] = []

        def linear(points: FloatArray) -> FunctionEvaluation:
            """Return one bounded affine output group and textual batch evidence."""
            self.assertTrue(np.logical_and(points >= 10.0, points <= 20.0).all())
            objective_batches.append(points.shape[0])
            values = -points.copy()
            points[:] = 999.0
            return FunctionEvaluation([values], metadata={"route": "objective"})

        def constraints(points: FloatArray) -> FunctionEvaluation:
            """Return inequality and empty equality groups from each owned physical batch."""
            self.assertTrue(np.logical_and(points >= 10.0, points <= 20.0).all())
            constraint_batches.append(points.shape[0])
            return FunctionEvaluation([points - 18.0, np.empty((points.shape[0], 0))])

        result = solve_linear_program_callbacks(linear, [15.0], [10.0], [20.0],
            constraints=constraints, options={"probes": {"batch_size": 2}})
        solver = result["solver_result"]
        assert solver is not None
        self.assertTrue(solver["success"], solver["message"])
        np.testing.assert_allclose(solver["point"], [18.0], atol=1e-9)
        recovery = result["recovery"]
        validation = recovery["validation"]
        assert validation is not None and validation["constraints"] is not None
        self.assertTrue(validation["passed"])
        self.assertEqual(recovery["objective_evidence"]["counts"]["rows"] +
            validation["objective"]["counts"]["rows"], sum(objective_batches))
        self.assertEqual(recovery["objective_evidence"]["counts"]["batches"] +
            validation["objective"]["counts"]["batches"], len(objective_batches))
        assert recovery["constraint_evidence"] is not None
        self.assertEqual(recovery["constraint_evidence"]["counts"]["rows"] +
            validation["constraints"]["counts"]["rows"], sum(constraint_batches))

        def quadratic(points: FloatArray) -> FunctionEvaluation:
            """Return a bounded quadratic scalar using the existing no-half native convention."""
            self.assertTrue(np.logical_and(points >= 10.0, points <= 20.0).all())
            return FunctionEvaluation.single((points - 20.0) ** 2)

        quadratic_result = solve_quadratic_program_callbacks(quadratic, [15.0], [10.0], [20.0],
            constraints=constraints, options={"probes": {"retain_probes": False}})
        quadratic_solver = quadratic_result["solver_result"]
        assert quadratic_solver is not None
        self.assertTrue(quadratic_solver["success"], quadratic_solver["message"])
        np.testing.assert_allclose(quadratic_solver["point"], [18.0], atol=1e-8)
        objective_value = quadratic_solver["objective_value"]
        assert objective_value is not None
        self.assertAlmostEqual(objective_value, 4.0, delta=1e-7)
        self.assertIsNone(quadratic_result["recovery"]["objective_evidence"]["evaluation"])

    def test_recovery_models_evaluate_natively_and_independent_validation_remains_explicit(self) -> None:
        """Models retain grouped coefficients, while nonlinear mismatch leaves the solver absent."""
        def affine(points: FloatArray) -> FunctionEvaluation:
            """Return two affine outputs within one stable group."""
            return FunctionEvaluation.single(np.column_stack((2.0 * points[:, 0] + 3.0, -points[:, 0])))

        recovered = extract_affine_coefficients(affine, 1, options={"bounds": {"lower": [10.0], "upper": [20.0]}})
        model = recovered["models"][0]
        np.testing.assert_allclose(model.evaluate([[12.0], [17.0]]), [[27.0, -12.0], [37.0, -17.0]])
        self.assertTrue(validate_affine_coefficients(affine, [model], options={"bounds": {"lower": [10.0], "upper": [20.0]}})["passed"])

        def square(points: FloatArray) -> FunctionEvaluation:
            """Return one quadratic output group with no additional scalar coercion."""
            return FunctionEvaluation.single(points ** 2)

        quadratic = extract_quadratic_coefficients(square, 1)
        np.testing.assert_allclose(quadratic["models"][0].quadratic, [[[1.0]]], atol=1e-12)
        self.assertTrue(validate_quadratic_coefficients(square, quadratic["models"])["passed"])

        def curved(points: FloatArray) -> FunctionEvaluation:
            """Return a smooth nonaffine response that independent affine samples reject."""
            return FunctionEvaluation.single(points ** 2)

        rejected = solve_linear_program_callbacks(curved, [0.5], [0.0], [1.0])
        self.assertIsNone(rejected["solver_result"])
        assert rejected["recovery"]["validation"] is not None
        self.assertFalse(rejected["recovery"]["validation"]["passed"])
        interpolant = solve_linear_program_callbacks(curved, [0.5], [0.0], [1.0], options={"validate_model": False})
        self.assertIsNone(interpolant["recovery"]["validation"])
        self.assertIsNotNone(interpolant["solver_result"])

    def test_coefficient_errors_keep_original_identity_and_preflight_controls_are_strict(self) -> None:
        """A failed grouped callback retains its exception; Boolean counts fail before model work."""
        sentinel = LookupError("coefficient callback failed")

        def failed(points: FloatArray) -> FunctionEvaluation:
            """Raise one original exception through batched coefficient evaluation."""
            raise sentinel

        with self.assertRaises(LookupError) as context:
            extract_affine_coefficients(failed, 1)
        self.assertIs(context.exception, sentinel)
        with self.assertRaises(TypeError):
            extract_affine_coefficients(failed, 1, options={"batch_size": True})
        empty = extract_affine_coefficients(None, 1)
        self.assertEqual(empty["evidence"]["counts"], {"rows": 0, "batches": 0})
        self.assertIsNone(empty["evidence"]["evaluation"])
        self.assertEqual(empty["models"][0].linear.shape, (0, 1))


if __name__ == "__main__":
    unittest.main()
