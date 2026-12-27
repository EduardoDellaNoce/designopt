"""Protect the numerical-derivative controls and the new evidence records of the native point solvers."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    ConstraintResiduals, DesignBox, LinearProgram, brute_force_sampling, find_feasible_start, nelder_mead,
    optimize_constrained, optimize_gradient, optimize_least_squares, optimize_population, simplex,
    hessian_vector_product, trust_region,
)
from designoptrs.contracts import (
    ConstrainedCommonOptions, LocalOptions, ModifiedNewtonOptions, SqpOptions, TrustRegionOptions,
)

FloatArray = NDArray[np.float64]


def bowl(point: FloatArray) -> float:
    """Return a shifted quadratic bowl with its minimum at (1, -0.5)."""
    return float((point[0] - 1.0) ** 2 + 2.0 * (point[1] + 0.5) ** 2)


class PointDerivativeControls(unittest.TestCase):
    """Check that the new option keys reach the native solvers and that the new result keys are present."""

    def test_derivative_controls_reach_the_gradient_method_and_records_are_kept(self) -> None:
        """Stencil offsets, absolute steps, row chunks, and derivative records reach the native gradient method."""
        bounds = DesignBox([-3.0, -3.0], [3.0, 3.0])
        base: LocalOptions = {"retain_history": True, "max_iterations": 3}
        default = optimize_gradient("quasi-newton", bowl, [0.0, 0.0], bounds, options=base)
        options: LocalOptions = {
            **base, "gradient_relative_points": [-2.0, -1.0, 0.0, 1.0, 2.0], "gradient_step": 1e-3,
            "use_relative_step_size": False, "evaluation_batch_size": 2, "retain_derivative_records": True,
            "objective_relative_tolerance": 1e-9,
        }
        result = optimize_gradient("quasi-newton", bowl, [0.0, 0.0], bounds, options=options)
        record = result["history"][0]["gradient_record"]
        assert record is not None
        self.assertEqual(record["relative_points"].tolist(), [-2.0, -1.0, 0.0, 1.0, 2.0])
        self.assertIsNone(default["history"][0]["gradient_record"])
        # Without constraint callbacks the design is box-feasible, so the measured violation is zero.
        self.assertEqual(result["constraint_violation"], 0.0)
        # The five-point stencil evaluates more rows per gradient than the default three-point stencil.
        self.assertGreater(result["counts"]["objective_batches"], default["counts"]["objective_batches"])
        np.testing.assert_allclose(result["point"], default["point"], atol=1e-3)

    def test_method_options_require_the_method_that_reads_them(self) -> None:
        """A Newton key works with modified Newton and raises ValueError with another method."""
        bounds = DesignBox([-3.0, -3.0], [3.0, 3.0])
        newton: ModifiedNewtonOptions = {"max_iterations": 3, "hessian_step": 1e-3}
        result = optimize_gradient("modified-newton", bowl, [0.0, 0.0], bounds, options=newton)
        self.assertEqual(result["method"], "modified-newton")
        with self.assertRaisesRegex(ValueError, "hessian_step requires method=modified-newton"):
            optimize_gradient("quasi-newton", bowl, [0.0, 0.0], bounds, options=newton)
        with self.assertRaisesRegex(ValueError, "curvature_tolerance requires method=quasi-newton"):
            optimize_gradient("steepest-descent", bowl, [0.0, 0.0], bounds, options={"curvature_tolerance": 1e-10})

    def test_matrix_free_product_and_trust_region_counts(self) -> None:
        """The native product and trust-region callbacks receive separate point and vector arguments."""
        bounds = DesignBox([-2.0], [2.0])

        def gradient(x: FloatArray) -> FloatArray:
            """Return the derivative of the squared norm."""
            return 2.0 * x

        def product(x: FloatArray, v: FloatArray) -> FloatArray:
            """Apply the constant Hessian to the supplied direction."""
            self.assertEqual(x.shape, v.shape)
            return 2.0 * v

        np.testing.assert_array_equal(
            hessian_vector_product([1.0], [3.0], hessian_vector_function=product), [6.0]
        )
        np.testing.assert_allclose(
            hessian_vector_product([1.0], [3.0], gradient=gradient, bounds=bounds), [6.0]
        )
        central: TrustRegionOptions = {"hessian_vector_difference": "central"}
        direct: TrustRegionOptions = {}
        for callback, options in ((product, direct), (None, central)):
            result = trust_region(
                lambda x: float(x @ x), [1.0], bounds, gradient=gradient,
                hessian_vector_function=callback, options=options,
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["counts"]["hessian_vector_products"], 1)
            self.assertEqual(result["counts"]["gradient"], 2 if callback else 4)
            self.assertIsNone(result["history"][0]["hessian"])

    def test_hessian_differences_reaches_modified_newton_and_trust_region(self) -> None:
        """The two-probe Hessian choice evaluates fewer objective rows; a wrong name or method raises ValueError."""
        bounds = DesignBox([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0])

        def coupled(point: FloatArray) -> float:
            """Return a convex quadratic with mixed terms, so every Hessian pair needs mixed probes."""
            return float(point @ np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.2], [0.5, 0.2, 1.0]]) @ point
                         - point.sum())

        start = [0.5, -0.5, 0.25]
        two_probe: ModifiedNewtonOptions = {"max_iterations": 1, "hessian_differences": "objective-two-probe"}
        default = optimize_gradient("modified-newton", coupled, start, bounds, options={"max_iterations": 1})
        reduced = optimize_gradient("modified-newton", coupled, start, bounds, options=two_probe)
        self.assertLess(reduced["counts"]["objective"], default["counts"]["objective"])
        region: TrustRegionOptions = {"max_iterations": 1, "hessian_differences": "objective-two-probe"}
        trust_default = trust_region(coupled, start, bounds, options={"max_iterations": 1})
        trust_reduced = trust_region(coupled, start, bounds, options=region)
        self.assertLess(trust_reduced["counts"]["objective"], trust_default["counts"]["objective"])
        with self.assertRaisesRegex(ValueError, "objective-four-probe.*objective-two-probe.*gradient-differences"):
            trust_region(coupled, start, bounds, options={"hessian_differences": "three-probe"})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "hessian_differences requires method=modified-newton"):
            optimize_gradient("quasi-newton", coupled, start, bounds, options=two_probe)

    def test_constrained_derivative_controls_are_method_record_keys(self) -> None:
        """The SQP derivative and retention controls are keys of the SQP record, not of the `common` record."""
        sqp: SqpOptions = {
            "objective_relative_tolerance": 1e-9, "gradient_relative_points": [-1.0, 0.0, 1.0],
            "jacobian_relative_points": [-1.0, 0.0, 1.0], "typical_x": 1.0, "use_relative_step_size": True,
            "evaluation_batch_size": 2, "retain_derivative_records": True, "retain_derivatives": True,
        }
        self.assertLessEqual(set(sqp), SqpOptions.__optional_keys__)
        self.assertFalse(set(sqp) & ConstrainedCommonOptions.__optional_keys__)

        def run(options: SqpOptions) -> bool:
            """Run SQP on a one-constraint fixture and return its success flag."""
            result = optimize_constrained("sqp", lambda x: float((x[0] - 1.0) ** 2),
                lambda x: ConstraintResiduals([x[0] - 0.5]), [0.0], DesignBox([-2.0], [2.0]),
                inequality_tolerances=[1e-6], options=options)
            return result["success"]

        self.assertTrue(run(sqp))
        with self.assertRaisesRegex(ValueError, "unknown sqp option: retain_inner_results"):
            run({"retain_inner_results": True})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "unknown constrained common option: typical_x"):
            run({"common": {"typical_x": 1.0}})  # type: ignore[typeddict-unknown-key]

    def test_solver_results_report_the_new_evidence_keys(self) -> None:
        """Least squares, Nelder-Mead, and the simplex method report their evidence keys."""
        least = optimize_least_squares("levenberg-marquardt", lambda x: np.array([x[0] - 1.0, x[1] + 2.0]), [0.0, 0.0])
        self.assertIn("final_damping", least)
        nelder = nelder_mead(bowl, [0.0, 0.0], DesignBox([-3.0, -3.0], [3.0, 3.0]),
                              options={"max_iterations": 5, "retain_evaluations": True})
        assert nelder["initial_simplex"] is not None
        self.assertEqual(nelder["initial_simplex"].shape, (3, 2))
        self.assertEqual(nelder["constraint_violation"], 0.0)
        program = LinearProgram([1.0, 1.0], [0.0, 0.0], [5.0, 5.0], constraints={
            "inequality_matrix": [[-1.0, -1.0]], "inequality_rhs": [-1.0]})
        solved = simplex(program, options={"retain_history": True, "retain_tableau": True})
        self.assertEqual(solved["status"], "optimal")
        self.assertTrue(any(record["tableau"] is not None for record in solved["history"]))
        self.assertEqual(solved["infeasibility_candidates"], [])

    def test_threshold_lazy_sampling_and_recovery_weight_reach_the_native_options(self) -> None:
        """A reachable objective threshold stops differential evolution early, and the two other keys are accepted."""
        bounds = DesignBox([-3.0, -3.0], [3.0, 3.0])
        full = optimize_population("differential-evolution", bowl, bounds, seed=3,
                                   options={"population": {"max_iterations": 30}})
        stopped = optimize_population("differential-evolution", bowl, bounds, seed=3,
                                      options={"population": {"max_iterations": 30, "objective_threshold": 1.0}})
        self.assertLess(stopped["n_iterations"], full["n_iterations"])
        assert stopped["objective_value"] is not None
        self.assertLessEqual(stopped["objective_value"], 1.0)
        lazy = brute_force_sampling(bowl, bounds, seed=3, options={"max_evaluations": 20, "lazy_sampling": True})
        eager = brute_force_sampling(bowl, bounds, seed=3, options={"max_evaluations": 20})
        np.testing.assert_array_equal(lazy["point"], eager["point"])
        start = find_feasible_start(lambda x: ConstraintResiduals([x[0] - 1.0], [x[1]]), [2.0, 1.0], bounds,
                                    options={"equality_residual_weight": 2.0})
        self.assertTrue(start["feasible"])


if __name__ == "__main__":
    unittest.main()
