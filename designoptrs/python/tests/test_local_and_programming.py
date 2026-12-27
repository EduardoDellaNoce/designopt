"""Protect local stationarity, callback failures, and native program certificates."""

from collections.abc import Callable, Generator
from traceback import extract_tb
from typing import Literal, cast
import unittest

import numpy as np
from numpy.typing import ArrayLike

from designoptrs import (
    ConstraintResiduals, DesignBox, LinearProgram, QuadraticProgram, limited_memory_bfgs, optimize_gradient,
    solve_linear_program, solve_quadratic_program, trust_region, ackley, branin,
)
from designoptrs.contracts import (
    ActiveSetOptions, ConvergenceState, FloatArray, GradientMethod, GradientOptimizationResult, LimitedMemoryBfgsOptions, LocalOptions,
    LinearConstraintsOptions, PointOptimizationResult, TrustRegionOptions, TrustRegionResult,
)


class NativeLocalAndProgrammingBehavior(unittest.TestCase):
    """Check public candidates and independent numerical result evidence."""

    def test_linear_program_requires_relaxation_and_reuses_a_checked_basis(self) -> None:
        """A continuous solve cannot silently discard integrality or reuse old prices."""
        model = LinearProgram([-1.0], [0.0], [1.5], integer_variables=[0])
        self.assertEqual(model.integer_variables, [0])
        for method in ("simplex", "interior-point"):
            with self.assertRaisesRegex(ValueError, "integer_variables"):
                solve_linear_program(model, method=method)
        rows: LinearConstraintsOptions = {"inequality_matrix": [[1.0, 1.0]], "inequality_rhs": [4.0]}
        parent = LinearProgram([-3.0, -2.0], [0, 0], [2, 5], constraints=rows)
        basis = solve_linear_program(parent)["basis"]
        assert basis is not None
        child = LinearProgram([-3.0, -2.0], [0, 0], [1, 5], constraints=rows)
        warm = solve_linear_program(child, options={"warm_start": basis, "retain_tableau": True})
        self.assertEqual(warm["status"], "optimal")
        np.testing.assert_allclose(warm["point"], [1, 3])
        assert warm["tableau"] is not None
        self.assertEqual(warm["tableau"].shape, (1, 4))

    def test_program_pivot_policy_and_preparation_evidence_describe_partial_work(self) -> None:
        """One pivot exposes the selected rule; a denied repair keeps its supplied start."""
        program = LinearProgram([-1.0, -2.0], [0.0, 0.0], [1.0, 1.0])
        pivot_cases: tuple[tuple[Literal["dantzig", "bland"], list[float]], ...] = (
            ("dantzig", [0.0, 1.0]), ("bland", [1.0, 0.0]),
        )
        for rule, point in pivot_cases:
            result = solve_linear_program(program, options={"max_iterations": 1, "pivot_rule": rule})
            self.assertEqual(result["status"], "max_iterations")
            np.testing.assert_allclose(result["point"], point, atol=1e-12)
        quadratic = QuadraticProgram([[1.0]], [0.0], [-3.0], [3.0],
            constraints={"inequality_matrix": [[-1.0]], "inequality_rhs": [-1.0]})
        stopped = solve_quadratic_program(quadratic, [-2.5], options={"feasibility_max_iterations": 0})
        self.assertEqual(stopped["status"], "max_iterations")
        self.assertEqual(stopped["n_iterations"], 0)
        np.testing.assert_allclose(stopped["point"], [-2.5], atol=0.0)
        self.assertIsNotNone(stopped["preparation_result"])

    def test_householder_tangent_basis_reaches_the_same_quadratic_optimum(self) -> None:
        """Both tangent_basis choices reach the analytic optimum, and an unknown name fails."""
        quadratic = QuadraticProgram([[1.0, 0.0], [0.0, 1.0]], [-2.0, -2.0], [0.0, 0.0], [3.0, 3.0],
            constraints={"inequality_matrix": [[1.0, 1.0]], "inequality_rhs": [1.0]})
        bases: tuple[Literal["gram-schmidt", "householder"], ...] = ("gram-schmidt", "householder")
        results = [
            solve_quadratic_program(quadratic, [0.0, 0.0], options=ActiveSetOptions(tangent_basis=basis))
            for basis in bases
        ]
        for result in results:
            self.assertTrue(result["success"], result["message"])
            self.assertEqual(result["status"], "optimal")
            np.testing.assert_allclose(result["point"], [0.5, 0.5], atol=1e-12)
            np.testing.assert_allclose(result["inequality_multipliers"], [1.0], atol=1e-12)
        with self.assertRaises(ValueError):
            solve_quadratic_program(quadratic, [0.0, 0.0], options={"tangent_basis": "qr"})  # type: ignore[arg-type]

    def test_benchmark_coefficients_change_values_and_reject_nonfinite_controls(self) -> None:
        """Explicit coefficients change the landscape while omitted values keep published defaults."""
        np.testing.assert_allclose(ackley([[1.0, 1.0]], a=10.0), [1.8126924692201816], rtol=1e-14)
        np.testing.assert_allclose(branin([[0.0, 0.0]], a=2.0), [91.60211264227026], rtol=1e-14)
        with self.assertRaises(ValueError):
            ackley([[1.0]], c=np.inf)

    def test_local_direction_methods_keep_stationarity_and_work_counts_truthful(self) -> None:
        """Each selected native direction method minimizes the same bounded smooth scalar."""
        methods: tuple[GradientMethod, ...] = ("steepest-descent", "conjugate-gradient", "quasi-newton", "modified-newton")
        bounds = DesignBox([0.0], [1.0])
        for method in methods:
            calls = 0

            def scalar(point: FloatArray) -> float:
                """Return the full finite quadratic and count actual callback work."""
                nonlocal calls
                calls += 1
                return float((point[0] - 0.25) ** 2)

            def gradient(point: FloatArray) -> FloatArray:
                """Return the complete analytic scalar gradient."""
                return np.array([2.0 * (point[0] - 0.25)])

            def hessian(point: FloatArray) -> FloatArray:
                """Return the full symmetric positive-definite scalar Hessian."""
                return np.array([[2.0]])

            with self.subTest(method=method):
                options: LocalOptions = {
                    "max_iterations": 200, "objective_tolerance": 0.0,
                    "gradient_tolerance": 1e-5, "line_search": {"kind": "backtracking-search", "max_iterations": 80},
                    "retain_derivatives": False, "retain_line_search": False,
                }
                result = optimize_gradient(method, scalar, [0.9], bounds, gradient=gradient,
                    hessian=hessian if method == "modified-newton" else None,
                    options=options)
                self.assertTrue(result["success"], result["message"])
                self.assertTrue(result["feasible"])
                self.assertEqual(result["method"], method)
                self.assertEqual(result["counts"]["objective"], calls)
                np.testing.assert_allclose(result["point"], [0.25], atol=1e-4)
                norm = result["projected_gradient_norm"]
                assert norm is not None
                self.assertLessEqual(norm, 1e-5)
                for record in result["history"]:
                    self.assertIsNone(record["gradient"])
                    self.assertIsNone(record["line_search"])

    def test_gradient_methods_with_constraints_minimize_the_merit_and_qualify_the_design(self) -> None:
        """A constraints callable switches the three gradient entry points to the merit function and its qualification."""
        def objective(point: FloatArray) -> float:
            """Return a smooth scalar whose unconstrained minimum violates the constraint."""
            return float((point[0] - 1.0) ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return the inequality x - 0.5 <= 0."""
            return ConstraintResiduals([point[0] - 0.5])

        bounds = DesignBox([-2.0], [2.0])
        penalized = 0.5 + 0.5e-3 / 1.001
        runs: dict[str, Callable[[dict[str, object] | None], GradientOptimizationResult | PointOptimizationResult | TrustRegionResult]] = {
            "quasi-newton": lambda options: optimize_gradient("quasi-newton", objective, [0.0], bounds,
                options=cast(LocalOptions | None, options), constraints=residuals, inequality_tolerances=[1e-3]),
            "limited-memory-bfgs": lambda options: limited_memory_bfgs(objective, [0.0], bounds,
                options=cast(LimitedMemoryBfgsOptions | None, options), constraints=residuals,
                inequality_tolerances=[1e-3]),
            "trust-region": lambda options: trust_region(objective, [0.0], bounds,
                options=cast(TrustRegionOptions | None, options), constraints=residuals, inequality_tolerances=[1e-3]),
        }
        for name, run in runs.items():
            with self.subTest(method=name):
                plain = run(None)
                self.assertEqual(plain["status"], "infeasible")
                self.assertFalse(plain["success"])
                self.assertFalse(plain["feasible"])
                violation = plain["constraint_violation"]
                assert violation is not None
                self.assertAlmostEqual(violation, 0.5, delta=1e-4)
                self.assertGreater(plain["counts"]["constraints"], 0)
                merit = run({"evaluation": {"penalty_constant": 1e-3}})
                self.assertTrue(merit["success"], merit["message"])
                self.assertTrue(merit["feasible"])
                np.testing.assert_allclose(merit["point"], [penalized], atol=2e-5)
        with self.assertRaisesRegex(ValueError, "evaluation requires a constraints callback"):
            optimize_gradient("quasi-newton", objective, [0.0], bounds, options={"evaluation": {"penalty_constant": 1.0}})
        with self.assertRaisesRegex(ValueError, "unknown evaluation option: penalty"):
            trust_region(objective, [0.0], bounds, constraints=residuals,
                options=cast(TrustRegionOptions, {"evaluation": {"penalty": 1.0}}))

    def test_convergence_callback_receives_both_designs_and_the_method_tolerance(self) -> None:
        """A custom gradient stop rule receives one ConvergenceState record with both designs and objective_tolerance."""
        states: list[ConvergenceState] = []

        def displacement_rule(state: ConvergenceState) -> bool:
            """Keep the state and stop when no coordinate moved by more than 1e-3."""
            states.append(state)
            return bool(np.max(np.abs(state["point"] - state["starting_point"])) <= 1e-3)

        result = optimize_gradient("quasi-newton", lambda point: float((point[0] - 0.25) ** 2), [0.9],
            DesignBox([0.0], [1.0]), options={"objective_tolerance": 2e-6}, convergence=displacement_rule)
        self.assertEqual(result["method"], "quasi-newton")
        self.assertGreaterEqual(len(states), 1)
        first = states[0]
        self.assertEqual(first["iteration"], 1)
        np.testing.assert_array_equal(first["starting_point"], [0.9])
        self.assertEqual(first["starting_objective_value"], (0.9 - 0.25) ** 2)
        self.assertEqual(first["objective_value"], float((first["point"][0] - 0.25) ** 2))
        self.assertEqual(first["tolerance"], 2e-6)
        self.assertIsNone(first["constraints"])

    def test_convergence_callback_error_preserves_identity_without_more_python_model_work(self) -> None:
        """A bool-only native stop callback still propagates its original Python failure."""
        sentinel = LookupError("convergence callback failed")
        failed = False
        later_calls: list[bool] = []

        def scalar(point: FloatArray) -> float:
            """Record any model work after the convergence callback already failed."""
            if failed:
                later_calls.append(True)
            return float((point[0] - 0.25) ** 2)

        def convergence(state: ConvergenceState) -> bool:
            """Raise one retained exception instead of returning a progress decision."""
            nonlocal failed
            failed = True
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_gradient("quasi-newton", scalar, [0.9], DesignBox([0.0], [1.0]), convergence=convergence)
        self.assertIs(context.exception, sentinel)
        self.assertEqual(later_calls, [])

    def test_quadratic_methods_keep_their_own_evidence(self) -> None:
        """A residual stop differs from a certified optimum at the same bound."""
        problem = QuadraticProgram([[1.0]], [-4.0], [-3.0], [1.0])
        split = solve_quadratic_program(problem, [0.0], method="admm",
                                        options={"retain_history": True, "polish": False})
        self.assertEqual(split["status"], "converged")
        self.assertIsNone(split["optimality_certificate"])
        self.assertIsNotNone(split["history"][0]["admm"])
        result = solve_quadratic_program(problem, [0.0], method="interior-point",
                                         options={"retain_history": True})
        self.assertEqual(result["status"], "optimal")
        self.assertIsNotNone(result["history"][0]["interior_point"])
        certificate = result["optimality_certificate"]
        assert certificate is not None
        self.assertTrue(certificate["certified"])
        linear = solve_linear_program(LinearProgram([-1.0], [0.0], [1.0]), method="interior-point")
        self.assertEqual(linear["status"], "optimal")
        np.testing.assert_allclose(linear["point"], [1.0], atol=1e-8)

    def test_ray_requires_a_feasible_origin_for_unboundedness(self) -> None:
        """The verified ray remains available when feasibility is unknown."""
        problem = QuadraticProgram([[1.0, 0.0], [0.0, 0.0]], [0.0, -1.0],
                                   [-np.inf, -np.inf], [np.inf, np.inf],
                                   constraints={"equality_matrix": [[1.0, 0.0]], "equality_rhs": [1.0]})
        result = solve_quadratic_program(problem, [0.0, 0.0], method="interior-point")
        self.assertEqual(result["status"], "dual_infeasible")
        self.assertFalse(result["success"])
        self.assertIsNone(result["unbounded_ray"])
        ray = result["dual_infeasibility_ray"]
        assert ray is not None
        self.assertGreater(ray[1], 0.0)
        feasible = solve_quadratic_program(problem, [1.0, 0.0], method="interior-point")
        self.assertEqual(feasible["status"], "unbounded")

    def test_programs_keep_optimality_infeasibility_and_unboundedness_distinct(self) -> None:
        """Small coefficient models return valid numerical certificates or explicit failure evidence."""
        bounded = solve_linear_program(LinearProgram([-1.0], [0.0], [1.0]))
        self.assertTrue(bounded["success"])
        self.assertEqual(bounded["status"], "optimal")
        np.testing.assert_allclose(bounded["point"], [1.0], atol=1e-9)
        self.assertLessEqual(bounded["evidence"]["primal_residual"], 1e-9)
        unbounded = solve_linear_program(LinearProgram([-1.0], [0.0], [np.inf]))
        self.assertFalse(unbounded["success"])
        self.assertEqual(unbounded["status"], "unbounded")
        self.assertIsNotNone(unbounded["unbounded_ray"])
        impossible = solve_linear_program(LinearProgram([0.0], [-np.inf], [np.inf], constraints={
            "inequality_matrix": [[1.0], [-1.0]], "inequality_rhs": [0.0, -1.0],
        }))
        self.assertFalse(impossible["success"])
        self.assertEqual(impossible["status"], "infeasible")
        certificate = impossible["infeasibility_certificate"]
        assert certificate is not None
        self.assertGreater(certificate["contradiction"], 0.0)
        quadratic = solve_quadratic_program(QuadraticProgram([[1.0]], [-0.5], [0.0], [1.0]), [0.9], options={"retain_history": False})
        self.assertTrue(quadratic["success"], quadratic["message"])
        self.assertEqual(quadratic["status"], "optimal")
        np.testing.assert_allclose(quadratic["point"], [0.25], atol=1e-9)
        self.assertEqual(quadratic["history"], [])

    def test_local_derivative_generators_use_actual_counted_objective_contexts(self) -> None:
        """Limited-memory, Newton, and trust-region providers observe real bounded scalar work."""
        methods: tuple[Literal["limited_memory_bfgs", "modified-newton", "trust_region"], ...] = (
            "limited_memory_bfgs", "modified-newton", "trust_region",
        )
        for method in methods:
            calls = 0
            requests = 0

            def scalar(point: FloatArray) -> float:
                """Count physical objective work and mutate only its independent callback array."""
                nonlocal calls
                calls += 1
                value = float((point[0] - 0.25) ** 2)
                point[:] = 999.0
                return value

            def gradient(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
                """Observe the original scalar through a counted request, then return its exact derivative."""
                nonlocal requests
                requests += 1
                value = yield point.copy()
                self.assertAlmostEqual(value, float((point[0] - 0.25) ** 2))
                derivative = np.array([2.0 * (point[0] - 0.25)])
                point[:] = 999.0
                return derivative

            def hessian(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
                """Observe a separate counted original scalar and return the known symmetric Hessian."""
                nonlocal requests
                requests += 1
                value = yield point.copy()
                self.assertAlmostEqual(value, float((point[0] - 0.25) ** 2))
                return np.array([[2.0]])

            result: PointOptimizationResult | GradientOptimizationResult | TrustRegionResult
            if method == "limited_memory_bfgs":
                result = limited_memory_bfgs(scalar, [0.9], DesignBox([0.0], [1.0]), gradient=gradient)
            elif method == "modified-newton":
                result = optimize_gradient(method, scalar, [0.9], DesignBox([0.0], [1.0]),
                    gradient=gradient, hessian=hessian)
            else:
                result = trust_region(scalar, [0.9], DesignBox([0.0], [1.0]), gradient=gradient, hessian=hessian)
            with self.subTest(method=method):
                self.assertTrue(result["success"], result["message"])
                np.testing.assert_allclose(result["point"], [0.25], atol=1e-5)
                self.assertEqual(result["counts"]["objective"], calls)
                self.assertGreater(requests, 0)
                self.assertGreaterEqual(calls, requests)

    def test_local_derivative_work_limits_close_generators_and_preserve_python_failures(self) -> None:
        """Blocked provider requests retain native budget stops; send failures retain their original exception."""
        closed: list[bool] = []

        def blocked(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            """Keep a suspended request observable through deterministic generator cleanup."""
            try:
                yield point.copy()
                return np.array([1.0])
            finally:
                closed.append(True)

        result = limited_memory_bfgs(lambda point: float(point[0] ** 2), [0.5], DesignBox([0.0], [1.0]),
            gradient=blocked, options={"max_evaluations": 1})
        self.assertEqual(result["status"], "max_evaluations")
        self.assertEqual(result["counts"]["objective"], 1)
        self.assertFalse(result["success"])
        self.assertEqual(closed, [True])
        sentinel = LookupError("local counted derivative failed")

        def failed(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            """Raise the same exception after one successful counted scalar request."""
            yield point.copy()
            raise sentinel

        with self.assertRaises(LookupError) as context:
            limited_memory_bfgs(lambda point: float(point[0] ** 2), [0.5], DesignBox([0.0], [1.0]), gradient=failed)
        self.assertIs(context.exception, sentinel)

        class FailedArray:
            """Raise one retained Python exception when native derivative-result parsing requests an array."""

            def __array__(self, dtype: np.dtype[np.float64] | None = None, copy: bool | None = None) -> FloatArray:
                """Reject conversion without changing the original callback exception instance."""
                raise sentinel

        def failed_result(point: FloatArray) -> Generator[FloatArray, float, ArrayLike]:
            """Return an array provider whose conversion raises after a counted native scalar request."""
            yield point.copy()
            return FailedArray()

        try:
            limited_memory_bfgs(lambda point: float(point[0] ** 2), [0.5], DesignBox([0.0], [1.0]), gradient=failed_result)
        except LookupError as error:
            self.assertIs(error, sentinel)
            self.assertIn("__array__", [frame.name for frame in extract_tb(error.__traceback__)])
        else:
            self.fail("derivative return-array parsing must preserve its original Python exception")


if __name__ == "__main__":
    unittest.main()
