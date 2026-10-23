"""Protect counted constrained providers, native solver hooks, and reciprocal approximation evidence."""

from collections.abc import Generator
import unittest

import numpy as np

from designopt_rust import (
    ConstraintResiduals, DesignBox, LinearProgram, MmaSubproblem, QuadraticProgram,
    find_feasible_start, mma_subproblem, optimize_constrained,
    solve_linear_program, solve_quadratic_program,
)
from designopt_rust.contracts import (
    ActiveSetOptions, AugmentedLagrangianOptions, ConstrainedCallbacks, ConstrainedMethod,
    ConstrainedOptimizationResult, CustomInnerSelection, CustomLineSearchSelection,
    FloatArray, ProgramResult, SimplexOptions,
)


class NativeConstrainedCallbackBehavior(unittest.TestCase):
    """Check callbacks against actual original-model work and independent native verification."""

    def test_counted_derivative_generators_keep_objective_and_residual_work_separate(self) -> None:
        """Providers receive actual counted scalar/residual contexts and return analytic fixture derivatives."""
        objective_calls = 0
        residual_calls = 0

        def scalar(point: FloatArray) -> float:
            """Count the original physical objective, before any native merit transformation."""
            nonlocal objective_calls
            objective_calls += 1
            return float((point[0] - 1.0) ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Count one signed physical residual independently of objective calls."""
            nonlocal residual_calls
            residual_calls += 1
            return ConstraintResiduals([point[0] - 0.5])

        def gradient(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            """Observe a counted original scalar, then return its known analytic derivative."""
            value = yield point.copy()
            self.assertAlmostEqual(value, float((point[0] - 1.0) ** 2))
            result = np.array([2.0 * (point[0] - 1.0)])
            point[:] = 999.0
            return result

        def jacobian(point: FloatArray) -> Generator[FloatArray, ConstraintResiduals, tuple[FloatArray, FloatArray]]:
            """Observe counted physical residuals, then return exact fixture Jacobian rows."""
            value = yield point.copy()
            np.testing.assert_allclose(value.inequality, [point[0] - 0.5])
            return np.array([[1.0]]), np.empty((0, 1))

        def hessian(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            """Observe the explicitly selected original scalar and return its exact Hessian."""
            value = yield point.copy()
            self.assertAlmostEqual(value, float((point[0] - 1.0) ** 2))
            return np.array([[2.0]])

        result = optimize_constrained("sequential_quadratic_programming", scalar, residuals,
            [0.0], DesignBox([-2.0], [2.0]), inequality_tolerances=[1e-6],
            callbacks={"gradient": gradient, "jacobian": jacobian,
                "hessian": hessian, "hessian_model": "objective"})
        self.assertTrue(result["success"], result["message"])
        np.testing.assert_allclose(result["point"], [0.5], atol=2e-6)
        self.assertEqual(result["counts"]["objective"], objective_calls)
        self.assertEqual(result["counts"]["constraints"], residual_calls)
        self.assertGreater(result["counts"]["hessian"], 0)

    def test_native_program_solver_hooks_round_trip_certificates_and_owned_coefficients(self) -> None:
        """Custom LP/QP adapters can inspect copied rows and return complete native solver evidence."""
        linear_calls = 0
        quadratic_calls = 0

        def linear(program: LinearProgram, options: SimplexOptions) -> ProgramResult:
            """Mutate copied affine evidence, then solve the unchanged owned coefficient model."""
            nonlocal linear_calls
            linear_calls += 1
            rows = program.constraints
            rows["inequality_rhs"][:] = 999.0
            return solve_linear_program(program, options=options)

        def quadratic(program: QuadraticProgram, point: FloatArray, options: ActiveSetOptions) -> ProgramResult:
            """Return every native active-set certificate and retained iteration field."""
            nonlocal quadratic_calls
            quadratic_calls += 1
            return solve_quadratic_program(program, point, options=options)

        methods: tuple[tuple[ConstrainedMethod, ConstrainedCallbacks], ...] = (
            ("sequential_linear_programming", {"linear_solver": linear}),
            ("sequential_quadratic_programming", {"quadratic_solver": quadratic}),
        )
        for method, callbacks in methods:
            result = optimize_constrained(method, lambda point: float((point[0] - 1.0) ** 2),
                lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0],
                DesignBox([-2.0], [2.0]), inequality_tolerances=[1e-6],
                options={"retain_subproblem_history": True}, callbacks=callbacks)
            self.assertTrue(result["success"], result["message"])
            np.testing.assert_allclose(result["point"], [0.5], atol=2e-6)
        self.assertGreater(linear_calls, 0)
        self.assertGreater(quadratic_calls, 0)

    def test_custom_inner_work_limit_and_generator_exceptions_remain_truthful(self) -> None:
        """Physical feasibility cannot replace a custom work-limit status or original generator failure."""
        def inner(point: FloatArray, bounds: DesignBox, budget: int | None) -> Generator[FloatArray, float, CustomInnerSelection]:
            """Use one native residual-score probe and retain unavailable internal iteration count."""
            self.assertIsNone(budget)
            candidate = np.array([0.0])
            value = yield candidate.copy()
            self.assertTrue(np.isfinite(value))
            return {"point": candidate, "status": "max_evaluations", "n_iterations": None,
                "message": "fixture custom work limit"}

        result = find_feasible_start(lambda point: ConstraintResiduals([point[0] - 0.5]),
            [0.9], DesignBox([0.0], [1.0]), inequality_tolerances=[0.0],
            options={"random_restarts": 0}, callbacks={"inner_optimizer": inner})
        self.assertEqual(result["status"], "max_evaluations")
        self.assertTrue(result["feasible"])
        self.assertFalse(result["success"])
        sentinel = LookupError("counted derivative generator failed")

        def failed(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            """Raise after one actual counted scalar probe."""
            yield point.copy()
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_constrained("sequential_linear_programming", lambda point: float(point[0] ** 2),
                lambda point: ConstraintResiduals([point[0] - 0.5]), [0.25],
                DesignBox([0.0], [1.0]), inequality_tolerances=[0.0], callbacks={"gradient": failed})
        self.assertIs(context.exception, sentinel)

    def test_standalone_reciprocal_models_verify_default_and_custom_endpoints(self) -> None:
        """Objective-only reciprocal solves and fixed-coordinate models retain actual model evidence."""
        problem = MmaSubproblem([0.5], [[1.0]], [[1.0]], [0.0], [-1.0], [2.0], DesignBox([0.0], [1.0]))
        np.testing.assert_allclose(problem.objective([0.5]), 4.0 / 3.0)
        default = mma_subproblem(problem)
        self.assertTrue(default["success"], default["message"])
        np.testing.assert_allclose(default["point"], [0.5], atol=1e-6)

        def custom(model: MmaSubproblem, options: AugmentedLagrangianOptions) -> ConstrainedOptimizationResult:
            """Return the complete native approximation result for independent custom verification."""
            return mma_subproblem(model, options=options)

        verified = mma_subproblem(problem, solver=custom)
        self.assertTrue(verified["success"], verified["message"])
        self.assertTrue(verified["final_checked"])
        fixed = MmaSubproblem([2.0], [[0.0]], [[0.0]], [7.0], [2.0], [2.0], DesignBox([2.0], [2.0]))
        result = mma_subproblem(fixed)
        self.assertTrue(result["success"], result["message"])
        self.assertEqual(result["objective_value"], 7.0)

    def test_callback_preflight_rejects_unused_hooks_and_none_retains_native_defaults(self) -> None:
        """Unsupported hooks fail before model work; optional None fields preserve the native budget result."""
        calls = 0

        def scalar(point: FloatArray) -> float:
            """Count any physical invocation after adapter preflight."""
            nonlocal calls
            calls += 1
            return float(point[0] ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Count physical residual invocations through the same observable fixture ledger."""
            nonlocal calls
            calls += 1
            return ConstraintResiduals([point[0] - 0.5])

        with self.assertRaisesRegex(ValueError, "hessian.*not used"):
            optimize_constrained("penalty", scalar, residuals, [0.25], DesignBox([0.0], [1.0]),
                inequality_tolerances=[0.0], callbacks={"hessian": lambda point: np.array([[2.0]])})
        with self.assertRaisesRegex(ValueError, "gradient.*not used"):
            find_feasible_start(residuals, [0.25], DesignBox([0.0], [1.0]),
                inequality_tolerances=[0.0], callbacks={"gradient": lambda point: np.array([1.0])})
        self.assertEqual(calls, 0)
        result = optimize_constrained("penalty", scalar, residuals, [0.25], DesignBox([0.0], [1.0]),
            inequality_tolerances=[0.0], options={"common": {"max_evaluations": 0}},
            callbacks={"gradient": None, "hessian": None, "inner_optimizer": None})
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "max_evaluations")
        self.assertIsNone(result["objective_value"])
        self.assertIsNone(result["final_constraints"])
        self.assertEqual(calls, 0)

    def test_physical_move_line_and_convergence_policies_cannot_replace_stationarity(self) -> None:
        """Custom sequential policies use actual physical merit and retain an unsuccessful nonstationary stop."""
        moves_seen = 0
        searches_seen = 0
        stops_seen = 0

        def moves(point: FloatArray, allowance: float, bounds: DesignBox) -> DesignBox:
            """Return a small physical move box after checking copied native policy inputs."""
            nonlocal moves_seen
            moves_seen += 1
            self.assertGreater(allowance, 0.0)
            np.testing.assert_array_equal(bounds.lower, [-2.0])
            selected = DesignBox([max(-2.0, point[0] - 0.1)], [min(2.0, point[0] + 0.1)])
            point[:] = 999.0
            return selected

        def search(point: FloatArray, direction: FloatArray, maximum: float) -> Generator[FloatArray, float, CustomLineSearchSelection]:
            """Observe the feasible physical endpoint's merit and request a full admissible multiplier."""
            nonlocal searches_seen
            searches_seen += 1
            self.assertEqual(maximum, 1.0)
            endpoint = point + direction
            value = yield endpoint.copy()
            self.assertAlmostEqual(value, float((endpoint[0] - 1.0) ** 2))
            return {"step_size": 1.0, "converged": False}

        def convergence(old: float, new: float, residuals: ConstraintResiduals, iteration: int, tolerance: float) -> bool:
            """Request termination before first-order stationarity and inspect the separate policy tolerance."""
            nonlocal stops_seen
            stops_seen += 1
            self.assertGreater(old, new)
            self.assertLessEqual(residuals.inequality[0], 0.0)
            self.assertEqual(iteration, 1)
            self.assertEqual(tolerance, 3e-4)
            return True

        result = optimize_constrained("sequential_linear_programming", lambda point: float((point[0] - 1.0) ** 2),
            lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0], DesignBox([-2.0], [2.0]),
            inequality_tolerances=[0.0], callbacks={"move_limits": moves, "line_search": search,
                "convergence": convergence, "convergence_tolerance": 3e-4})
        self.assertEqual((moves_seen, searches_seen, stops_seen), (1, 1, 1))
        self.assertEqual(result["status"], "stalled")
        self.assertFalse(result["success"])
        self.assertTrue(result["feasible"])
        np.testing.assert_allclose(result["point"], [0.1], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
