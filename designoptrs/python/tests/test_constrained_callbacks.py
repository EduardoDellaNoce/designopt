"""Protect counted constrained providers, native solver hooks, and reciprocal approximation evidence."""

from collections.abc import Callable, Generator
from typing import cast
import unittest

import numpy as np

from designoptrs import (
    ConstraintResiduals, DesignBox, PointBounds, LinearProgram, MmaSubproblem, QuadraticProgram,
    find_feasible_start, mma_subproblem, optimize_constrained,
    solve_linear_program, solve_quadratic_program,
)
from designoptrs.contracts import (
    ActiveSetOptions, ConstrainedCallbacks, ConstrainedMethod, ConstrainedOptions,
    ConstrainedOptimizationResult, ConvergenceState, CustomInnerSelection, CustomLineSearchSelection,
    FloatArray, InfeasibilityCandidate, OptimizationStatus, ProgramResult, SimplexOptions,
)


class NativeConstrainedCallbackBehavior(unittest.TestCase):
    """Check callbacks against actual original-model work and independent native verification."""

    def test_mma_reported_failure_keeps_the_last_physical_design(self) -> None:
        """Explicit artificial-variable solver failure stops before accepting a candidate."""
        def fail(objective: Callable[[FloatArray], FloatArray], start: FloatArray,
                 bounds: PointBounds, constraint: Callable[[FloatArray], FloatArray]) -> tuple[FloatArray, bool]:
            """Check a feasible artificial-variable start, then report failure."""
            self.assertEqual(objective(start).shape, (1,))
            self.assertTrue(np.all(constraint(start) <= 0.0))
            self.assertTrue(np.isposinf(bounds.upper[-1]))
            return start, False

        result = optimize_constrained("mma", lambda x: float((x[0] - 0.3) ** 2),
            lambda x: ConstraintResiduals([x[0] - 0.9]), [0.8], DesignBox([0.0], [1.0]),
            inequality_tolerances=[1e-6], callbacks={"mma_solver": fail})
        self.assertEqual(result["status"], "numerical_error")
        self.assertEqual(result["n_iterations"], 0)
        np.testing.assert_array_equal(result["point"], [0.8])
        self.assertFalse(result["success"])
        failure = result["mma_subproblem_failure"]
        assert failure is not None
        self.assertFalse(failure["success"])

    def test_frozen_barrier_waits_for_the_gap_and_uses_the_selected_transform(self) -> None:
        """An unchanged endpoint needs 21 halved barrier factors, with actual transformed values."""
        def inverse_barrier(residuals: FloatArray) -> FloatArray:
            """Return the inverse barrier of negative inequalities, and infinity outside them."""
            return np.where(residuals < 0.0, -1.0 / np.where(residuals < 0.0, residuals, -1.0), np.inf)

        barrier_cases: tuple[tuple[dict[str, Callable[[FloatArray], FloatArray]], float], ...] = (
            ({}, 0.4), ({"barrier_function": inverse_barrier}, 1.4))
        for barrier_options, first in barrier_cases:
            merits: list[float] = []

            def frozen(point: FloatArray, bounds: PointBounds,
                       budget: int | None) -> Generator[FloatArray, float, CustomInnerSelection]:
                """Observe one transformed objective and return the unchanged endpoint."""
                self.assertIsNone(budget)
                self.assertEqual(bounds.dimension, 1)
                merit = yield point.copy()
                merits.append(merit)
                return {"point": point, "status": "max_iterations", "n_iterations": 0,
                    "message": "Frozen barrier fixture."}

            result = optimize_constrained("barrier", lambda x: float(0.1 * (x[0] - 2.0) ** 2),
                lambda x: ConstraintResiduals([x[0] - 1.0]), [0.0], DesignBox([0.0], [3.0]),
                inequality_tolerances=[1e-6], options={**barrier_options, "common": {"max_iterations": 30,
                    "stationarity": {"verify": False}}}, callbacks={"inner_optimizer": frozen})
            self.assertEqual(result["status"], "converged")
            self.assertEqual(result["n_iterations"], 21)
            self.assertAlmostEqual(merits[0], first)
            duality_gap = result["history"][-1]["duality_gap"]
            assert duality_gap is not None
            self.assertAlmostEqual(duality_gap, 2.0 ** -20)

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

        result = optimize_constrained("sqp", scalar, residuals,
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
            ("slp", {"linear_solver": linear}),
            ("sqp", {"quadratic_solver": quadratic}),
        )
        for method, callbacks in methods:
            result = optimize_constrained(method, lambda point: float((point[0] - 1.0) ** 2),
                lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0],
                DesignBox([-2.0], [2.0]), inequality_tolerances=[1e-6],
                options={"simplex_options": {"retain_history": True}} if method == "slp" else {"quadratic_program_options": {"retain_history": True}}, callbacks=callbacks)
            self.assertTrue(result["success"], result["message"])
            np.testing.assert_allclose(result["point"], [0.5], atol=2e-6)
        self.assertGreater(linear_calls, 0)
        self.assertGreater(quadratic_calls, 0)

    def test_partial_simplex_records_keep_the_simplex_defaults_of_their_holder(self) -> None:
        """A partial simplex_options record keeps the simplex default of the record that holds it.

        The SLP record sets only retain_history, so each program still receives the sequential tolerances 1e-6.
        The stationarity record sets only max_iterations, so its program keeps no pivot records
        (retain_history=False); its program makes one pivot.
        Regression: the binding read both records over the generic simplex defaults, so SLP received the
        tolerances 1e-10 and the stationarity program kept its pivot record.
        """
        received: list[SimplexOptions] = []

        def linear(program: LinearProgram, options: SimplexOptions) -> ProgramResult:
            """Record the received options, then solve the program with them."""
            received.append(options)
            return solve_linear_program(program, options=options)

        result = optimize_constrained("slp", lambda point: float((point[0] - 1.0) ** 2),
            lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0], DesignBox([-2.0], [2.0]),
            inequality_tolerances=[1e-6], callbacks={"linear_solver": linear},
            options={"simplex_options": {"retain_history": True},
                     "common": {"stationarity": {"simplex_options": {"max_iterations": 100}}}})
        self.assertTrue(received)
        for options in received:
            self.assertEqual((options["feasibility_tolerance"], options["optimality_tolerance"]), (1e-6, 1e-6))
        evidence = result["stationarity_evidence"]
        assert evidence is not None
        program = evidence["linear_program"]
        assert program is not None
        self.assertEqual(program["n_iterations"], 1)
        self.assertEqual(program["history"], [])

    def test_custom_program_replies_keep_tableaus_and_infeasibility_candidates(self) -> None:
        """A custom linear solver reply keeps its retained tableaus and its tested Phase-I candidates.

        The solver forwards the native simplex result with retained tableaus and adds one candidate record.
        Every retained SLP program result then holds the same tableaus and the candidate.
        Regression: the reply reader replaces a supplied tableau with None and the candidates with an empty list.
        """
        candidate: InfeasibilityCandidate = {
            "separation": 0.5, "inequality_multipliers": np.array([1.0]), "equality_multipliers": np.empty(0),
            "contradiction": None, "stationarity_residual": None}
        replies: list[ProgramResult] = []

        def linear(program: LinearProgram, options: SimplexOptions) -> ProgramResult:
            """Solve with retained tableaus and attach the fixture candidate."""
            reply = solve_linear_program(program, options={**options, "retain_history": True, "retain_tableau": True})
            reply["infeasibility_candidates"] = [candidate]
            replies.append(reply)
            return reply

        result = optimize_constrained("slp", lambda point: float((point[0] - 1.0) ** 2),
            lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0], DesignBox([-2.0], [2.0]),
            inequality_tolerances=[1e-6], callbacks={"linear_solver": linear})
        programs = [record["program_result"] for record in result["history"] if record["program_result"] is not None]
        self.assertTrue(programs)
        for program in programs:
            tableaus = [record["tableau"] for record in program["history"]]
            self.assertTrue(tableaus)
            self.assertTrue(all(tableau is not None for tableau in tableaus))
            kept = program["infeasibility_candidates"]
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["separation"], 0.5)
            np.testing.assert_array_equal(kept[0]["inequality_multipliers"], [1.0])
        first_tableau = replies[0]["history"][0]["tableau"]
        assert first_tableau is not None
        kept_tableau = programs[0]["history"][0]["tableau"]
        assert kept_tableau is not None
        np.testing.assert_array_equal(kept_tableau, first_tableau)

    def test_none_keeps_the_native_penalty_and_barrier_formulas(self) -> None:
        """An explicit None for a penalty or barrier transform gives the run of the omitted key.

        Regression: None is passed to the transform reader, which raises "Constraint transform must be callable".
        """
        cases: tuple[tuple[ConstrainedMethod, str], ...] = (
            ("penalty", "penalty_function"), ("penalty", "equality_penalty_function"),
            ("barrier", "barrier_function"), ("barrier", "equality_penalty_function"))
        for method, key in cases:
            with self.subTest(method=method, key=key):
                common: ConstrainedOptions = {"common": {"inner_solver": "limited-memory-bfgs", "max_iterations": 5}}
                explicit = cast(ConstrainedOptions, {**common, key: None})
                runs = [optimize_constrained(method, lambda point: float((point[0] - 1.0) ** 2),
                    lambda point: ConstraintResiduals([point[0] - 0.5], [point[1]]), [0.0, 0.1],
                    DesignBox([-2.0, -2.0], [2.0, 2.0]), inequality_tolerances=[1e-6], equality_tolerances=[1e-6],
                    options=options) for options in (common, explicit)]
                np.testing.assert_array_equal(runs[1]["point"], runs[0]["point"])
                self.assertEqual(runs[1]["n_iterations"], runs[0]["n_iterations"])
                self.assertEqual(runs[1]["status"], runs[0]["status"])

    def test_custom_inner_work_limit_and_generator_exceptions_remain_truthful(self) -> None:
        """Recovery qualifies observed feasibility while retaining inner work limits and original generator failures."""
        def inner(point: FloatArray, bounds: PointBounds, budget: int | None) -> Generator[FloatArray, float, CustomInnerSelection]:
            """Use one native residual-score probe and retain unavailable internal iteration count."""
            self.assertIsNone(budget)
            candidate = np.array([0.0])
            value = yield candidate.copy()
            self.assertTrue(np.isfinite(value))
            return {"point": candidate, "status": "max_evaluations", "n_iterations": None,
                "message": "fixture custom work limit"}

        residual_calls = 0

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Count actual physical residual invocations without changing the fixture constraint."""
            nonlocal residual_calls
            residual_calls += 1
            return ConstraintResiduals([point[0] - 0.5])

        result = find_feasible_start(residuals,
            [0.9], DesignBox([0.0], [1.0]), inequality_tolerances=[0.0],
            options={"random_restarts": 0}, callbacks={"inner_optimizer": inner})
        self.assertEqual(result["status"], "objective_threshold")
        self.assertEqual(result["solver_status"], "objective_threshold")
        self.assertTrue(result["feasible"])
        self.assertTrue(result["success"])
        self.assertTrue(result["final_checked"])
        self.assertEqual(result["counts"]["objective"], 0)
        self.assertEqual(result["counts"]["constraints"], residual_calls)
        self.assertEqual(residual_calls, 3)
        self.assertEqual(len(result["inner_results"]), 1)
        self.assertEqual(result["inner_results"][0]["status"], "max_evaluations")
        self.assertIsNone(result["inner_results"][0]["n_iterations"])
        self.assertEqual(result["inner_results"][0]["message"], "fixture custom work limit")
        np.testing.assert_array_equal(result["point"], [0.0])
        final = result["constraints"]
        assert final is not None
        np.testing.assert_array_equal(final.inequality, [-0.5])
        sentinel = LookupError("counted derivative generator failed")

        def failed(point: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            """Raise after one actual counted scalar probe."""
            yield point.copy()
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_constrained("slp", lambda point: float(point[0] ** 2),
                lambda point: ConstraintResiduals([point[0] - 0.5]), [0.25],
                DesignBox([0.0], [1.0]), inequality_tolerances=[0.0], callbacks={"gradient": failed})
        self.assertIs(context.exception, sentinel)

    def test_custom_inner_results_keep_the_surrogate_budget_statuses(self) -> None:
        """A custom inner optimizer may report the two surrogate work-budget statuses, and the record keeps them.

        Fixture: the recovery of `x <= 0.5` from 0.9 with one custom inner step to 0.0 that reports the status.
        Regression: the binding status parser rejects `max_model_fits` or `max_acquisition_rows` as unknown
        native statuses, or maps them to another status. An unknown status still raises.
        """
        def reporting(status: str) -> Callable[[FloatArray, PointBounds, int | None], CustomInnerSelection]:
            """Return an inner optimizer that steps to 0.0 and reports `status`."""
            def inner(point: FloatArray, bounds: PointBounds, budget: int | None) -> CustomInnerSelection:
                """Return the fixture step without a probe."""
                del point, bounds, budget
                return {"point": np.array([0.0]), "status": cast(OptimizationStatus, status), "n_iterations": 0,
                    "message": "fixture surrogate budget"}
            return inner

        for status in ("max_model_fits", "max_acquisition_rows"):
            result = find_feasible_start(lambda point: ConstraintResiduals([point[0] - 0.5]), [0.9],
                DesignBox([0.0], [1.0]), inequality_tolerances=[0.0], options={"random_restarts": 0},
                callbacks={"inner_optimizer": reporting(status)})
            self.assertEqual(result["inner_results"][0]["status"], status)
        with self.assertRaisesRegex(ValueError, "^optimization status must be one of 'converged', .*; got '"):
            find_feasible_start(lambda point: ConstraintResiduals([point[0] - 0.5]), [0.9],
                DesignBox([0.0], [1.0]), inequality_tolerances=[0.0], options={"random_restarts": 0},
                callbacks={"inner_optimizer": reporting("max_rows")})

    def test_standalone_reciprocal_models_preserve_tristate_success_and_validate_free_coordinates(self) -> None:
        """Unknown custom success stays unavailable; standalone fixed-coordinate models are invalid."""
        problem = MmaSubproblem([0.5], [[1.0]], [[1.0]], [0.0], [-1.0], [2.0], DesignBox([0.0], [1.0]))
        default = mma_subproblem(problem)
        self.assertTrue(default["success"], default["message"])
        np.testing.assert_allclose(default["point"], [0.5], atol=1e-6)
        self.assertAlmostEqual(default["objective_value"], 4.0 / 3.0)
        residual_norm = default["residual_norm"]
        barrier_parameter = default["barrier_parameter"]
        assert residual_norm is not None and barrier_parameter is not None
        self.assertLessEqual(residual_norm, 0.9 * barrier_parameter)

        def custom(objective: Callable[[FloatArray], FloatArray], start: FloatArray,
                   bounds: PointBounds, constraint: Callable[[FloatArray], FloatArray]) -> tuple[FloatArray, None]:
            """Inspect owned row callbacks and return no solver-success certificate."""
            self.assertAlmostEqual(float(objective(start)[0]), 4.0 / 3.0)
            self.assertEqual(constraint(start).shape, (1, 0))
            np.testing.assert_array_equal(bounds.lower, [0.0])
            return start, None

        candidate = mma_subproblem(problem, solver=custom)
        self.assertIsNone(candidate["success"])
        self.assertIsNone(candidate["residual_norm"])
        self.assertEqual(candidate["artificial_variables"].size, 0)
        with self.assertRaisesRegex(ValueError, "positive widths"):
            MmaSubproblem([2.0], [[0.0]], [[0.0]], [7.0], [2.0], [2.0], DesignBox([2.0], [2.0]))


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

        def moves(point: FloatArray, allowance: float, bounds: PointBounds) -> DesignBox:
            """Return a small physical move box after checking copied native policy inputs."""
            nonlocal moves_seen
            moves_seen += 1
            self.assertGreater(allowance, 0.0)
            np.testing.assert_array_equal(bounds.lower, [-2.0])
            selected = DesignBox([max(-2.0, point[0] - 0.1)], [min(2.0, point[0] + 0.1)])
            point[:] = 999.0
            return selected

        def convergence(state: ConvergenceState) -> bool:
            """Request termination before first-order stationarity and inspect the separate policy tolerance."""
            nonlocal stops_seen
            stops_seen += 1
            self.assertGreater(state["starting_objective_value"], state["objective_value"])
            residuals = state["constraints"]
            assert residuals is not None
            self.assertLessEqual(residuals.inequality[0], 0.0)
            self.assertEqual(state["iteration"], 1)
            self.assertEqual(state["tolerance"], 3e-4)
            np.testing.assert_array_equal(state["starting_point"], [0.0])
            return True

        result = optimize_constrained("slp", lambda point: float((point[0] - 1.0) ** 2),
            lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0], DesignBox([-2.0], [2.0]),
            inequality_tolerances=[0.0], callbacks={"move_limits": moves,
                "convergence": convergence, "convergence_tolerance": 3e-4})
        self.assertEqual((moves_seen, searches_seen, stops_seen), (1, 0, 1))
        self.assertEqual(result["status"], "stalled")
        self.assertFalse(result["success"])
        self.assertTrue(result["feasible"])
        np.testing.assert_allclose(result["point"], [0.1], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
