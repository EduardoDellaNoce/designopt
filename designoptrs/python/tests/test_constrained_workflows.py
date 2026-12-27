"""Protect original-model constrained evidence and callback failures across native transformations."""

from collections.abc import Callable, Mapping
from typing import Literal, cast
import unittest

import numpy as np

from designoptrs import (ConstraintResiduals, DesignBox, PointBounds, find_feasible_start, nelder_mead,
    nonlinear_constraint_violation, optimize_constrained, optimize_population_domain, pareto_search_domain,
    pattern_search_with_constraints, verify_constrained_stationarity)
from designoptrs.contracts import ConstrainedMethod, EvaluationCounts, FloatArray, PenaltyOptions


class NativeConstrainedBehavior(unittest.TestCase):
    """Check physical results independently of transformed inner solver success."""

    def test_initial_constraint_denial_preserves_charged_partial_objective(self) -> None:
        """A one-row limit preserves only the target-approved objective-only result fields."""
        methods: tuple[ConstrainedMethod, ...] = ("penalty", "augmented-lagrangian",
            "slp", "sqp", "mma")

        def forbidden(point: FloatArray) -> ConstraintResiduals:
            """Fail if the exhausted ledger invokes the constraint callback."""
            self.fail("one-row limit must deny the initial constraint callback")

        for method in methods:
            with self.subTest(method=method):
                result = optimize_constrained(method, lambda x: 7.0, forbidden, [0.0],
                    PointBounds([-1.0], [1.0]), inequality_tolerances=[1e-6],
                    options={"common": {"max_evaluations": 1}})
                self.assertEqual(result["status"], "max_evaluations")
                self.assertEqual(result["counts"]["objective"], 1)
                self.assertEqual(result["counts"]["constraints"], 0)
                expected = None if method in ("penalty", "augmented-lagrangian") else 7.0
                self.assertEqual(result["objective_value"], expected)
                self.assertIsNone(result["final_constraints"])
                self.assertIsNone(result["feasible"])
                self.assertFalse(result["success"] or result["final_checked"])

    def test_omitted_tolerances_use_the_default_on_every_row(self) -> None:
        """Protect the host default: omitted tolerances accept a residual up to 1e-6 and reject a larger one."""
        def solve(excess: float) -> bool | None:
            """Report physical feasibility of a fixed start with one constant inequality residual."""
            result = find_feasible_start(lambda x: ConstraintResiduals([excess]), [0.5], DesignBox([0.0], [1.0]))
            return result["feasible"]

        self.assertIs(solve(5e-7), True)
        self.assertIsNot(solve(5e-6), True)

    def test_optimize_constrained_applies_the_default_for_omitted_tolerances(self) -> None:
        """Protect against 'requires at least one residual': omission means 1e-6 on every row."""
        def solve(excess: float) -> bool | None:
            """Report physical feasibility of a penalty run with one constant inequality residual."""
            result = optimize_constrained("penalty", lambda x: float((x[0] - 0.25) ** 2),
                lambda x: ConstraintResiduals([excess]), [0.0], DesignBox([-1.0], [1.0]))
            return result["feasible"]

        self.assertIs(solve(5e-7), True)
        self.assertIs(solve(5e-6), False)

    def test_omitted_tolerances_count_every_residual_call(self) -> None:
        """Protect against an uncounted row probe: callback calls equal reported counts, and a zero budget makes no call."""
        Residual = Callable[[FloatArray], ConstraintResiduals]
        box = DesignBox([0.0], [1.0])

        def scalar(x: FloatArray) -> float:
            """Return a smooth objective with its minimum at the lower bound."""
            return float(x[0] ** 2)

        def solvers(budget: int) -> dict[str, Callable[[Residual], Mapping[str, object]]]:
            """Return every host path that accepts omitted tolerances, under one evaluation budget."""
            common: PenaltyOptions = {"common": {"max_evaluations": budget}}
            methods: tuple[ConstrainedMethod, ...] = ("penalty", "barrier",
                "augmented-lagrangian", "slp", "sqp", "mma")
            def constrained(method: ConstrainedMethod) -> Callable[[Residual], Mapping[str, object]]:
                """Bind each solver to its method before the test runs the callbacks."""
                return lambda residual: optimize_constrained(method, scalar, residual, [0.5], box, options=common)

            paths: dict[str, Callable[[Residual], Mapping[str, object]]] = {method: constrained(method) for method in methods}
            paths["feasible-start"] = lambda residual: find_feasible_start(residual, [0.5], box, options={"max_evaluations": budget})
            paths["nelder-mead"] = lambda residual: nelder_mead(scalar, [0.5], box, constraints=residual, options={"max_evaluations": budget})
            paths["pattern-search"] = lambda residual: pattern_search_with_constraints(scalar, [0.5], box, residual,
                options={"search": {"max_evaluations": budget}})
            paths["population"] = lambda residual: optimize_population_domain("differential-evolution", scalar, box, constraints=residual,
                options={"population": {"population_size": 4, "max_iterations": 2, "max_evaluations": budget}})
            paths["pareto"] = lambda residual: pareto_search_domain(lambda x: np.array([x[0], 1.0 - x[0]]), box, constraints=residual,
                options={"population_size": 4, "max_iterations": 2, "max_evaluations": budget})
            return paths

        for budget in (0, 30):
            for name, solve in solvers(budget).items():
                with self.subTest(path=name, budget=budget):
                    calls = 0

                    def residual(x: FloatArray) -> ConstraintResiduals:
                        """Count one physical residual call."""
                        nonlocal calls
                        calls += 1
                        return ConstraintResiduals([0.25 - x[0]])

                    result = solve(residual)
                    self.assertEqual(calls, cast(EvaluationCounts, result["counts"])["constraints"])
                    self.assertEqual(calls > 0, budget > 0)

    def test_inner_differential_evolution_seed_repeats_the_trajectory(self) -> None:
        """Protect the seeded inner solver: one seed repeats the result, and default penalty runs need finite bounds."""
        def run(seed: int) -> FloatArray:
            """Run a short penalty solve with the named inner solver and return the point."""
            return optimize_constrained("penalty", lambda x: float(x[0] ** 2), lambda x: ConstraintResiduals([0.25 - x[0]]),
                [0.5], DesignBox([0.0], [1.0]), inequality_tolerances=[1e-6],
                options={"common": {"max_iterations": 1}, "inner_solver": "differential-evolution",
                         "inner_options": {"seed": seed, "population": {"population_size": 6, "max_iterations": 3}}})["point"]

        np.testing.assert_array_equal(run(3), run(3))
        with self.assertRaises(ValueError):
            optimize_constrained("penalty", lambda x: float(x[0] ** 2), lambda x: ConstraintResiduals([0.25 - x[0]]),
                [0.5], PointBounds.unbounded(1), inequality_tolerances=[1e-6])
        with self.assertRaises(ValueError):
            optimize_constrained("penalty", lambda x: float(x[0] ** 2), lambda x: ConstraintResiduals([0.25 - x[0]]),
                [0.5], DesignBox([0.0], [1.0]), inequality_tolerances=[1e-6],
                options={"inner_options": {"seed": 3}})

    def test_penalty_and_barrier_keep_the_native_outer_iteration_limit(self) -> None:
        """A partial common record keeps the native limit of 100 outer iterations for penalty and barrier."""
        residuals: dict[ConstrainedMethod, Callable[[FloatArray], ConstraintResiduals]] = {
            # The penalty residual is always violated, so the run never converges.
            "penalty": lambda x: ConstraintResiduals([0.5]),
            "barrier": lambda x: ConstraintResiduals([x[0] - 1.9]),
        }
        for method, residual in residuals.items():
            with self.subTest(method=method):
                options: PenaltyOptions = {"common": {"retain_history": True}, "inner_solver": "quasi-newton",
                                           "retain_inner_results": False}
                if method == "barrier":
                    # The barrier residual stays inactive, and a zero tolerance rejects its positive duality gap.
                    options["duality_gap_tolerance"] = 0.0
                result = optimize_constrained(method, lambda x: float(x[0] ** 2), residual, [1.0],
                    DesignBox([-2.0], [2.0]), options=options)
                self.assertEqual(result["n_iterations"], 100)
                self.assertEqual(result["status"], "max_iterations")

    def test_outward_infinite_bounds_preserve_the_half_plane_optimum(self) -> None:
        """Finite relative moves and unbounded quadratic models reach the analytic projection."""
        methods: tuple[ConstrainedMethod, ...] = ("slp",
            "sqp", "augmented-lagrangian", "penalty")
        for method in methods:
            with self.subTest(method=method):
                # Differential evolution, the penalty default, needs finite bounds, so the penalty run names its solver.
                options: PenaltyOptions | None = {"inner_solver": "limited-memory-bfgs"} if method == "penalty" else None
                result = optimize_constrained(method,
                    lambda x: float((x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2),
                    lambda x: ConstraintResiduals([x[0] + x[1]]), [0.0, 0.0],
                    PointBounds.unbounded(2), inequality_tolerances=[1e-6], options=options)
                np.testing.assert_allclose(result["point"], [1.5, -1.5], atol=1e-4)
                self.assertIs(result["feasible"], True)

    def test_sequential_models_keep_original_counts_and_model_solver_evidence(self) -> None:
        """Native affine and quadratic subproblems reach the same active physical constraint."""
        methods: tuple[ConstrainedMethod, ...] = ("slp", "sqp")
        for method in methods:
            with self.subTest(method=method):
                result = optimize_constrained(method, lambda point: float((point[0] - 1.0) ** 2),
                    lambda point: ConstraintResiduals([point[0] - 0.5]), [0.0],
                    DesignBox([-2.0], [2.0]), inequality_tolerances=[1e-6],
                    options={"simplex_options": {"retain_history": True}} if method == "slp" else {"quadratic_program_options": {"retain_history": True}})
                self.assertTrue(result["success"], result["message"])
                np.testing.assert_allclose(result["point"], [0.5], atol=2e-6)
                self.assertTrue(result["final_checked"])
                self.assertGreater(result["counts"]["subproblems"], 0)
                self.assertTrue(any(record["program_result"] is not None for record in result["history"]))

    def test_feasible_start_separates_residual_recovery_from_objective_optimization(self) -> None:
        """A strict interior start uses only residual calls and retains absent zero-budget evidence."""
        calls = 0

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Count original residual calls for the one-dimensional feasible half interval."""
            nonlocal calls
            calls += 1
            return ConstraintResiduals([point[0] - 0.5])

        result = find_feasible_start(residuals, [0.9], DesignBox([0.0], [1.0]),
            inequality_tolerances=[1e-6], options={"strict_margin": 0.1, "random_restarts": 0})
        self.assertTrue(result["success"])
        self.assertTrue(result["feasible"] and result["final_checked"])
        self.assertEqual(result["counts"]["objective"], 0)
        self.assertEqual(result["counts"]["constraints"], calls)
        assert result["constraints"] is not None
        self.assertLessEqual(result["constraints"].inequality[0], -0.1)
        empty = find_feasible_start(residuals, [0.9], DesignBox([0.0], [1.0]),
            inequality_tolerances=[1e-6], options={"max_evaluations": 0})
        self.assertIsNone(empty["constraints"])
        self.assertIsNone(empty["feasible"])
        self.assertEqual(empty["status"], "max_evaluations")
        self.assertFalse(empty["success"] or empty["final_checked"])

    def test_raw_nonfinite_values_are_errors_unless_rejection_is_selected(self) -> None:
        """A failed model evaluation stops the run by default, and `reject` keeps the accepted design."""
        def scalar(point: FloatArray) -> float:
            """Return a quadratic with a failed evaluation below 0.6."""
            return float((point[0] - 1.0) ** 2) if point[0] >= 0.6 else float("inf")

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return an inactive physical residual."""
            return ConstraintResiduals([point[0] - 2.0])

        box = DesignBox([0.0], [2.0])
        tolerances = [1e-6]
        with self.assertRaisesRegex(RuntimeError, "must be finite"):
            optimize_constrained("sqp", scalar, residuals, [0.5], box, inequality_tolerances=tolerances)
        rejected = optimize_constrained("sqp", scalar, residuals, [0.5], box, nonfinite_policy="reject", inequality_tolerances=tolerances)
        self.assertFalse(rejected["success"])
        self.assertGreater(rejected["rejected_evaluations"], 0)
        with self.assertRaisesRegex(ValueError, "nonfinite_policy"):
            optimize_constrained("sqp", scalar, residuals, [0.5], box, nonfinite_policy="ignore", inequality_tolerances=tolerances)  # type: ignore[arg-type]

    def test_constraint_jacobian_step_is_separate_from_the_gradient_step(self) -> None:
        """The `jacobian_step` and finite-difference Hessian `step` options are accepted and reach the same optimum."""
        result = optimize_constrained("sqp", lambda x: float((x[0] - 1.0) ** 2), lambda x: ConstraintResiduals([x[0] - 0.5]),
            [0.2], DesignBox([0.0], [2.0]), inequality_tolerances=[1e-6],
            options={"common": {"gradient_step": 1e-7, "jacobian_step": 1e-5}, "hessian": {"step": 1e-3}})
        self.assertAlmostEqual(result["point"][0], 0.5, places=4)

    def test_one_sided_difference_scheme_takes_fewer_iteration_rows(self) -> None:
        """The `difference_scheme` common option selects the stencil, and an unknown name raises ValueError."""
        def rows(scheme: Literal["one-sided", "central"]) -> int:
            """Return the model rows of one SQP iteration with the named stencil."""
            result = optimize_constrained("sqp", lambda x: float((x[0] - 1.0) ** 2),
                lambda x: ConstraintResiduals([x[0] - 0.5]), [0.2], DesignBox([0.0], [2.0]),
                inequality_tolerances=[1e-6], options={"common": {"max_iterations": 1, "difference_scheme": scheme}})
            return result["counts"]["total"]

        self.assertLess(rows("one-sided"), rows("central"))
        with self.assertRaisesRegex(ValueError, "one-sided"):
            rows("forward")  # type: ignore[arg-type]

    def test_transformations_keep_physical_objectives_and_verified_endpoints(self) -> None:
        """Native penalty, barrier, and multiplier updates reach the known active-constraint optimum."""
        methods: tuple[ConstrainedMethod, ...] = ("penalty", "barrier", "augmented-lagrangian")
        for method in methods:
            objective_calls = 0
            constraint_calls = 0

            def scalar(point: FloatArray) -> float:
                """Return the physical scalar before any native transformation."""
                nonlocal objective_calls
                objective_calls += 1
                return float((point[0] - 1.0) ** 2)

            def residuals(point: FloatArray) -> ConstraintResiduals:
                """Return the physical upper-bound residual and count actual invocations."""
                nonlocal constraint_calls
                constraint_calls += 1
                return ConstraintResiduals([point[0] - 0.5])

            with self.subTest(method=method):
                result = optimize_constrained(method, scalar, residuals, [0.0], DesignBox([-2.0], [2.0]), inequality_tolerances=[1e-6])
                self.assertTrue(result["success"], result["message"])
                self.assertTrue(result["final_checked"] and result["feasible"] and result["converged"])
                np.testing.assert_allclose(result["point"], [0.5], atol=3e-6)
                assert result["objective_value"] is not None
                self.assertAlmostEqual(result["objective_value"], 0.25, delta=3e-6)
                self.assertEqual(result["counts"]["objective"], objective_calls)
                self.assertEqual(result["counts"]["constraints"], constraint_calls)
                for record in result["history"]:
                    self.assertIsNotNone(record["inner_result"])
                    self.assertIsNone(record["program_result"])

    def test_zero_budget_and_callback_failure_do_not_create_physical_evidence(self) -> None:
        """No callback runs at zero budget; callback exceptions retain their exact identity."""
        def unexpected(point: FloatArray) -> float:
            """Fail if the zero objective budget permits model work."""
            self.fail("zero objective budget must prevent model work")

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return a finite residual for a later error-preservation probe."""
            return ConstraintResiduals([point[0]])

        bounds = DesignBox([-1.0], [1.0])
        result = optimize_constrained("penalty", unexpected, residuals, [0.0], bounds,
            inequality_tolerances=[1e-6], options={"common": {"max_evaluations": 0}})
        self.assertEqual(result["status"], "max_evaluations")
        self.assertIsNone(result["objective_value"])
        self.assertIsNone(result["final_constraints"])
        self.assertIsNone(result["feasible"])
        self.assertFalse(result["success"] or result["feasible"] or result["final_checked"])
        sentinel = LookupError("physical constraint callback failed")

        def failed_residuals(point: FloatArray) -> ConstraintResiduals:
            """Raise one specific exception through the native constraint adapter."""
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_constrained("penalty", lambda point: float(point[0] ** 2), failed_residuals,
                [0.0], bounds, inequality_tolerances=[1e-6])
        self.assertIs(context.exception, sentinel)

    def test_sqp_merit_search_and_observation_reuse_options_reach_the_optimum(self) -> None:
        """SQP Armijo merit search and augmented-Lagrangian observation reuse reach the optimum with fewer model rows."""
        bounds = PointBounds([-3.0, -3.0], [3.0, 3.0])

        def objective(point: FloatArray) -> float:
            """Return the squared distance to (2, 2)."""
            return float((point[0] - 2.0) ** 2 + (point[1] - 2.0) ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Require x0 <= 0.5 and x1 = 1."""
            return ConstraintResiduals([point[0] - 0.5], [point[1] - 1.0])

        golden = optimize_constrained("sqp", objective, residuals, [0.0, 0.0], bounds,
            inequality_tolerances=[1e-6], equality_tolerances=[1e-6], options={"hessian": {"kind": "damped-bfgs"}})
        armijo = optimize_constrained("sqp", objective, residuals, [0.0, 0.0], bounds,
            inequality_tolerances=[1e-6], equality_tolerances=[1e-6],
            options={"hessian": {"kind": "damped-bfgs"}, "line_search_options": {"kind": "backtracking-search"}})
        fresh = optimize_constrained("augmented-lagrangian", objective, residuals, [0.0, 0.0], bounds,
            inequality_tolerances=[1e-6], equality_tolerances=[1e-6],
            options={"reuse_observations": False})
        reused = optimize_constrained("augmented-lagrangian", objective, residuals, [0.0, 0.0], bounds,
            inequality_tolerances=[1e-6], equality_tolerances=[1e-6])
        for result in (golden, armijo, fresh, reused):
            self.assertTrue(result["success"], result["message"])
            np.testing.assert_allclose(result["point"], [0.5, 1.0], atol=2e-6)
        self.assertLess(armijo["counts"]["objective"], golden["counts"]["objective"])
        np.testing.assert_array_equal(reused["point"], fresh["point"])
        self.assertLess(reused["counts"]["objective"], fresh["counts"]["objective"])
        self.assertLess(reused["counts"]["constraints"], fresh["counts"]["constraints"])

    def test_standalone_stationarity_check_and_violation_measure_report_native_evidence(self) -> None:
        """The standalone stationarity check and the constraint violation measure pass their options to the native code."""
        def objective(point: FloatArray) -> float:
            """Return a scalar whose descent direction points into the constraint."""
            return float((point[0] - 1.0) ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return the inequality x - 0.5 <= 0, active at 0.5."""
            return ConstraintResiduals([point[0] - 0.5])

        bounds = DesignBox([-2.0], [2.0])
        constrained = verify_constrained_stationarity(objective, [0.5], bounds, constraints=residuals,
            inequality_tolerances=[1e-8], use_relative_step_size=False, typical_x=2.0, evaluation_batch_size=1)
        self.assertTrue(constrained["stationary"])
        np.testing.assert_array_equal(constrained["active_inequalities"], [True])
        self.assertEqual(constrained["gradient_evaluations"], 1)
        free = verify_constrained_stationarity(objective, [0.5], bounds)
        self.assertFalse(free["stationary"])
        measure = free["measure"]
        assert measure is not None
        self.assertGreater(measure, free["threshold"])
        gradient_calls: list[float] = []

        def gradient(point: FloatArray) -> FloatArray:
            """Return the analytic gradient and record the requested design."""
            gradient_calls.append(float(point[0]))
            return np.array([2.0 * (point[0] - 1.0)])

        analytic = verify_constrained_stationarity(objective, [0.5], bounds, objective_value=0.25, gradient=gradient)
        self.assertEqual(gradient_calls, [0.5])
        self.assertFalse(analytic["stationary"])
        with self.assertRaisesRegex(ValueError, "nonlinear tolerances require a constraints callback"):
            verify_constrained_stationarity(objective, [0.5], bounds, inequality_tolerances=[0.0])
        mixed = ConstraintResiduals([0.25, -1.0, -np.inf], [0.5, -0.5])
        self.assertEqual(nonlinear_constraint_violation(mixed), 0.25 + 0.5)
        self.assertEqual(nonlinear_constraint_violation(mixed, equality_residual_weight=0.0), 0.25)
        self.assertEqual(nonlinear_constraint_violation(ConstraintResiduals([np.inf])), np.inf)
        with self.assertRaisesRegex(ValueError, "equality_residual_weight must be finite and nonnegative"):
            nonlinear_constraint_violation(mixed, equality_residual_weight=-1.0)


if __name__ == "__main__":
    unittest.main()
