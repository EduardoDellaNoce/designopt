"""Protect native line evidence and the safe owned-point custom-search generator protocol."""

from collections.abc import Generator
from typing import Literal, TypedDict
import unittest

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    DesignBox,
    approximate_wolfe_search,
    backtracking_search,
    golden_section_search,
    limited_memory_bfgs,
    optimize_gradient,
    strong_wolfe_search,
)
from designoptrs.contracts import CustomLineSearchSelection, FloatArray


class Selection(TypedDict):
    """Return a custom multiplier and completion flag without invented trial evidence."""

    step_size: float
    converged: bool


class NativeLineSearchBehavior(unittest.TestCase):
    """Check actual work, selected endpoints, optional values, and original callback failures."""

    def test_wolfe_evidence_and_gradient_errors_reach_the_caller(self) -> None:
        """A known initial slope saves a callback. Retention does not change the acceptance evidence."""
        def scalar(point: FloatArray) -> float:
            return float(point[0] ** 2)

        def gradient(point: FloatArray) -> FloatArray:
            return np.array([2.0 * point[0]])

        for search, reason in ((strong_wolfe_search, "strong-wolfe"), (approximate_wolfe_search, "wolfe")):
            result = search(scalar, [1.0], [-1.0], 2.0, trial_gradient=gradient,
                directional_derivative=-2.0, options={"retain_history": False})
            self.assertEqual(result["acceptance_condition"], reason)
            self.assertEqual(result["n_gradient_evaluations"], 1)
            self.assertEqual(result["history"], [])
            settings = result["wolfe_options"]
            trial = result["accepted_trial"]
            assert settings is not None and trial is not None
            self.assertFalse(settings["retain_history"])
            self.assertEqual(trial["directional_derivative"], 0.0)

        sentinel = LookupError("trial gradient failed")

        def fail(point: FloatArray) -> FloatArray:
            raise sentinel

        with self.assertRaises(LookupError) as caught:
            strong_wolfe_search(scalar, [1.0], [-1.0], 2.0, trial_gradient=fail)
        self.assertIs(caught.exception, sentinel)

        result_bfgs = limited_memory_bfgs(scalar, [1.0], DesignBox([-2.0], [2.0]), gradient=gradient,
            options={"line_search": {"kind": "approximate-wolfe-search"}})
        self.assertTrue(result_bfgs["success"])
        self.assertEqual(result_bfgs["history"][0]["line_search"]["acceptance_condition"], "wolfe")

    def test_custom_gradient_probe_reuses_the_accepted_derivative(self) -> None:
        """The custom generator can inspect the derivative without exposing the solver's gradient buffer."""
        def search(point: FloatArray, direction: FloatArray, maximum_step: float) -> Generator[
            FloatArray | tuple[Literal["trial_gradient"], FloatArray], float | FloatArray, Selection
        ]:
            trial = point + 0.5 * direction
            yield trial
            derivative = yield ("trial_gradient", trial)
            assert isinstance(derivative, np.ndarray)
            np.testing.assert_array_equal(derivative, [0.0])
            derivative[:] = 99.0
            return {"step_size": 0.5, "converged": True}

        result = optimize_gradient("quasi-newton", lambda x: float(x[0] ** 2), [1.0],
            DesignBox([-2.0], [2.0]), gradient=lambda x: np.array([2.0 * x[0]]), line_search=search)
        self.assertTrue(result["success"])
        self.assertEqual(result["counts"]["gradient"], 2)
        line = result["history"][0]["line_search"]
        assert line is not None
        self.assertEqual(line["n_gradient_evaluations"], 1)

    def test_standalone_search_evaluates_its_final_selection_and_counts_actual_work(self) -> None:
        """The final interpolation scalar provides selection evidence in both result and trace."""
        calls = 0

        def scalar(point: FloatArray) -> float:
            """Count one finite quadratic observation and mutate its owned input copy."""
            nonlocal calls
            calls += 1
            value = float((point[0] - 0.25) ** 2)
            point[:] = 999.0
            return value

        result = golden_section_search(scalar, [0.0], [1.0], 1.0,
            starting_value=0.0625)
        self.assertEqual(result["n_evaluations"], calls)
        self.assertIsNotNone(result["objective_value"])
        self.assertIsNotNone(result["history"][-1]["objective_value"])
        self.assertEqual(result["history"][-1]["phase"], "quadratic_interpolation")
        for record in result["history"]:
            lower, upper = record["working_interval"]
            self.assertLessEqual(lower, upper)
        armijo = backtracking_search(scalar, [0.0], [1.0], 1.0, directional_derivative=-0.5)
        self.assertTrue(armijo["converged"])
        armijo_value = armijo["objective_value"]
        assert armijo_value is not None
        self.assertLess(armijo_value, 0.0625)

    def test_custom_probe_work_and_selected_endpoint_are_independently_counted(self) -> None:
        """A generator receives copied arrays and cannot substitute its completion flag for stationarity."""
        calls = 0
        closed: list[bool] = []

        def scalar(point: FloatArray) -> float:
            """Return the finite physical scalar and count each actual model invocation."""
            nonlocal calls
            calls += 1
            return float((point[0] - 0.25) ** 2)

        def gradient(point: FloatArray) -> FloatArray:
            """Return the analytic gradient without numerical objective probes."""
            return np.array([2.0 * (point[0] - 0.25)])

        def search(point: FloatArray, direction: FloatArray, maximum_step: float) -> Generator[FloatArray, float, Selection]:
            """Request an interior point, then return an explicitly unconverged admissible multiplier."""
            try:
                step = min(0.25, maximum_step)
                value = yield point + step * direction
                self.assertTrue(np.isfinite(value))
                point[:] = 999.0
                direction[:] = 999.0
                return {"step_size": step, "converged": False}
            finally:
                closed.append(True)

        result = optimize_gradient("steepest-descent", scalar, [0.9], DesignBox([0.0], [1.0]),
            gradient=gradient, line_search=search, options={"max_iterations": 1, "normalize_direction": False})
        self.assertEqual(result["counts"]["objective"], calls)
        self.assertEqual(closed, [True])
        line = result["history"][0]["line_search"]
        assert line is not None
        self.assertEqual(line["n_evaluations"], 1)
        self.assertFalse(line["converged"])
        self.assertEqual(line["history"], [])
        np.testing.assert_allclose(result["point"], [0.9])
        self.assertEqual(result["counts"]["objective"], 2)
        self.assertEqual(result["status"], "no_feasible_step")

    def test_custom_generator_errors_and_invalid_probes_do_not_escape_native_validation(self) -> None:
        """Generator send failures keep identity; outside-box requests never reach the objective."""
        sentinel = LookupError("custom generator send failed")

        def failed(point: FloatArray, direction: FloatArray, maximum_step: float) -> Generator[FloatArray, float, Selection]:
            """Raise after one counted request to exercise generator send propagation."""
            yield point.copy()
            raise sentinel

        with self.assertRaises(LookupError) as context:
            optimize_gradient("steepest-descent", lambda point: float(point[0] ** 2), [0.5],
                DesignBox([0.0], [1.0]), line_search=failed)
        self.assertIs(context.exception, sentinel)

        def outside(point: FloatArray, direction: FloatArray, maximum_step: float) -> Generator[FloatArray, float, Selection]:
            """Yield an inadmissible request that must fail before model evaluation."""
            yield np.array([2.0])
            return {"step_size": 0.0, "converged": False}

        with self.assertRaisesRegex(ValueError, "box-feasible"):
            optimize_gradient("steepest-descent", lambda point: float(point[0] ** 2), [0.5],
                DesignBox([0.0], [1.0]), line_search=outside)
        with self.assertRaises(TypeError):
            golden_section_search(lambda point: True, [0.0], [1.0], 1.0)
        with self.assertRaises(TypeError):
            golden_section_search(lambda point: 1.0, [0.0], [1.0], True)

    def test_custom_trace_keeps_optional_values_and_validates_supplied_probe_counts(self) -> None:
        """Custom phase labels and intervals survive conversion; reported counts must match actual requests."""
        def search(point: FloatArray, direction: FloatArray, maximum_step: float) -> Generator[FloatArray, float, CustomLineSearchSelection]:
            """Request one admissible endpoint and retain an explicitly unevaluated diagnostic record."""
            step = min(0.25, maximum_step)
            endpoint = point + step * direction
            yield endpoint.copy()
            return {"step_size": step, "converged": True, "n_trials": 1, "iterations": [{
                "iteration": 7, "phase": "fixture_proposal", "step_size": step,
                "point": endpoint, "objective_value": None, "working_interval": (0.0, maximum_step),
            }]}

        result = optimize_gradient("steepest-descent", lambda point: float((point[0] - 0.25) ** 2),
            [0.9], DesignBox([0.0], [1.0]), gradient=lambda point: np.array([2.0 * (point[0] - 0.25)]),
            line_search=search, options={"max_iterations": 1, "normalize_direction": False})
        line = result["history"][0]["line_search"]
        assert line is not None
        self.assertEqual(line["n_evaluations"], 1)
        self.assertEqual(len(line["history"]), 1)
        self.assertEqual(result["counts"]["objective"], 2)
        np.testing.assert_allclose(result["point"], [0.575])
        record = line["history"][0]
        self.assertEqual(record["phase"], "fixture_proposal")
        self.assertEqual(record["iteration"], 7)
        self.assertIsNone(record["objective_value"])
        self.assertIsInstance(record["working_interval"], tuple)
        self.assertEqual(record["working_interval"][0], 0.0)

        def incorrect_count(point: FloatArray, direction: FloatArray, maximum_step: float) -> CustomLineSearchSelection:
            """Claim one request despite returning directly without any native scalar probe."""
            return {"step_size": 0.25, "converged": False, "n_trials": 1}

        with self.assertRaisesRegex(ValueError, "n_trials.*actual"):
            optimize_gradient("steepest-descent", lambda point: float(point[0] ** 2), [0.5],
                DesignBox([0.0], [1.0]), line_search=incorrect_count)

    def test_standalone_searches_minimize_the_evaluator_merit_with_constraints(self) -> None:
        """Constraints and an evaluation record switch both standalone line searches to the native evaluator merit."""
        def objective(point: FloatArray) -> float:
            """Return a smooth scalar with its minimum at 1."""
            return float((point[0] - 1.0) ** 2)

        def residuals(point: FloatArray) -> ConstraintResiduals:
            """Return the inequality x - 0.5 <= 0."""
            return ConstraintResiduals([point[0] - 0.5])

        plain = golden_section_search(objective, [0.0], [1.0], 2.0)
        self.assertIsNone(plain["accepted_evaluation"])
        merit = golden_section_search(objective, [0.0], [1.0], 2.0, constraints=residuals,
            evaluation={"penalty_constant": 1e-3})
        record = merit["accepted_evaluation"]
        assert record is not None
        self.assertEqual(record["objective"], merit["objective_value"])
        self.assertLess(merit["step_size"], plain["step_size"])
        # The golden-section default tolerance leaves the step within a few percent of the merit minimizer 501/1001.
        self.assertAlmostEqual(merit["step_size"], 501.0 / 1001.0, delta=0.05)
        armijo = backtracking_search(objective, [0.0], [1.0], 1.0, constraints=residuals,
            evaluation={"penalty_constant": 1e-3})
        self.assertIsNotNone(armijo["accepted_evaluation"])
        with self.assertRaisesRegex(ValueError, "nonlinear tolerances require a constraints callback"):
            golden_section_search(objective, [0.0], [1.0], 2.0, inequality_tolerances=[0.0])


if __name__ == "__main__":
    unittest.main()
