"""Protect ownership, numerical signals, and Python callback behavior."""

import unittest
from collections.abc import Callable

import numpy as np

from designoptrs import (
    BoxIteration, BoxOptimizationResult, DesignBox, DesignEvaluation,
    PointIteration, PointOptimizationResult, box_sso_defaults, limited_memory_bfgs,
    measure_to_deficit, optimize_box, region_trimming_candidates, sample_box, score_deficits,
    trim_box,
)
from designoptrs.contracts import FloatArray


class NativeCoreBehavior(unittest.TestCase):
    """Check public numerical behavior without depending on binding internals."""

    def test_boxes_copy_inputs_and_preserve_fixed_coordinates(self) -> None:
        """Bound edits cannot change native records or their sampled fixed values."""
        lower = np.array([-1.0, 2.0])
        bounds = DesignBox(lower, [1.0, 2.0])
        lower[0] = 100.0
        exposed = bounds.lower
        exposed[0] = 100.0
        np.testing.assert_array_equal(bounds.lower, [-1.0, 2.0])
        samples = sample_box(bounds, 12, seed=7)
        np.testing.assert_array_equal(samples[:, 1], np.full(12, 2.0))
        np.testing.assert_array_equal(samples, sample_box(bounds, 12, seed=7))
        self.assertTrue(np.all(bounds.contains(samples)))
        np.testing.assert_array_equal(bounds.contains([[-1.0, 2.0], [1.0, 2.0]]), [True, True])

    def test_signed_infinities_and_empty_groups_keep_truthful_labels(self) -> None:
        """Inactive requirements remain feasible; infinite violations remain rejected."""
        deficits = np.array([[-4.0, -1.0], [3.0, 4.0], [-np.inf, -np.inf], [np.inf, -1.0]])
        evaluation = DesignEvaluation(deficits)
        deficits[0, 0] = 99.0
        self.assertEqual(evaluation.n_samples, 4)
        self.assertEqual(evaluation.physical_feasibility_deficit.shape, (4, 0))
        labels, scores = score_deficits(evaluation.performance_deficit)
        np.testing.assert_array_equal(labels, [True, False, True, False])
        np.testing.assert_allclose(scores[:3], [-2.0, 5.0, -1.0])
        self.assertTrue(np.isposinf(scores[3]))
        empty_labels, empty_scores = score_deficits(np.empty((2, 0)))
        np.testing.assert_array_equal(empty_labels, [True, True])
        np.testing.assert_array_equal(empty_scores, [-1.0, -1.0])
        with self.assertRaises(ValueError):
            DesignEvaluation([[np.nan]])
        with self.assertRaises(TypeError):
            DesignBox(np.array([1.0 + 2.0j]), [2.0])

    def test_requirement_conversion_preserves_inactive_infinite_responses(self) -> None:
        """Inactive limits skip subtraction; returned scales describe the actual conversion."""
        deficits, factors = measure_to_deficit(
            [[-np.inf, np.inf], [0.0, 2.0]],
            lower_limit=np.nan, upper_limit=[1.0, np.nan],
            normalization_factor=[2.0, 1.0], weight=2.0,
        )
        np.testing.assert_array_equal(factors, [2.0, 1.0])
        np.testing.assert_array_equal(deficits, [[-np.inf, -np.inf], [-0.25, -np.inf]])


class NativeWorkflowBehavior(unittest.TestCase):
    """Check native workflows through their installed public Python interfaces."""

    def test_point_solver_reports_stationarity_and_unavailable_budget_values(self) -> None:
        """A smooth quadratic converges; a zero call budget preserves absent scalars."""
        calls = 0

        def objective(point: FloatArray) -> float:
            """Return a finite quadratic scalar and count the invoked work."""
            nonlocal calls
            calls += 1
            value = float((point[0] - 0.25) ** 2)
            point[0] = 99.0  # Callback arrays do not alias solver designs.
            return value

        def gradient(point: FloatArray) -> FloatArray:
            """Differentiate the complete scalar at the copied one-coordinate point."""
            return np.array([2.0 * (point[0] - 0.25)])

        bounds = DesignBox([0.0], [1.0])
        result = limited_memory_bfgs(objective, [0.9], bounds, gradient=gradient)
        self.assertTrue(result["success"])
        self.assertTrue(result["feasible"])
        self.assertEqual(result["status"], "converged")
        np.testing.assert_allclose(result["point"], [0.25], atol=1e-6)
        self.assertEqual(result["counts"]["objective"], calls)
        self.assertIsNotNone(result["projected_gradient_norm"])
        numerical = limited_memory_bfgs(objective, [0.9], bounds, options={"retain_history": False})
        self.assertTrue(numerical["success"])
        self.assertEqual(numerical["history"], [])
        calls_before = calls
        stopped = limited_memory_bfgs(objective, [0.9], bounds, options={"max_evaluations": 0})
        self.assertEqual(calls, calls_before)
        self.assertFalse(stopped["success"])
        self.assertEqual(stopped["status"], "max_evaluations")
        self.assertIsNone(stopped["objective_value"])
        self.assertIsNone(stopped["initial_objective_value"])
        self.assertIsNone(stopped["projected_gradient_norm"])

    def test_box_workflow_keeps_counts_diagnostics_and_callback_copies(self) -> None:
        """Retained samples do not alias callback arrays; counts remain when history is disabled."""
        received: list[FloatArray] = []

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Return one satisfied performance requirement per sample row."""
            received.append(samples)
            return DesignEvaluation(np.full((samples.shape[0], 1), -1.0))

        bounds = DesignBox([-1.0], [1.0])
        initial = DesignBox([-0.25], [0.25])
        result = optimize_box(evaluator, initial, bounds, seed=17, options={
            "number_samples": 8, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0, "apply_leanness": "never",
            "save_evaluated_samples": True, "save_evaluation": True, "save_labels": True,
        })
        self.assertEqual(result["n_iterations"], 1)
        self.assertEqual(result["evaluated_rows"], 8)
        self.assertEqual(result["evaluation_batches"], 1)
        self.assertEqual(result["termination_reason"], "iteration-limit")
        self.assertIsNotNone(result["random_provenance"])
        provenance = result["random_provenance"]
        assert provenance is not None
        self.assertEqual(provenance["seed"], 17)
        record = result["iterations"][0]
        retained = record["samples"]
        assert retained is not None
        received[0][:] = 99.0
        self.assertTrue(np.all(bounds.contains(retained)))
        self.assertIsNotNone(record["evaluation"])
        self.assertIsNotNone(record["labels"])
        self.assertIsNone(record["candidate_box_before_trim"])
        observed: list[BoxIteration] = []

        def stop_after_step(record: BoxIteration) -> bool:
            """Observe one completed step and request ordinary termination."""
            observed.append(record)
            return True

        stopped = optimize_box(evaluator, initial, bounds, progress=stop_after_step, options={
            "number_samples": 4, "maximum_iterations": 4, "retain_history": False,
        })
        self.assertEqual(stopped["iterations"], [])
        self.assertEqual(stopped["n_iterations"], len(observed))
        self.assertEqual(stopped["termination_reason"], "stopped")
        defaults = box_sso_defaults()
        self.assertEqual(defaults["trimming"]["passes"], "full")

    def test_trimming_keeps_inclusive_boundary_conflicts_visible(self) -> None:
        """Coincident viable and excluded samples retain a truthful residual count."""
        result = trim_box([[0.0], [0.0]], [True, False], [[1]], DesignBox([-1.0], [1.0]))
        with self.assertRaises(TypeError):
            trim_box([[0.0], [0.0]], [float("nan"), 0.0], [[1]], DesignBox([-1.0], [1.0]))
        self.assertEqual(result["residual_exclusions"], 1)
        self.assertTrue(result["search_complete"])
        self.assertTrue(result["candidate_box"].contains([[0.0]])[0])

    def test_trimming_workers_keep_the_serial_results(self) -> None:
        """Three native workers give the box trim and the planar proposals of one worker.

        Protects the `workers` options of `trim_box` and of planar proposals against changed results,
        a zero count, and a Python measure callback that would have to run on a worker thread.
        """
        rows = np.arange(300)
        samples = np.column_stack([((rows * (11 + 4 * j) + 3 * j) % 307) / 307.0 for j in range(3)])
        viable = rows % 3 != 0
        rejected = [int(row) for row in rows[:120] if not viable[row]]
        orders = [rejected, rejected[::-1]]
        bounds = DesignBox([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        serial = trim_box(samples[:120], viable[:120], orders, bounds, options={"passes": "full"})
        parallel = trim_box(samples[:120], viable[:120], orders, bounds,
                            options={"passes": "full", "workers": 3})
        np.testing.assert_array_equal(serial["candidate_box"].lower, parallel["candidate_box"].lower)
        np.testing.assert_array_equal(serial["candidate_box"].upper, parallel["candidate_box"].upper)
        for name in ("measure", "passes_completed", "search_complete", "residual_exclusions"):
            self.assertEqual(serial[name], parallel[name])
        keep = (rows != 0) & (rows % 7 != 0)
        one = region_trimming_candidates(samples, 0, keep)
        three = region_trimming_candidates(samples, 0, keep, options={"workers": 3})
        self.assertEqual(len(one), len(three))
        for first, second in zip(one, three, strict=True):
            np.testing.assert_array_equal(first["removal"], second["removal"])
            for field in ("anchor", "inward_normal", "normalization"):
                np.testing.assert_array_equal(first["cut"]["planar"][field], second["cut"]["planar"][field])
        with self.assertRaises(ValueError):
            trim_box(samples[:120], viable[:120], orders, bounds, options={"workers": 0})

        def evaluator(designs: FloatArray) -> DesignEvaluation:
            """Return one satisfied performance requirement per design."""
            return DesignEvaluation(np.full((designs.shape[0], 1), -1.0))

        with self.assertRaises(ValueError):
            optimize_box(evaluator, DesignBox([-0.25], [0.25]), DesignBox([-1.0], [1.0]),
                         measure=lambda box, fraction: 1.0, options={"trimming": {"workers": 3}})

    def test_python_callback_exceptions_keep_the_original_exception(self) -> None:
        """All scalar, derivative, evaluator, measure, and progress failures retain identity."""
        sentinel = LookupError("original callback exception")
        bounds = DesignBox([-1.0], [1.0])

        def objective(point: FloatArray) -> float:
            """Return a smooth finite scalar for non-objective callback checks."""
            return float((point[0] - 0.25) ** 2)

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Return one satisfied requirement for every sample."""
            return DesignEvaluation(np.full((len(samples), 1), -1.0))

        def scalar_failure(point: FloatArray) -> float:
            """Raise the retained scalar callback exception."""
            raise sentinel

        def gradient_failure(point: FloatArray) -> FloatArray:
            """Raise the retained derivative callback exception."""
            raise sentinel

        def evaluator_failure(samples: FloatArray) -> DesignEvaluation:
            """Raise the retained evaluator callback exception."""
            raise sentinel

        def point_progress_failure(record: PointIteration) -> bool:
            """Raise the retained point-progress callback exception."""
            raise sentinel

        def box_progress_failure(record: BoxIteration) -> bool:
            """Raise the retained box-progress callback exception."""
            raise sentinel

        def measure_failure(box: DesignBox, fraction: float) -> float:
            """Raise the retained geometric-measure callback exception."""
            raise sentinel

        actions: list[tuple[str, Callable[[], PointOptimizationResult | BoxOptimizationResult]]] = [
            ("objective", lambda: limited_memory_bfgs(scalar_failure, [0.9], bounds)),
            ("gradient", lambda: limited_memory_bfgs(objective, [0.9], bounds, gradient=gradient_failure)),
            ("point progress", lambda: limited_memory_bfgs(objective, [0.9], bounds, progress=point_progress_failure)),
            ("evaluator", lambda: optimize_box(evaluator_failure, bounds, bounds, options={"number_samples": 4})),
            ("box progress", lambda: optimize_box(evaluator, bounds, bounds, progress=box_progress_failure, options={"number_samples": 4})),
            ("measure", lambda: optimize_box(evaluator, bounds, bounds, measure=measure_failure, options={"number_samples": 4})),
        ]
        for name, action in actions:
            with self.subTest(callback=name), self.assertRaises(LookupError) as context:
                action()
            self.assertIs(context.exception, sentinel)


if __name__ == "__main__":
    unittest.main()
