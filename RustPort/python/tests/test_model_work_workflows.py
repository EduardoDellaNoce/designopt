"""Protect actual model-row budgets, composite evidence, compensation, and custom box hooks."""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np
from numpy.typing import NDArray

from designopt_rust import DesignBox, DesignEvaluation, NativeEvaluator, optimize_box, prediction_range_from_training, trim_box
from designopt_rust.contracts import CompensationDiagnostics, FastForwardDiagnostics, MultiFidelityDiagnostics, TrimOptions, TrimResult

FloatArray = NDArray[np.float64]
BooleanArray = NDArray[np.bool_]


def negative_model(samples: FloatArray) -> DesignEvaluation:
    """Return satisfied performance and physical deficits for every finite row."""
    return DesignEvaluation(-np.ones((len(samples), 1)), -np.ones((len(samples), 1)))


def no_replacement(samples: FloatArray, evaluation: DesignEvaluation) -> BooleanArray:
    """Keep every low-model performance row while native physical policy remains independent."""
    del evaluation
    return np.zeros(len(samples), dtype=bool)


class ModelWorkBehavior(unittest.TestCase):
    """Check native model work without deriving counts from retained histories."""

    def test_multifidelity_default_verifies_every_physical_row(self) -> None:
        """No selected performance row still requires high-model physical verification under verify_all."""
        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(negative_model), no_replacement,
        )
        result = evaluator.evaluate(np.array([[0.0], [1.0]]))
        self.assertEqual(result["termination"], "complete")
        self.assertEqual(result["model_work"], {"total_rows": 4, "low_rows": 2, "high_rows": 2, "base_rows": 0})
        diagnostics = cast(MultiFidelityDiagnostics, result["diagnostics"])
        assert diagnostics is not None
        self.assertIsNone(diagnostics["low_evaluation"])
        self.assertIsNone(diagnostics["performance_selected"])
        self.assertTrue(diagnostics["completed"])

    def test_actual_row_limit_preserves_low_partial_evidence_and_skips_high_callback(self) -> None:
        """A two-row high batch cannot fit after two admitted low rows in a three-row operation."""
        high_calls = 0

        def high(samples: FloatArray) -> DesignEvaluation:
            """Count any high-model invocation; the work cap must prevent it here."""
            nonlocal high_calls
            high_calls += 1
            return negative_model(samples)

        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(high), no_replacement,
        )
        result = evaluator.evaluate([[0.0], [1.0]], model_work={"maximum_rows": 3})
        self.assertEqual(high_calls, 0)
        self.assertEqual(result["termination"], "work_limit")
        self.assertIsNone(result["evaluation"])
        self.assertEqual(result["model_work"]["total_rows"], 2)
        limit = result["work_limit"]
        assert limit is not None
        self.assertEqual(limit["requested_rows"], 2)
        self.assertGreaterEqual(len(result["partial_evaluation"]), 1)
        partial = result["partial_evaluation"][0]
        self.assertEqual(partial["sample_indices"], [0, 1])
        self.assertEqual(partial["evaluation"].n_samples, 2)
        self.assertFalse(any(partial["finalized"]))

    def test_contextual_box_stop_keeps_prior_geometry_and_truthful_actual_work(self) -> None:
        """A composite work stop leaves zero completed logical iterations and its actual low-model counts."""
        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(negative_model), no_replacement,
        )
        bounds = DesignBox([0.0], [1.0])
        result = optimize_box(evaluator, bounds, bounds, options={
            "number_samples": 2, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
        }, model_work={"maximum_rows": 3})
        self.assertEqual(result["termination_reason"], "not_run")
        self.assertEqual(result["termination_reasons"], ["not_run", "work_limit"])
        self.assertEqual(result["n_iterations"], 0)
        self.assertEqual(result["evaluated_rows"], 0)
        model_work = result["model_work"]
        assert model_work is not None
        self.assertEqual(model_work["total_rows"], 2)
        self.assertEqual(model_work["low_rows"], 2)
        self.assertEqual(model_work["high_rows"], 0)
        self.assertTrue(result["partial_evaluation"])
        np.testing.assert_array_equal(result["candidate_box"].lower, bounds.lower)
        np.testing.assert_array_equal(result["candidate_box"].upper, bounds.upper)

    def test_compensation_retention_keeps_native_infinity_and_unrequested_fields_absent(self) -> None:
        """A satisfying start needs one actual model row; inactive deficits remain negative infinity."""
        def inactive(samples: FloatArray) -> DesignEvaluation:
            """Declare inactive performance and no physical requirements for every full design."""
            return DesignEvaluation(np.full((len(samples), 1), -np.inf), np.empty((len(samples), 0)))

        evaluator = NativeEvaluator.compensation(
            NativeEvaluator.leaf(inactive), [True, False], [0.0, 0.0], [1.0, 1.0],
            options={"retention": {"evaluations": True, "designs": True}},
        )
        result = evaluator.evaluate([[0.25]])
        self.assertEqual(result["termination"], "complete")
        self.assertEqual(result["model_work"]["base_rows"], 1)
        evaluation = result["evaluation"]
        assert evaluation is not None
        self.assertTrue(np.isneginf(evaluation.performance_deficit[0, 0]))
        diagnostics = cast(CompensationDiagnostics, result["diagnostics"])
        assert diagnostics is not None
        self.assertIsNone(diagnostics["a_space_path_order"])
        row = diagnostics["samples"][0]
        self.assertEqual(row["status"], "complete")
        self.assertIsNone(row["search_outputs"])
        self.assertIsNone(row["performance_score"])
        selected = row["selected_evaluation"]
        assert selected is not None
        self.assertTrue(np.isneginf(selected.performance_deficit[0, 0]))
        self.assertEqual(selected.physical_feasibility_deficit.shape, (1, 0))

    def test_nested_callback_exception_keeps_original_identity_and_frame(self) -> None:
        """The native child error marker never replaces a Python model's original exception."""
        failure = ValueError("nested leaf marker")

        def broken(samples: FloatArray) -> DesignEvaluation:
            """Raise the known model error from this callback frame."""
            del samples
            raise failure

        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(broken), no_replacement,
        )
        try:
            evaluator.evaluate([[0.0]])
        except ValueError as caught:
            self.assertIs(caught, failure)
            frames: list[str] = []
            trace = caught.__traceback__
            while trace is not None:
                frames.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("broken", frames)
        else:
            self.fail("the original nested callback error was not raised")
        with self.assertRaises(TypeError):
            evaluator.evaluate([[0.0]], model_work={"maximum_rows": cast(int, True)})

    def test_custom_box_sampler_receives_seed_and_owned_arrays(self) -> None:
        """A supplied sampler controls samples; native code still checks containment and counts."""
        seeds: list[int] = []
        arrays: list[FloatArray] = []

        def sampler(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Return a contained midpoint batch and record its independent native seed."""
            seeds.append(seed)
            samples = np.repeat(((bounds.lower + bounds.upper) / 2.0)[None, :], count, axis=0)
            arrays.append(samples)
            return samples

        bounds = DesignBox([0.0], [1.0])
        result = optimize_box(negative_model, bounds, bounds, options={
            "number_samples": 2, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0, "save_evaluated_samples": True,
        }, sampler=sampler, seed=5)
        self.assertEqual(len(seeds), 1)
        self.assertIsInstance(seeds[0], int)
        stored = result["iterations"][0]["samples"]
        assert stored is not None
        arrays[0][:] = 99.0
        np.testing.assert_array_equal(stored, [[0.5], [0.5]])
        self.assertEqual(result["evaluated_rows"], 2)

    def test_prediction_range_rejection_preserves_raw_evidence_and_empty_groups(self) -> None:
        """Native trust rejection skips outside-range predictions and retains positive infinity for their unavailable measures."""
        def predict(samples: FloatArray) -> FloatArray:
            """Return one finite response measure per sample row."""
            return -np.ones((len(samples), 1))

        evaluator = NativeEvaluator.prediction(predict,
            performance_range=DesignBox([0.0], [1.0]), retain_diagnostics=True)
        result = evaluator.evaluate([[0.5], [2.0]])
        evaluation = result["evaluation"]
        assert evaluation is not None
        self.assertEqual(evaluation.performance_deficit[0, 0], -1.0)
        self.assertTrue(np.isposinf(evaluation.performance_deficit[1, 0]))
        self.assertEqual(evaluation.physical_feasibility_deficit.shape, (2, 0))
        diagnostics = cast(FastForwardDiagnostics, result["diagnostics"])
        assert diagnostics is not None
        np.testing.assert_array_equal(diagnostics["performance_prediction_range_valid"], [True, False])
        np.testing.assert_array_equal(diagnostics["performance_measure"], [[-1.0], [np.inf]])
        self.assertEqual(diagnostics["physical_feasibility_measure"].shape, (2, 0))

    def test_empty_training_trust_retains_response_schema_validation(self) -> None:
        """Explicit universal rejection preserves trained design/response widths and still rejects wrong predictor shapes."""
        trust = prediction_range_from_training([[0.0], [1.0]], [[1.0], [2.0]], empty_policy="reject_all")
        self.assertEqual(trust.kind, "training_data")
        self.assertIsNone(trust.bounds)
        self.assertEqual(trust.design_dimension, 1)
        self.assertEqual(trust.response_width, 1)

        def wrong_width(samples: FloatArray) -> FloatArray:
            """Return two response columns despite a one-response training schema."""
            return -np.ones((len(samples), 2))

        evaluator = NativeEvaluator.prediction(wrong_width, performance_range=trust)
        with self.assertRaises(RuntimeError):
            evaluator.evaluate([[0.5]])

    def test_box_strategy_hooks_keep_native_labels_and_checked_trimming(self) -> None:
        """Custom score/order/growth/trimmer strategies retain native satisfaction and independent callback storage."""
        observed_growth: list[float] = []

        def evaluate(samples: FloatArray) -> DesignEvaluation:
            """Label coordinates at most one-half as satisfying the performance requirement."""
            return DesignEvaluation(samples - 0.5)

        def sampler(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Interpolate a repeatable unit-coordinate pattern through the native checked box mapping."""
            del seed
            unit = np.resize(np.array([[0.2], [0.8]]), (count, 1))
            return bounds.interpolate(unit)

        def good_score(deficits: FloatArray, weights: FloatArray) -> FloatArray:
            """Edit independent score inputs and return finite ranks without changing native satisfaction labels."""
            deficits[:] = 99.0
            weights[:] = 0.0
            return -np.ones(len(deficits))

        def order(scores: FloatArray) -> list[list[int]]:
            """Request one complete reverse permutation of local exclusion indices."""
            return [list(reversed(range(len(scores))))]

        def growth(purity: float, target: float, dimension: int, added_fraction: float) -> float:
            """Return an explicit native-validated growth multiplier after recording the observed purity."""
            del target, dimension, added_fraction
            observed_growth.append(purity)
            return 0.5

        def trimmer(samples: FloatArray, viable: BooleanArray, orders: list[list[int]],
                    candidate: DesignBox, options: TrimOptions) -> TrimResult:
            """Delegate geometric trimming to the native algorithm using the callback's owned inputs."""
            return trim_box(samples, viable, orders, candidate, options=options)

        bounds = DesignBox([0.0], [1.0])
        result = optimize_box(evaluate, bounds, bounds, options={
            "number_samples": 4, "maximum_exploration_iterations": 2,
            "maximum_consolidation_iterations": 0, "fixed_exploration_iterations": True,
            "do_not_adapt_on_full_purity": False, "apply_leanness": "never",
            "save_labels": True, "save_evaluated_samples": True,
        }, sampler=sampler, trimmer=trimmer, growth_adaptation=growth,
           scorers={"performance_good": good_score}, ordering=order)
        self.assertEqual(result["n_iterations"], 2)
        self.assertTrue(observed_growth)
        for iteration in result["iterations"]:
            labels = iteration["labels"]
            samples = iteration["samples"]
            assert labels is not None and samples is not None
            np.testing.assert_array_equal(labels["is_good_performance"], samples[:, 0] <= 0.5)
