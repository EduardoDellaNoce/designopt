"""Protect native evaluator row counts, compensation evidence, prediction trust, custom box hooks, and native run calls."""

from __future__ import annotations

import unittest
from typing import cast

import numpy as np
from numpy.typing import NDArray

from designoptrs import ComponentLayout, DesignBox, DesignEvaluation, NativeEvaluator, box_sso_defaults, component_phase_iterations, component_sso_defaults, initialize_component_regions, optimize_box, optimize_components, prediction_range_from_training, run_box_batch, trim_box
from designoptrs.contracts import BoxSsoOptions, CompensationDiagnostics, CompensationOptions, ComponentSsoOptions, FastForwardDiagnostics, MultiFidelityDiagnostics, PerformanceScorerCallbacks, TrimOptions, TrimResult
from designoptrs.contracts import MultiFidelityEvaluationMetadata

FloatArray = NDArray[np.float64]
BooleanArray = NDArray[np.bool_]


def negative_model(samples: FloatArray) -> DesignEvaluation:
    """Return satisfied performance and physical deficits for every finite row."""
    return DesignEvaluation(-np.ones((len(samples), 1)), -np.ones((len(samples), 1)))


def no_replacement(samples: FloatArray, evaluation: DesignEvaluation) -> BooleanArray:
    """Keep every low-model performance row while native physical policy remains independent."""
    del evaluation
    return np.zeros(len(samples), dtype=bool)


class NativeEvaluatorBehavior(unittest.TestCase):
    """Check native evaluator results and the row counts in their diagnostics."""

    def test_multifidelity_default_trusts_low_fidelity_rows(self) -> None:
        """Protect the trust-low-fidelity default: unselected rows never reach the high model."""
        high_calls = 0

        def high(samples: FloatArray) -> DesignEvaluation:
            """Count each high-model invocation."""
            nonlocal high_calls
            high_calls += 1
            return negative_model(samples)

        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(high), no_replacement,
        )
        evaluation = evaluator(np.array([[0.0], [1.0]]))
        self.assertEqual(evaluation.n_samples, 2)
        self.assertEqual(high_calls, 0)
        diagnostics = cast(MultiFidelityDiagnostics, evaluator.diagnostics)
        assert diagnostics is not None
        self.assertEqual(diagnostics["low_rows"], 2)
        self.assertEqual(diagnostics["high_rows"], 0)
        self.assertEqual(diagnostics["physical_policy"], "trust-low-fidelity")
        self.assertIsNone(diagnostics["low_evaluation"])
        self.assertTrue(diagnostics["completed"])

    def test_multifidelity_verify_all_evaluates_every_physical_row(self) -> None:
        """Protect the verify-all policy: every physical row reaches the high model."""
        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(negative_model), no_replacement,
            physical_policy="verify-all",
        )
        evaluator(np.array([[0.0], [1.0]]))
        diagnostics = cast(MultiFidelityDiagnostics, evaluator.diagnostics)
        assert diagnostics is not None
        self.assertEqual(diagnostics["high_rows"], 2)

    def test_native_evaluator_reports_hyphenated_box_termination(self) -> None:
        """Protect B-01: box results report the native termination names."""
        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(negative_model), no_replacement,
        )
        bounds = DesignBox([0.0], [1.0])
        result = optimize_box(evaluator, bounds, bounds, options={
            "number_samples": 2, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0,
        })
        self.assertEqual(result["n_iterations"], 1)
        self.assertEqual(result["evaluated_rows"], 2)
        self.assertNotIn("_", result["termination_reason"])
        for reason in result["termination_reasons"]:
            self.assertNotIn("_", reason)

    def test_default_records_reenter_as_options(self) -> None:
        """Protect B-01: every native name in a default record is accepted back as an option value."""
        defaults = box_sso_defaults()
        for key in ("requirement_space", "trimming_order", "apply_leanness", "growth_adaptation"):
            self.assertNotIn("_", defaults[key])
        bounds = DesignBox([0.0], [1.0])
        optimize_box(negative_model, bounds, bounds, options={
            "number_samples": 2, "maximum_iterations": 1,
            "requirement_space": defaults["requirement_space"],
            "trimming_order": defaults["trimming_order"],
            "apply_leanness": defaults["apply_leanness"],
            "growth_adaptation": defaults["growth_adaptation"],
        })
        components = component_sso_defaults()
        self.assertEqual(components["trimming"]["passes"], "reduced")
        self.assertEqual(components["trimming"]["order"], "score-ascending-then-descending")

    def test_box_and_component_runs_reject_physical_scoring_keys(self) -> None:
        """Protect the PSF-02 follow-up: box and component runs keep no physical score.

        The physical scoring policy, the physical weights, and the physical scorers would change no output,
        so they are not options. Each such key raises ValueError before any model call, without an alias,
        and the default records do not list it.
        """
        calls: list[int] = []

        def counted_model(samples: FloatArray) -> DesignEvaluation:
            """Record the batch size and return satisfied deficits."""
            calls.append(len(samples))
            return negative_model(samples)

        def zero_score(deficits: FloatArray, weights: FloatArray) -> FloatArray:
            """Return one zero rank per deficit row."""
            del weights
            return np.zeros(len(deficits))

        bounds = DesignBox([0.0], [1.0])
        run: BoxSsoOptions = {"number_samples": 2, "maximum_iterations": 1}
        for key, value in (("physical_scoring", {"good": "worst-case"}), ("physical_weights", 1.0)):
            with self.subTest(option=key):
                self.assertNotIn(key, box_sso_defaults())
                self.assertNotIn(key, component_sso_defaults())
                with self.assertRaises(ValueError):
                    optimize_box(counted_model, bounds, bounds, options=cast(BoxSsoOptions, {**run, key: value}))
                with self.assertRaises(ValueError):
                    component_phase_iterations(options=cast(ComponentSsoOptions, {key: value}))
        for key in ("physical_good", "physical_bad"):
            with self.subTest(scorer=key):
                with self.assertRaises(ValueError):
                    optimize_box(counted_model, bounds, bounds, options=run,
                                 scorers=cast(PerformanceScorerCallbacks, {key: zero_score}))
        self.assertEqual(calls, [])

    def test_multifidelity_metadata_keeps_both_member_objects(self) -> None:
        """Protect the multi-fidelity evaluation metadata record.

        A multi-fidelity evaluation reports the performance selection and the metadata objects of both fidelity
        calls by identity. Regression: the native record reads as None, or a member object is copied.
        """
        low_tag = ["low"]
        high_tag = {"high": 1}

        def low(samples: FloatArray) -> DesignEvaluation:
            """Return satisfied deficits with the low-fidelity metadata object."""
            return DesignEvaluation(-np.ones((len(samples), 1)), metadata=low_tag)

        def high(samples: FloatArray) -> DesignEvaluation:
            """Return satisfied deficits with the high-fidelity metadata object."""
            return DesignEvaluation(-np.ones((len(samples), 1)), metadata=high_tag)

        def first_row(samples: FloatArray, evaluation: DesignEvaluation) -> BooleanArray:
            """Select only the first row for high fidelity."""
            del evaluation
            return np.arange(len(samples)) == 0

        evaluator = NativeEvaluator.multi_fidelity(NativeEvaluator.leaf(low), NativeEvaluator.leaf(high), first_row)
        metadata = cast(MultiFidelityEvaluationMetadata, evaluator(np.array([[0.0], [1.0]])).metadata)
        np.testing.assert_array_equal(metadata["is_uncertain"], [True, False])
        self.assertIs(metadata["low_fidelity_evaluation_metadata"], low_tag)
        self.assertIs(metadata["high_fidelity_evaluation_metadata"], high_tag)

    def test_batched_starts_keep_row_metadata_through_the_callback(self) -> None:
        """Protect start_batch_row_metadata and the metadata of compensation base records.

        One base call evaluates both starts. The callback receives the call metadata and the zero-based row and
        returns the metadata of that start, which the selected start keeps. Without the callback a batched start
        has no metadata. A verified optimizer proposal keeps its base metadata in the retained base record.
        Regression: batched starts lose the base metadata, or base records omit evaluation_metadata.
        """
        calls: list[int] = []

        def base(samples: FloatArray) -> DesignEvaluation:
            """Return a row-independent deficit and the call number as metadata."""
            calls.append(len(samples))
            return DesignEvaluation((1.0 - samples[:, 1:2]), metadata={"call": len(calls) - 1})

        received: list[tuple[object, int]] = []

        def derive(call: object, row: int) -> tuple[object, int]:
            """Record the call metadata and return the metadata of one start."""
            received.append((call, row))
            return (call, row)

        options: CompensationOptions = {
            "initial_design": [0.0], "additional_starts": [[1.0]], "use_center": False, "use_closest": False,
            "do_not_optimize_if_initial_is_valid": False, "batch_start_evaluation": True,
            "maximum_optimizations": 0, "retention": {"designs": True, "evaluations": True},
        }
        for callback in (derive, None):
            calls.clear()
            evaluator = NativeEvaluator.compensation(
                NativeEvaluator.leaf(base), [True, False], [0.0], [1.0], options=options,
                start_batch_row_metadata=callback)
            evaluator([[0.25]])
            self.assertEqual(calls, [2])
            diagnostics = cast(CompensationDiagnostics, evaluator.diagnostics)
            row = diagnostics["samples"][0]
            selected = row["selected_evaluation"]
            assert selected is not None
            if callback is None:
                self.assertIsNone(selected.metadata)
            else:
                self.assertEqual(selected.metadata, ({"call": 0}, 1))
                self.assertEqual([entry[1] for entry in received], [0, 1])
        verified = NativeEvaluator.compensation(
            NativeEvaluator.leaf(base), [True, False], [0.0], [1.0],
            options={"use_closest": False, "retention": {"base_evaluations": True}})
        calls.clear()
        verified([[0.25]])
        records = cast(CompensationDiagnostics, verified.diagnostics)["samples"][0]["base_evaluation_records_optimization"]
        assert records is not None
        self.assertTrue(records)
        for record in records:
            self.assertIn("evaluation_metadata", record)
            self.assertIsInstance(record["evaluation_metadata"], dict)

    def test_compensation_retention_keeps_native_infinity_and_unrequested_fields_absent(self) -> None:
        """A valid start needs one model row, and inactive deficits remain negative infinity."""
        def inactive(samples: FloatArray) -> DesignEvaluation:
            """Declare inactive performance and no physical requirements for every full design."""
            return DesignEvaluation(np.full((len(samples), 1), -np.inf), np.empty((len(samples), 0)))

        evaluator = NativeEvaluator.compensation(
            NativeEvaluator.leaf(inactive), [True, False], [0.0, 0.0], [1.0, 1.0],
            options={"retention": {"evaluations": True, "designs": True}},
        )
        evaluation = evaluator([[0.25]])
        self.assertTrue(np.isneginf(evaluation.performance_deficit[0, 0]))
        diagnostics = cast(CompensationDiagnostics, evaluator.diagnostics)
        assert diagnostics is not None
        self.assertEqual(diagnostics["number_of_evaluations"], 1)
        self.assertIsNone(diagnostics["a_space_path_order"])
        row = diagnostics["samples"][0]
        self.assertEqual(row["status"], "complete")
        self.assertEqual(row["termination"], "valid-start")
        self.assertIsNone(row["search_outputs"])
        self.assertIsNone(row["performance_score"])
        selected = row["selected_evaluation"]
        assert selected is not None
        self.assertTrue(np.isneginf(selected.performance_deficit[0, 0]))
        self.assertEqual(selected.physical_feasibility_deficit.shape, (1, 0))

    def test_batch_distance_gives_the_pair_path_with_one_call_per_step(self) -> None:
        """Protect the one-to-many distance contract: the same path as the pair form, one call per path step."""
        rows = np.array([[0.0], [0.6], [0.2], [0.5], [0.1]])
        pair_calls = 0
        batch_shapes: list[tuple[int, ...]] = []

        def pair(first: FloatArray, second: FloatArray) -> float:
            """Count each pair comparison and return the absolute A-space difference."""
            nonlocal pair_calls
            pair_calls += 1
            return float(abs(first[0] - second[0]))

        def batch(query: FloatArray, candidates: FloatArray) -> FloatArray:
            """Record each request shape and return one absolute difference per candidate row."""
            batch_shapes.append(candidates.shape)
            return np.abs(candidates[:, 0] - query[0])

        def path_order(evaluator: NativeEvaluator) -> list[int] | None:
            """Evaluate the rows and return the retained path order of the custom distance."""
            evaluator(rows)
            diagnostics = cast(CompensationDiagnostics, evaluator.diagnostics)
            assert diagnostics is not None
            self.assertTrue(diagnostics["custom_distance"])
            return diagnostics["a_space_path_order"]

        options: CompensationOptions = {"use_closest": False, "retention": {"path": True}}
        base = NativeEvaluator.leaf(negative_model)
        pair_order = path_order(NativeEvaluator.compensation(
            base, [True, False], [0.0, 0.0], [1.0, 1.0], options=options, distance=pair))
        batch_order = path_order(NativeEvaluator.compensation(
            base, [True, False], [0.0, 0.0], [1.0, 1.0], options=options, distance_batch=batch))
        self.assertEqual(pair_order, [0, 4, 2, 3, 1])
        self.assertEqual(batch_order, pair_order)
        self.assertEqual(pair_calls, 10)
        self.assertEqual(batch_shapes, [(4, 1), (3, 1), (2, 1), (1, 1)])
        with self.assertRaises(ValueError):
            NativeEvaluator.compensation(
                NativeEvaluator.leaf(negative_model), [True, False], [0.0, 0.0], [1.0, 1.0],
                distance=pair, distance_batch=batch,
            )

    def test_nested_callback_exception_keeps_original_identity_and_frame(self) -> None:
        """The native child error marker never replaces a Python model's original exception."""
        failure = ValueError("nested leaf marker")

        def broken(samples: FloatArray) -> DesignEvaluation:
            """Raise the known model error from this callback frame."""
            del samples
            raise failure

        evaluator = NativeEvaluator.multi_fidelity(
            NativeEvaluator.leaf(negative_model), NativeEvaluator.leaf(broken), no_replacement,
            physical_policy="verify-all",
        )
        try:
            evaluator([[0.0]])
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

    def test_component_and_batch_runs_call_native_evaluators_like_python_callables(self) -> None:
        """Protect the native evaluator shortcut of optimize_components and run_box_batch.

        A component run of a NativeEvaluator gives the result of the same evaluator behind a Python call, and a
        batch run raises the original exception of a failing native leaf. Regression: the native call changed the
        rows, the termination or the region, or replaced the original leaf exception.
        """
        domain = DesignBox([0.0], [1.0])
        layout = ComponentLayout([[0]], 1)
        regions = initialize_component_regions(domain, domain, layout)
        native = NativeEvaluator.leaf(negative_model)

        def wrapped(samples: FloatArray) -> DesignEvaluation:
            """Call the same native evaluator through the Python call protocol."""
            return native(samples)

        options: ComponentSsoOptions = {
            "number_samples": 3, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0, "shape_exploration": None,
        }
        direct = optimize_components(native, regions, domain, layout, options=options, seed=4)
        called = optimize_components(wrapped, regions, domain, layout, options=options, seed=4)
        self.assertEqual(direct["evaluated_rows"], called["evaluated_rows"])
        self.assertEqual(direct["termination_reason"], called["termination_reason"])
        grid = np.linspace(0.0, 1.0, 11)[:, None]
        np.testing.assert_array_equal(direct["candidate_regions"][0].contains(grid),
            called["candidate_regions"][0].contains(grid))
        failure = ValueError("batch leaf marker")

        def broken(samples: FloatArray) -> DesignEvaluation:
            """Raise the known model error from this callback frame."""
            del samples
            raise failure

        with self.assertRaises(ValueError) as caught:
            run_box_batch(NativeEvaluator.leaf(broken), domain, domain, [{"id": "only", "options": {
                "number_samples": 2, "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 0,
            }}])
        self.assertIs(caught.exception, failure)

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
        evaluation = evaluator([[0.5], [2.0]])
        self.assertEqual(evaluation.performance_deficit[0, 0], -1.0)
        self.assertTrue(np.isposinf(evaluation.performance_deficit[1, 0]))
        self.assertEqual(evaluation.physical_feasibility_deficit.shape, (2, 0))
        diagnostics = cast(FastForwardDiagnostics, evaluator.diagnostics)
        assert diagnostics is not None
        np.testing.assert_array_equal(diagnostics["performance_prediction_range_valid"], [True, False])
        np.testing.assert_array_equal(diagnostics["performance_measure"], [[-1.0], [np.inf]])
        self.assertEqual(diagnostics["physical_feasibility_measure"].shape, (2, 0))

    def test_empty_training_trust_retains_response_schema_validation(self) -> None:
        """Explicit universal rejection preserves trained design/response widths and still rejects wrong predictor shapes."""
        trust = prediction_range_from_training([[0.0], [1.0]], [[1.0], [2.0]], empty_policy="reject-all")
        self.assertEqual(trust.kind, "training-data")
        self.assertIsNone(trust.bounds)
        self.assertEqual(trust.design_dimension, 1)
        self.assertEqual(trust.response_width, 1)

        def wrong_width(samples: FloatArray) -> FloatArray:
            """Return two response columns despite a one-response training schema."""
            return -np.ones((len(samples), 2))

        evaluator = NativeEvaluator.prediction(wrong_width, performance_range=trust)
        with self.assertRaises(RuntimeError):
            evaluator([[0.5]])

    def test_box_strategy_hooks_keep_native_labels_and_checked_trimming(self) -> None:
        """Custom score/order/growth/trimmer strategies retain native satisfaction and independent callback storage."""
        observed_growth: list[float] = []

        def evaluate(samples: FloatArray) -> DesignEvaluation:
            """Label coordinates at most one-half as meeting the performance requirement."""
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
