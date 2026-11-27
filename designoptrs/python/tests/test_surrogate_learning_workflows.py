"""Protect native acquisition, learning budgets, evaluation ledgers, regional sampling evidence, and boundary-band selection."""

from __future__ import annotations

from collections.abc import Generator
import unittest
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    CallbackSurrogate, Classifier, DesignBox, Prediction, ResponseLimits, Surrogate,
    expected_improvement, find_uncertainty_score, optimize_acquisition,
    sample_exploration_optimal_acquisition, sample_limit_optimal_acquisition,
    sample_exploration_line_search, sample_limit_random, select_boundary_band,
    train_active, train_classifier_active, validate_uncertainty_threshold,
)
from designoptrs.contracts import (
    ClassifierActiveLearningOptions, ClassifierActiveLearningResult, EffectiveAcquisitionOptimizerOptions,
    SamplingOptimizationQuery, SamplingOptimizationReport, UncertaintyScoreSearchOptions,
)

FloatArray = NDArray[np.float64]


class SurrogateLearningWorkflows(unittest.TestCase):
    """Use small native workflows with literal physical budgets and known analytical responses."""

    def test_default_full_checkpoint_copies_mutable_callback_model_state(self) -> None:
        """A default pre-update checkpoint owns its callback state after the original fitted object changes."""
        from designoptrs import train_learning_workflow

        class MutableModel:
            """Retain a mutable response shift to expose shared Python model state."""

            def __init__(self) -> None:
                """Create one mutable finite shift and remember the factory instance."""
                self.shift: FloatArray = np.zeros(1)
                created.append(self)

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept paired finite fixture rows without changing the analytic identity response."""

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return the coordinate response plus this instance's mutable shift."""
                return Prediction(samples + self.shift[0])

        created: list[MutableModel] = []
        model = CallbackSurrogate(MutableModel)
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        original = created[-1]

        def evaluate(samples: FloatArray) -> FloatArray:
            """Return one scalar physical response per queried design."""
            return samples.copy()

        result = train_learning_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                        strategy="distance", options={"run": {"iterations": 1}},
                                        strategy_options={"candidate_count": 3})
        checkpoint = result["final_checkpoint"]
        assert checkpoint is not None and checkpoint["snapshot"] is not None
        saved = checkpoint["snapshot"]["model"]
        assert saved is not None
        original.shift[0] = 100.0
        np.testing.assert_allclose(saved.predict([[0.25]]).mean, [[0.25]], atol=1e-12)
        retained = saved.training_data
        assert retained is not None
        np.testing.assert_array_equal(retained["samples"], [[0.0], [1.0]])

    def test_default_checkpoint_preserves_original_deepcopy_exception(self) -> None:
        """A failed callback deepcopy propagates the original exception before a physical update."""
        from designoptrs import train_learning_workflow

        failure = LookupError("original default checkpoint deepcopy failure")

        class UncopyableModel:
            """Provide finite predictions and reject an independent state copy."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept the finite fixture observations."""

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return the finite coordinate response."""
                return Prediction(samples.copy())

            def __deepcopy__(self, memo: dict[int, UncopyableModel]) -> UncopyableModel:
                """Raise the stored exception when the default full snapshot requests a copy."""
                raise failure

        model = CallbackSurrogate(UncopyableModel)
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        evaluations: list[int] = []

        def evaluate(samples: FloatArray) -> FloatArray:
            """Record any physical work so the assertion detects incorrect snapshot ordering."""
            evaluations.append(len(samples))
            return samples.copy()

        with self.assertRaises(LookupError) as raised:
            train_learning_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                     strategy="distance", options={"run": {"iterations": 1}},
                                     strategy_options={"candidate_count": 3})
        self.assertIs(raised.exception, failure)
        self.assertEqual(evaluations, [])

    def test_scheduled_native_selectors_retain_sampler_evidence_and_actual_request_counts(self) -> None:
        """Random, ray, and optimal replacements preserve native request accounting and complete regional evidence."""
        from designoptrs import ScheduledSelector, train_learning_workflow

        def optimizer(start: FloatArray, bounds: DesignBox, options: EffectiveAcquisitionOptimizerOptions) -> Generator[SamplingOptimizationQuery, FloatArray, SamplingOptimizationReport]:
            """Query the scoped native acquisition and return the supplied bounded start without fabricated convergence."""
            gain = yield {"kind": "acquisition", "samples": start[None, :].copy()}
            return {"design": start.copy(), "objective": -float(gain[0])}

        cases: tuple[tuple[str, ScheduledSelector], ...] = (
            ("regional-pool", ScheduledSelector("random", candidate_count=4, options={"retain_candidates": True})),
            ("two-ray", ScheduledSelector("line-search", ray_count=2,
                                          options={"maximum_line_search_iterations": 2, "retain_history": True})),
            ("optimal", ScheduledSelector("optimal", options={"trial_count": 2, "retain_candidates": True}, optimizer=optimizer)),
        )
        model = Surrogate("gaussian-process", options={"basis": "zero", "standardize": False,
                                                       "optimize_hyperparameters": False, "kernel_candidates": None, "basis_candidates": None})
        model.fit([[-1.0], [0.0], [1.0]], [[-1.0], [0.0], [1.0]])

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return the exact physical fixture response."""
            return rows.copy()

        for kind, selector in cases:
            with self.subTest(kind=kind):
                result = train_learning_workflow(model, evaluate, DesignBox([-1.0], [1.0]),
                                                  initialization="model", strategy="scheduled_top_down",
                                                  limits=ResponseLimits([-0.2], [0.2]),
                                                  options={"run": {"iterations": 1}, "retain_empty_rounds": True},
                                                  strategy_options={"individual_limit_cadence": "combined-only", "exploration_cadence": 1},
                                                  limit_selector=selector, exploration_selector=selector, seed=4)
                history = result["history"]
                assert history is not None
                calls, rows = 0, 0
                for selection in history[0]["selections"]:
                    evidence = selection["evidence"]
                    assert evidence is not None
                    self.assertEqual(evidence["kind"], kind)
                    calls += evidence["diagnostics"]["predictor_calls"]
                    rows += evidence["diagnostics"]["predictor_rows"]
                self.assertGreater(calls, 0)
                self.assertEqual(history[0]["prediction_work"], {"calls": calls, "rows": rows})

    def test_scheduled_selector_callbacks_preserve_errors_and_reject_unrelated_controls(self) -> None:
        """A scheduled native sampler preserves original Python errors and validates algorithm-specific controls strictly."""
        from designoptrs import ScheduledSelector, train_learning_workflow

        failure = LookupError("original scheduled regional sampler failure")

        def sampler(bounds: DesignBox, count: int) -> FloatArray:
            """Raise the original sampler error through the counted native request."""
            raise failure

        model = Surrogate("gaussian-process", options={"optimize_hyperparameters": False, "kernel_candidates": None, "basis_candidates": None})
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        before = model.predict([[0.5]]).mean

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return physical fixture responses if a proposal is evaluated."""
            return rows.copy()

        with self.assertRaises(LookupError) as raised:
            train_learning_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                     strategy="scheduled_top_down", limits=ResponseLimits([-np.inf], [0.5]),
                                     options={"run": {"iterations": 1}}, limit_selector=ScheduledSelector(sampler=sampler))
        self.assertIs(raised.exception, failure)
        np.testing.assert_allclose(model.predict([[0.5]]).mean, before)
        with self.assertRaises(TypeError):
            ScheduledSelector(candidate_count=True)
        with self.assertRaises(ValueError):
            ScheduledSelector("optimal", candidate_count=3)
        with self.assertRaises(ValueError):
            ScheduledSelector("line-search", ray_count=2, sampler=sampler)

    def test_mapping_learning_keeps_complete_channels_metadata_and_copied_trace_arrays(self) -> None:
        """Native regression learns finite performance while retaining signed-infinite physical evidence and opaque metadata."""
        from designoptrs import LearningEvaluation, train_mapping_workflow
        from designoptrs.contracts import MappingLearningEvent

        marker = ["physical batch"]
        order: list[str] = []
        initial = LearningEvaluation[list[str]]([[1.0], [3.0]], [[-np.inf], [np.inf]], marker)

        def evaluate(rows: FloatArray) -> LearningEvaluation[list[str]]:
            """Return finite performance and signed-infinite physical channels from copied designs."""
            result = LearningEvaluation(1.0 + 2.0 * rows, np.full((len(rows), 1), np.inf), marker)
            rows[:] = 99.0
            return result

        def trace(event: MappingLearningEvent[list[str]]) -> None:
            """Observe the original metadata identity and mutate only independent physical and round arrays."""
            order.append("physical")
            evaluation = event["evaluation"]
            assert evaluation is not None
            self.assertIs(evaluation.metadata, marker)
            performance = evaluation.performance
            assert performance is not None
            performance[:] = 99.0
            event["round"]["designs"][:] = 99.0

        def base_trace(record: LearningWorkflowIteration) -> None:
            """Receive an independent copied round after the enriched trace."""
            order.append("base")
            self.assertTrue(np.all(record["designs"] <= 1.0))

        from designoptrs.contracts import LearningWorkflowIteration
        result = train_mapping_workflow(Surrogate(), evaluate, DesignBox([0.0], [1.0]),
                                        initialization="observations", initial_designs=[[0.0], [1.0]],
                                        initial_evaluation=initial, strategy="distance",
                                        options={"run": {"iterations": 1}}, strategy_options={"candidate_count": 3},
                                        callbacks={"trace_sink": base_trace}, trace=trace, seed=3)
        self.assertEqual(order, ["physical", "base"])
        performance, physical = result["performance"], result["physical_feasibility"]
        assert performance is not None and physical is not None
        np.testing.assert_allclose(performance[:2], [[1.0], [3.0]])
        np.testing.assert_array_equal(physical[:2], [[-np.inf], [np.inf]])
        self.assertEqual(result["learning"]["evaluated_rows"], 1)
        self.assertEqual(result["learning"]["model_fits"], 2)
        initial_result = result["initial_evaluation"]
        assert initial_result is not None
        self.assertIs(initial_result.metadata, marker)
        history = result["evaluation_history"]
        assert history is not None and history[0]["evaluation"] is not None
        self.assertIs(history[0]["evaluation"].metadata, marker)

    def test_mapping_learning_missing_history_and_selector_error_remain_explicit(self) -> None:
        """Fitted-model initialization cannot invent physical history; selector failures retain their original identity."""
        from designoptrs import LearningEvaluation, train_mapping_workflow

        model = Surrogate()
        model.fit([[-1.0], [2.0]], [[-1.0], [5.0]])

        def evaluate(rows: FloatArray) -> LearningEvaluation[str]:
            """Return available empty feasibility beside finite performance."""
            return LearningEvaluation(1.0 + 2.0 * rows, np.empty((len(rows), 0)), "new")

        result = train_mapping_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                        strategy="distance", options={"run": {"iterations": 1}},
                                        strategy_options={"candidate_count": 2})
        self.assertIsNone(result["initial_evaluation"])
        self.assertIsNone(result["performance"])
        self.assertIsNone(result["physical_feasibility"])
        failure = LookupError("original learning selector failure")

        def selector(evaluation: LearningEvaluation[str]) -> FloatArray:
            """Raise the original selector failure before an initial model fit."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            train_mapping_workflow(Surrogate(), evaluate, DesignBox([0.0], [1.0]),
                                    initialization="designs", initial_designs=[[0.0], [1.0]], selector=selector,
                                    strategy="distance", options={"run": {"iterations": 0}})
        self.assertIs(raised.exception, failure)

    def test_bayesian_batch_optimizer_preserves_native_peroutput_counts_and_unknown_evidence(self) -> None:
        """Two output requests share a ledger; native joint novelty evaluates their common best design once."""
        from designoptrs import train_bayesian_workflow, grown_initial_sampling_region
        from designoptrs.contracts import BayesianOptimizationReport

        class FormulaModel:
            """Provide finite analytical means and increasing uncertainty without a Python fitting algorithm."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept the fixture's paired observations."""

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return two identical uncertainty columns, so both outputs prefer the same design."""
                mean = np.repeat(samples, 2, axis=1)
                sigma = np.repeat(1.0 + samples, 2, axis=1)
                samples[:] = 99.0
                return Prediction(mean, sigma, uncertainty_kind="latent" if latent else "response")

        model = CallbackSurrogate(FormulaModel)
        model.fit([[0.0], [1.0]], [[0.0, 0.0], [1.0, 1.0]])

        def sampler(bounds: DesignBox, count: int) -> FloatArray:
            """Return the complete deterministic two-start batch and mutate only copied bounds."""
            self.assertEqual(count, 2)
            bounds.lower[:] = 99.0
            return np.array([[0.2], [0.8]])

        def optimizer(starts: FloatArray, bounds: DesignBox, options: EffectiveAcquisitionOptimizerOptions) -> Generator[FloatArray, FloatArray, BayesianOptimizationReport]:
            """Request native uncertainty once and return coordinates with no invented optimizer evidence."""
            result = starts.copy()
            scores = yield starts.copy()
            np.testing.assert_allclose(scores, [1.2, 1.8])
            starts[:] = 99.0
            scores[:] = 99.0
            return {"designs": result}

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return two aligned physical fixture responses."""
            return np.repeat(rows, 2, axis=1)

        result = train_bayesian_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                         options={"run": {"iterations": 1}},
                                         strategy_options={"starts_per_output": 2}, sampler=sampler, optimizer=optimizer)
        self.assertEqual(result["evaluated_rows"], 1)
        self.assertEqual(result["model_fits"], 1)
        self.assertEqual(result["effective_options"]["fit_policy"], "append-update")
        self.assertEqual(result["effective_options"]["batch_policy"], "all-proposals")
        self.assertEqual(result["prediction_work"], {"calls": 4, "rows": 8})
        history = result["history"]
        assert history is not None
        self.assertEqual(len(history[0]["strategy_diagnostics"]), 2)
        for output in history[0]["strategy_diagnostics"]:
            report = output["optimization"]
            assert report is not None
            self.assertIsNone(report["converged"])
            self.assertIsNone(report["reported_query_rows"])
            self.assertIsNone(report["objective"])
            np.testing.assert_allclose(output["selected_designs"], [[0.8]])
        region = grown_initial_sampling_region(DesignBox([0.0], [1.0]), DesignBox([0.3], [0.7]))
        np.testing.assert_allclose(region.as_array(), [[0.2], [0.8]])

    def test_bayesian_optimizer_exception_keeps_original_identity_and_template(self) -> None:
        """A failing full-batch provider cannot become a successful native optimizer report or mutate the template fit."""
        from designoptrs import train_bayesian_workflow
        from designoptrs.contracts import BayesianOptimizationReport

        failure = LookupError("original Bayesian batch optimizer failure")
        model = Surrogate("gaussian-process", options={"optimize_hyperparameters": False, "kernel_candidates": None, "basis_candidates": None})
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        before = model.predict([[0.5]]).mean

        def optimizer(starts: FloatArray, bounds: DesignBox, options: EffectiveAcquisitionOptimizerOptions) -> BayesianOptimizationReport:
            """Raise the exact provider failure through the borrowed native strategy."""
            raise failure

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return an analytical response if physical evaluation is reached."""
            return rows.copy()

        with self.assertRaises(LookupError) as raised:
            train_bayesian_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                    options={"run": {"iterations": 1}}, optimizer=optimizer)
        self.assertIs(raised.exception, failure)
        np.testing.assert_allclose(model.predict([[0.5]]).mean, before)

    def test_workflow_reuses_fitted_model_and_copies_preupdate_parameter_snapshots(self) -> None:
        """Model initialization spends no initial work and parameter snapshots describe the pre-update fitted data."""
        from designoptrs import train_learning_workflow
        from designoptrs.contracts import LearningWorkflowIteration

        model = Surrogate()
        model.fit([[0.0], [1.0]], [[1.0], [3.0]])
        evaluations = [0]

        def evaluate(rows: FloatArray) -> FloatArray:
            """Count physical rows and return a linear response using copied designs."""
            evaluations[0] += len(rows)
            result = 1.0 + 2.0 * rows
            rows[:] = 99.0
            return result

        idle = train_learning_workflow(model, evaluate, DesignBox([0.25], [0.75]), initialization="model",
                                       strategy="distance", options={"run": {"iterations": 0}})
        self.assertEqual(idle["evaluated_rows"], 0)
        self.assertEqual(idle["model_fits"], 0)
        self.assertEqual(idle["initial_sampling_calls"], 0)
        self.assertEqual(evaluations[0], 0)
        traces: list[int] = []

        def parameters(current: Surrogate | CallbackSurrogate) -> FloatArray:
            """Snapshot the current retained row count as an independent numeric payload."""
            data = current.training_data
            assert data is not None
            return np.array([float(len(data["samples"]))])

        def trace(record: LearningWorkflowIteration) -> None:
            """Mutate copied trace arrays without changing native history or observations."""
            traces.append(record["iteration"])
            record["designs"][:] = 99.0
            snapshot = record["snapshot"]
            assert snapshot is not None and snapshot["parameters"] is not None
            snapshot["parameters"][:] = 99.0

        result = train_learning_workflow(model, evaluate, DesignBox([0.25], [0.75]), initialization="model",
                                        strategy="distance", options={"run": {"iterations": 1},
                                        "fit_policy": "append-update", "snapshot": {"mode": "parameters"}},
                                        strategy_options={"candidate_count": 6},
                                        callbacks={"parameter_snapshotter": parameters, "trace_sink": trace}, seed=8)
        self.assertEqual(result["evaluated_rows"], 1)
        self.assertEqual(result["model_fits"], 1)
        self.assertEqual(result["evaluator_calls"], 1)
        self.assertEqual(traces, [1])
        history = result["history"]
        checkpoint = result["final_checkpoint"]
        assert history is not None and checkpoint is not None
        snapshot = history[0]["snapshot"]
        assert snapshot is not None
        np.testing.assert_array_equal(snapshot["parameters"], [2.0])
        self.assertLess(float(history[0]["designs"][0, 0]), 1.0)
        original = model.training_data
        assert original is not None
        self.assertEqual(len(original["samples"]), 2)
        self.assertEqual(evaluations[0], 1)

    def test_workflow_initialization_draws_once_and_keeps_typed_fit_stages(self) -> None:
        """Custom initialization draws once and gives the fitter copied initial-stage data."""
        from designoptrs import train_learning_workflow
        from designoptrs.contracts import LearningFitStage

        calls: list[int] = []
        stages: list[LearningFitStage] = []
        retained: list[FloatArray] = []

        def sampler(bounds: FloatArray, count: int) -> FloatArray:
            """Return one repeated-coordinate batch; novelty filtering keeps its single distinct row."""
            calls.append(count)
            bounds[:] = 99.0
            result = np.full((count, 1), 0.0)
            retained.append(result)
            return result

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return one constant output for the novel initial row."""
            return np.full((len(rows), 1), 2.0)

        def fitter(current: Surrogate | CallbackSurrogate, rows: FloatArray, values: FloatArray, stage: LearningFitStage) -> None:
            """Fit copied rows through the model's public native protocol and retain explicit stage metadata."""
            stages.append(stage.copy())
            current.fit(rows, values)
            rows[:] = 99.0
            values[:] = 99.0

        class ConstantModel:
            """Small explicit callback model for native lifecycle interoperability."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept paired constant observations without retaining callback array storage."""
                self.value = float(measures[0, 0])

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return the fitted constant mean with unavailable uncertainty."""
                return Prediction(np.full((len(samples), 1), self.value))

        result = train_learning_workflow(CallbackSurrogate(ConstantModel), evaluate, DesignBox([0.0], [1.0]),
                                        strategy="distance", options={"run": {"iterations": 0,
                                        "initial_evaluations": 2}},
                                        callbacks={"initial_sampler": sampler, "fitter": fitter})
        self.assertEqual(calls, [2])
        self.assertEqual(result["initial_sampling_calls"], 1)
        self.assertEqual(result["initial_proposed_rows"], 2)
        self.assertEqual(result["evaluated_rows"], 1)
        self.assertEqual(stages, [{"operation": "initial", "iteration": None}])
        retained[-1][:] = -99.0
        np.testing.assert_array_equal(result["design_samples"], [[0.0]])
        fitted = result["model"]
        self.assertIsInstance(fitted, CallbackSurrogate)
        assert fitted is not None
        np.testing.assert_array_equal(fitted.predict([[0.1]]).mean, [[2.0]])

    def test_scheduled_workflow_skips_unscheduled_iterations_and_keeps_route_settings(self) -> None:
        """Mean-only exploration uses one route-owned pool on its scheduled round."""
        from designoptrs import train_learning_workflow

        model = Surrogate()
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return the scalar identity response for each proposed design."""
            return rows.copy()

        result = train_learning_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                        strategy="scheduled_top_down", limits=ResponseLimits([-np.inf], [np.inf]),
                                        options={"run": {"iterations": 3}},
                                        strategy_options={"individual_limit_cadence": "disabled", "exploration_cadence": 2,
                                                          "candidate_count": 5}, seed=4)
        self.assertEqual(result["proposal_rounds"], 1)
        self.assertEqual(result["completed_rounds"], 1)
        self.assertEqual(result["prediction_work"], {"calls": 1, "rows": 5})
        history = result["history"]
        assert history is not None
        self.assertEqual([record["iteration"] for record in history], [2])
        self.assertIsNone(history[0]["strategy_diagnostics"])
        self.assertIsNotNone(result["final_checkpoint"])

    def test_workflow_trace_failure_preserves_original_exception_and_template_state(self) -> None:
        """A fallible trace preserves Python error identity after real evaluation while the caller's template stays usable."""
        from designoptrs import train_learning_workflow
        from designoptrs.contracts import LearningWorkflowIteration

        model = Surrogate()
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        failure = LookupError("original lifecycle trace")
        evaluations = [0]

        def evaluate(rows: FloatArray) -> FloatArray:
            """Count physical work that cannot be undone by a later trace failure."""
            evaluations[0] += len(rows)
            return rows.copy()

        def trace(_record: LearningWorkflowIteration) -> None:
            """Raise one original trace failure instance."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            train_learning_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="model",
                                    strategy="distance", options={"run": {"iterations": 1}},
                                    strategy_options={"candidate_count": 4}, callbacks={"trace_sink": trace})
        self.assertIs(raised.exception, failure)
        self.assertEqual(evaluations[0], 1)
        np.testing.assert_allclose(model.predict([[0.5]]).mean, [[0.5]], atol=1e-8)

    def test_native_acquisition_keeps_deterministic_scores_and_search_work(self) -> None:
        """Zero-deviation expected improvement is exact; bounded native search retains callback rows and explicit termination evidence."""
        prediction = Prediction([[1.0], [3.0]], [[0.0], [0.0]], "latent")
        np.testing.assert_allclose(expected_improvement(prediction, 0, 2.0), [1.0, 0.0])
        rows = [0]

        def acquisition(samples: FloatArray) -> FloatArray:
            """Return a parabola centered at 0.25, then mutate only copied query coordinates."""
            rows[0] += samples.shape[0]
            result = -(samples[:, 0] - 0.25) ** 2
            samples[:] = 99.0
            return result

        result = optimize_acquisition(acquisition, DesignBox([0.0], [1.0]), [[0.0]],
                                      options={"retain_history": True})
        self.assertTrue(result["converged"])
        self.assertEqual(result["predictor_rows"], rows[0])
        np.testing.assert_allclose(result["designs"], [[0.25]], atol=1e-6)
        self.assertIsNotNone(result["objective_history"])
        with self.assertRaises(TypeError):
            expected_improvement(prediction, cast(int, True), 2.0)

    def test_acquisition_search_keeps_one_trial_record_per_start(self) -> None:
        """optimize_acquisition reports the evidence of each start in trials, in start order.

        Fixture: the acquisition `1 - (x - 0.7)^2` on `[0, 1]` from the starts 0.1 and 0.9. Each record holds the
        final row of its start and the negative final score; the record rows and iterations sum to the combined
        counters. With `refined_starts=1`, the unrefined start reports `not_refined`, no convergence, one row, and
        zero iterations.
        Regression: the key `trials` is missing, the records are not in start order, or their work does not add
        up to the combined counters.
        """
        def acquisition(samples: FloatArray) -> FloatArray:
            """Return one parabola value per row, largest at 0.7."""
            return 1.0 - (samples[:, 0] - 0.7) ** 2

        result = optimize_acquisition(acquisition, DesignBox([0.0], [1.0]), [[0.1], [0.9]])
        trials = result["trials"]
        self.assertEqual(len(trials), 2)
        for row, trial in enumerate(trials):
            np.testing.assert_array_equal(trial["design"], result["designs"][row])
            self.assertEqual(trial["objective"], -result["acquisition"][row])
            self.assertEqual(trial["termination"], "step_tolerance")
            self.assertIs(trial["converged"], True)
            self.assertEqual(trial["status_codes"], [])
            self.assertIsNone(trial["history"])
        self.assertEqual(sum(trial["reported_query_rows"] or 0 for trial in trials), result["predictor_rows"])
        self.assertEqual(sum(trial["iterations"] or 0 for trial in trials), result["optimizer_iterations"])
        reduced = optimize_acquisition(acquisition, DesignBox([0.0], [1.0]), [[0.1], [0.9]],
                                       options={"refined_starts": 1})
        unrefined = reduced["trials"][0]
        self.assertEqual(unrefined["termination"], "not_refined")
        self.assertIsNone(unrefined["converged"])
        self.assertEqual(unrefined["reported_query_rows"], 1)
        self.assertEqual(unrefined["iterations"], 0)

    def test_classifier_learning_counts_the_rounds_that_requested_proposals(self) -> None:
        """train_classifier_active reports proposal_rounds, with and without a retained history.

        Fixture: a logistic classifier on `[0, 1]` with the limit `x <= 0.5` and two resumed observations.
        Three rounds without a stop give three proposal rounds, the history length. A budget of one evaluation
        lets one round evaluate and prevents the next one, so that run reports one proposal round.
        Regression: the key `proposal_rounds` is missing, or it counts a round that the budget prevented.
        """
        def evaluate(samples: FloatArray) -> FloatArray:
            """Return the design as its response."""
            return np.array(samples, dtype=float)

        def run(options: ClassifierActiveLearningOptions) -> ClassifierActiveLearningResult:
            """Run the classifier learning of the fixture with the given options."""
            return train_classifier_active(Classifier("logistic"), evaluate, DesignBox([0.0], [1.0]),
                                           ResponseLimits([-np.inf], [0.5]), initial_designs=[[0.0], [1.0]],
                                           initial_measures=[[0.0], [1.0]], options=options, seed=4)

        complete = run({"iterations": 3, "retain_history": True})
        assert complete["history"] is not None
        self.assertEqual(complete["proposal_rounds"], 3)
        self.assertEqual(complete["proposal_rounds"], len(complete["history"]))
        self.assertEqual(complete["completed_rounds"], 3)
        budget = run({"iterations": 3, "max_evaluations": 1, "retain_history": False})
        self.assertEqual(budget["stop_reason"], "evaluation-budget")
        self.assertEqual(budget["proposal_rounds"], 1)
        self.assertEqual(budget["completed_rounds"], 1)

    def test_boundary_band_selection_widens_to_the_minimum_and_checks_controls_first(self) -> None:
        """select_boundary_band returns the native record for column, vector, several-column, and empty deficits.

        Fixture: five one-column deficits with the absolute values 0.05, 0.2, 0.08, 0.1, and 0.4. The inclusive band
        0.1 holds three rows; a minimum of four widens the selection by the stable order of the absolute values. A
        vector input is one column, and several columns use the absolute largest deficit of each row. Zero rows give
        an empty mask and None. On a 64-bit platform, a count of 2**63 fits the native count. Invalid inputs raise
        in the DesignOptPy order (band, then minimum_count, then the deficits) with its exception types and texts.
        Regression: the function is missing, a keyword or a record key is lost at the binding, a vector input is
        rejected or read as one row, the empty selection reports a number, a count above the int64 range is
        rejected, a Boolean array is read as deficits, a minimum_count error hides a band error, or an error type
        or text differs from DesignOptPy.
        """
        deficits = np.array([[-0.05], [0.2], [-0.08], [0.1], [-0.4]])
        band = select_boundary_band(deficits, band=0.1, minimum_count=2)
        self.assertEqual(set(band), {"band", "minimum_count", "absolute_deficit", "is_selected", "design_count",
                                     "largest_deficit", "is_widened"})
        np.testing.assert_array_equal(band["absolute_deficit"], [0.05, 0.2, 0.08, 0.1, 0.4])
        self.assertEqual(band["is_selected"].dtype, np.bool_)
        np.testing.assert_array_equal(band["is_selected"], [True, False, True, True, False])
        self.assertEqual((band["band"], band["minimum_count"], band["design_count"]), (0.1, 2, 3))
        self.assertEqual(band["largest_deficit"], 0.1)
        self.assertIs(band["is_widened"], False)
        widened = select_boundary_band(deficits[:, 0], band=0.1, minimum_count=4)
        np.testing.assert_array_equal(widened["is_selected"], [True, True, True, True, False])
        self.assertEqual((widened["design_count"], widened["largest_deficit"]), (4, 0.2))
        self.assertIs(widened["is_widened"], True)
        defaults = select_boundary_band(np.column_stack([deficits[:, 0], np.full(5, -1.0)]))
        self.assertEqual((defaults["band"], defaults["minimum_count"], defaults["design_count"]), (0.1, 20, 5))
        np.testing.assert_array_equal(defaults["absolute_deficit"], [0.05, 0.2, 0.08, 0.1, 0.4])
        empty = select_boundary_band(np.zeros((0, 1)))
        self.assertEqual((empty["is_selected"].shape, empty["design_count"]), ((0,), 0))
        self.assertIsNone(empty["largest_deficit"])
        self.assertIs(empty["is_widened"], True)
        large = select_boundary_band([0.0], minimum_count=2**63)
        self.assertEqual((large["minimum_count"], large["design_count"]), (2**63, 1))
        for arguments, error, message in [
            ({"band": 0.0}, ValueError, "^band must be positive and finite$"),
            ({"band": 0.0, "minimum_count": -1}, ValueError, "^band must be positive and finite$"),
            ({"band": 0.0, "minimum_count": 2.0}, ValueError, "^band must be positive and finite$"),
            ({"band": True}, TypeError, "^band must be a real number$"),
            ({"band": "0.1"}, TypeError, "^band must be a real number$"),
            ({"minimum_count": 0}, ValueError, r"^minimum_count must be a positive integer; received 0$"),
            ({"minimum_count": -1}, ValueError, r"^minimum_count must be a positive integer; received -1$"),
            ({"minimum_count": 2.0}, TypeError, r"^minimum_count must be a positive integer; received float$"),
            ({"minimum_count": True}, TypeError, r"^minimum_count must be a positive integer; received bool$"),
        ]:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(error, message):
                select_boundary_band([[np.nan]], **arguments)  # type: ignore[arg-type]
        real_message = r"^deficits must be a real array of shape \(n_samples,\) or \(n_samples, n_requirements\)$"
        for values, message in [
            ([[np.nan]], "^deficits must be finite$"), ([[-np.inf]], "^deficits must be finite$"),
            (np.zeros((2, 0)), "^deficits must have at least one requirement column$"),
            (np.zeros((1, 1, 1)), real_message), ([True, False], real_message), ([1j], real_message),
            (["0.1"], real_message),
        ]:
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, message):
                select_boundary_band(values)

    def test_native_response_learning_respects_resumed_data_budget_and_owned_evaluations(self) -> None:
        """Resumed observations consume no new physical rows; copied callback mutation leaves native bounded designs unchanged."""
        rows = [0]

        def evaluate(samples: FloatArray) -> FloatArray:
            """Return y=1+2x and record actual physical rows before mutating copied designs."""
            rows[0] += samples.shape[0]
            result = 1.0 + 2.0 * samples
            samples[:] = 99.0
            return result

        template = Surrogate()
        result = train_active(template, evaluate, DesignBox([0.0], [1.0]),
                              initial_designs=[[0.0], [1.0]], initial_measures=[[1.0], [3.0]],
                              strategy="distance", options={"iterations": 5, "max_evaluations": 2,
                              "candidate_count": 12, "retain_training_snapshots": True}, seed=3)
        self.assertEqual(rows[0], 2)
        self.assertEqual(result["evaluated_rows"], 2)
        self.assertEqual(result["model_fits"], 3)
        self.assertEqual(result["stop_reason"], "evaluation-budget")
        self.assertEqual(result["evaluation_ledger"].shape, (4, 1))
        self.assertTrue(np.all((result["design_samples"] >= 0.0) & (result["design_samples"] <= 1.0)))
        self.assertIsNone(template.training_data)
        model = result["model"]
        assert model is not None
        np.testing.assert_allclose(model.predict([[0.25]]).mean, [[1.5]], atol=1e-10)
        history = result["history"]
        assert history is not None
        self.assertEqual(len(history), 2)
        self.assertIsNotNone(history[0]["training_samples_before_update"])

    def test_zero_initial_evaluation_budget_raises_before_physical_work(self) -> None:
        """A new model requires at least one evaluation; a removed fit-budget option cannot silently disable fitting."""
        def evaluate(samples: FloatArray) -> FloatArray:
            """Reject physical work when initialization has no evaluation allowance."""
            raise AssertionError("zero initialization allowance must prevent evaluation")

        with self.assertRaises(ValueError):
            train_active(Surrogate(), evaluate, DesignBox([0.0], [1.0]), strategy="distance",
                         options={"max_evaluations": 0, "retain_history": False})

    def test_bayesian_uncertainty_learning_rejects_batch_size_before_evaluation(self) -> None:
        """Bayesian uncertainty evaluates one proposal per output, so ``batch_size`` raises instead of being ignored.

        This protects against a silently ignored row cap on the extension ``train_active`` route.
        """
        def evaluate(samples: FloatArray) -> FloatArray:
            """Reject physical work, because the option check precedes initialization."""
            raise AssertionError("a rejected option must prevent evaluation")

        with self.assertRaisesRegex(ValueError, "batch_size does not apply"):
            train_active(Surrogate(), evaluate, DesignBox([0.0], [1.0]), strategy="bayesian-uncertainty",
                         options={"batch_size": 2})

    def test_limit_learning_defaults_to_zero_exploration_factor(self) -> None:
        """The default limit strategy ranks boundary proximity alone, as Python ``train_active`` does.

        The model deviation ``10 x`` makes an exploration factor of one prefer designs near x = 1.
        The default must select the design of an explicit factor of zero, near the limit x = 0.2.
        This protects against the former extension default of one.
        """
        class WideRightModel:
            """Predict the mean ``x`` with a latent deviation that grows to the right."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept copied observations; the prediction is a fixed formula."""

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return mean ``x`` and latent deviation ``10 x``."""
                return Prediction(samples.copy(), 10.0 * samples, "latent")

        def evaluate(samples: FloatArray) -> FloatArray:
            """Return the response ``x`` that the model predicts."""
            return samples.copy()

        def selected(options: dict[str, float]) -> float:
            """Run one limit round and return the selected design coordinate."""
            result = train_active(CallbackSurrogate(WideRightModel, n_predictors=1), evaluate,
                                  DesignBox([0.0], [1.0]), initial_designs=[[0.0], [1.0]],
                                  initial_measures=[[0.0], [1.0]], strategy="limit",
                                  limits=ResponseLimits([-np.inf], [0.2]),
                                  options={"iterations": 1, "candidate_count": 20, **options}, seed=3)
            history = result["history"]
            assert history is not None
            return float(history[0]["selection"]["designs"][0, 0])

        default = selected({})
        self.assertEqual(default, selected({"exploration_factor": 0.0}))
        self.assertLess(abs(default - 0.2), 0.1)
        self.assertGreater(selected({"exploration_factor": 1.0}), 0.5)

    def test_learning_evaluator_and_acquisition_preserve_original_python_errors(self) -> None:
        """Each native callback boundary returns its original exception instance instead of a replacement runtime error."""
        failure = LookupError("physical evaluator failure")

        def evaluate(samples: FloatArray) -> FloatArray:
            """Raise the stable callback exception while evaluating physical designs."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            train_active(Surrogate(), evaluate, DesignBox([0.0], [1.0]), initial_designs=[[0.0], [1.0]],
                         strategy="distance", options={"iterations": 1})
        self.assertIs(raised.exception, failure)

        def response(samples: FloatArray) -> FloatArray:
            """Return the native workflow's scalar linear response."""
            return samples.copy()

        def acquisition(prediction: Prediction, samples: FloatArray) -> FloatArray:
            """Raise the same stable Python exception inside candidate acquisition."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            train_active(Surrogate(), response, DesignBox([0.0], [1.0]),
                         initial_designs=[[0.0], [1.0]], initial_measures=[[0.0], [1.0]],
                         strategy="custom", acquisition=acquisition,
                         options={"iterations": 1, "candidate_count": 3})
        self.assertIs(raised.exception, failure)

    def test_classifier_learning_counts_infinite_rejections_as_boolean_labels(self) -> None:
        """Classifier learning fits inclusive physical labels and keeps native physical and prediction counts independent."""
        def evaluate(samples: FloatArray) -> FloatArray:
            """Return explicit infinite rejection above the physical limit."""
            return np.where(samples > 0.5, np.inf, samples)

        result = train_classifier_active(Classifier("logistic"), evaluate, DesignBox([0.0], [1.0]),
                                         ResponseLimits([-np.inf], [0.5]),
                                         initial_designs=[[0.0], [1.0]], initial_measures=[[0.0], [np.inf]],
                                         options={"iterations": 2, "max_evaluations": 1,
                                         "candidate_count": 7, "retain_candidates": True}, seed=4)
        self.assertEqual(result["evaluated_rows"], 1)
        self.assertEqual(result["model_fits"], 2)
        self.assertEqual(result["predictor_rows"], 7)
        self.assertEqual(result["stop_reason"], "evaluation-budget")
        np.testing.assert_array_equal(result["labels"][:2], [True, False])
        self.assertIsNotNone(result["model"])

    def test_uncertainty_validation_retains_absent_threshold_and_unchecked_labels(self) -> None:
        """Exact model labels give no observed error threshold; bounded score search leaves unchecked evidence absent."""
        model = Surrogate()
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        validation = validate_uncertainty_threshold(model, [[0.25], [0.75]], [[0.25], [0.75]],
                                                    conversion={"upper_limit": 0.5})
        self.assertIsNone(validation["threshold"])
        self.assertEqual(validation["status"], "no-errors-observed")

        def evaluate(samples: FloatArray) -> FloatArray:
            """Return the exact scalar response for selected physical validation designs."""
            return samples.copy()

        search = find_uncertainty_score(model, evaluate, DesignBox([0.0], [1.0]),
                                        conversion={"upper_limit": 0.5},
                                        options={"candidate_count": 5, "evaluation_budget": 2,
                                        "evaluation_batch_size": 1, "retain_history": False}, seed=2)
        self.assertEqual(search["tested_rows"], 2)
        self.assertEqual(sum(label is None for label in search["evaluated_label"]), 3)
        self.assertEqual(int(np.isnan(search["evaluated_score"]).sum()), 3)
        self.assertIsNone(search["history"])

    def test_uncertainty_search_reports_strata_settings_and_accepts_hooks(self) -> None:
        """Protect the new options, result keys, and hooks of find_uncertainty_score.

        Two checks of five candidates take the ranks 0 and 4, and two strata partition the pool. The record echoes the
        requested settings and the generator state, and each batch record has its iteration and measure groups.
        A sampler, a good-row scorer, a deficit weight, the mapping form of evaluate, the physical measure choice,
        and the training-derived region reach the native search. Regression: a key is lost, a hook is ignored, or
        the selected measure group is wrong.
        """
        from designoptrs import LearningEvaluation

        model = Surrogate()
        model.fit([[0.0], [0.25], [0.5], [1.0]], [[0.0], [0.25], [0.5], [1.0]])

        def evaluate(samples: FloatArray) -> FloatArray:
            """Return the exact scalar response."""
            return samples.copy()

        options: UncertaintyScoreSearchOptions = {"candidate_count": 5, "evaluation_budget": 2,
                                                  "evaluation_batch_size": 1}
        search = find_uncertainty_score(model, evaluate, DesignBox([0.0], [1.0]), conversion={"upper_limit": 0.75},
                                        options=options, seed=2)
        self.assertEqual(search["checked_indices"], [0, 4])
        self.assertEqual(search["score_strata"].shape, (2, 2))
        self.assertIsNone(search["nearest_error_score"])
        self.assertEqual((search["candidate_count"], search["evaluation_budget"], search["evaluation_batch_size"]),
                         (5, 2, 1))
        self.assertFalse(search["custom_score_good"])
        self.assertIsNone(search["deficit_weight"])
        self.assertIsNotNone(search["initial_rng_state"])
        history = search["history"]
        assert history is not None
        self.assertEqual([record["iteration"] for record in history], [1, 2])
        self.assertIsNone(history[0]["physical_feasibility"])
        performance = history[0]["performance"]
        assert performance is not None
        self.assertEqual(performance.shape, (1, 1))
        self.assertEqual(history[0]["predicted_deficit"].shape, (1, 1))
        draws: list[int] = []

        def sampler(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Return evenly spaced candidates inside the sampling box."""
            draws.append(count)
            return bounds.lower + (bounds.upper - bounds.lower) * np.linspace(0.0, 1.0, count)[:, None]

        def good(deficits: FloatArray, weights: FloatArray) -> FloatArray:
            """Score every satisfying row with the same negative value."""
            return -np.ones(len(deficits))

        def mapping(samples: FloatArray) -> LearningEvaluation[None]:
            """Return the exact response as the performance group of a mapping evaluation."""
            return LearningEvaluation(samples.copy(), None)

        hooked = find_uncertainty_score(model, mapping, None, conversion={"upper_limit": 0.75},
                                        options={**options, "deficit_weight": 2.0}, sampler=sampler, score_good=good)
        self.assertEqual(draws, [5])
        self.assertTrue(hooked["custom_score_good"])
        np.testing.assert_array_equal(hooked["deficit_weight"], [2.0])
        # The relaxed face of the good training designs reaches the nearest excluded design, x = 1.
        np.testing.assert_array_equal(hooked["sampling_box"].upper, [1.0])
        physical = find_uncertainty_score(model, evaluate, DesignBox([0.0], [1.0]), conversion={"upper_limit": 0.75},
                                          options={**options, "measure_choice": "physical-feasibility"}, seed=2)
        physical_history = physical["history"]
        assert physical_history is not None
        self.assertIsNone(physical_history[0]["performance"])
        self.assertIsNotNone(physical_history[0]["physical_feasibility"])
        with self.assertRaisesRegex(ValueError, "measure_choice"):
            find_uncertainty_score(model, evaluate, None, options={"measure_choice": cast(Literal["performance"], "solution")})

    def test_top_down_model_type_installs_the_matching_preset_selectors(self) -> None:
        """Protect the model_type strategy option of scheduled top-down learning.

        "point-prediction" installs random regional pools and "gaussian" installs optimal acquisition on both
        selector slots. The option applies to scheduled top-down learning only. Regression: the option is ignored,
        so the built-in selection runs, or it is accepted silently by another strategy.
        """
        from designoptrs import train_learning_workflow

        model = Surrogate("gaussian-process", options={"basis": "zero", "standardize": False,
                                                       "optimize_hyperparameters": False, "kernel_candidates": None, "basis_candidates": None})
        model.fit([[-1.0], [0.0], [1.0]], [[-1.0], [0.0], [1.0]])

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return the exact physical fixture response."""
            return rows.copy()

        for model_type, kind in (("point-prediction", "regional-pool"), ("gaussian", "optimal")):
            with self.subTest(model_type=model_type):
                result = train_learning_workflow(model, evaluate, DesignBox([-1.0], [1.0]),
                                                  initialization="model", strategy="scheduled_top_down",
                                                  limits=ResponseLimits([-0.2], [0.2]),
                                                  options={"run": {"iterations": 1}, "retain_empty_rounds": True},
                                                  strategy_options={"individual_limit_cadence": "combined-only", "exploration_cadence": 1,
                                                                    "candidate_count": 8, "model_type": cast(Literal["gaussian"], model_type)},
                                                  seed=4)
                history = result["history"]
                assert history is not None
                kinds = {selection["evidence"]["kind"] for selection in history[0]["selections"] if selection["evidence"]}
                self.assertEqual(kinds, {kind})
        with self.assertRaisesRegex(ValueError, "does not apply"):
            train_learning_workflow(model, evaluate, DesignBox([-1.0], [1.0]), initialization="model",
                                    strategy_options={"model_type": "gaussian"})
        with self.assertRaisesRegex(ValueError, "model_type"):
            train_learning_workflow(model, evaluate, DesignBox([-1.0], [1.0]), initialization="model",
                                    strategy="scheduled_top_down", limits=ResponseLimits([-0.2], [0.2]),
                                    strategy_options={"model_type": cast(Literal["gaussian"], "kriging")})

    def test_training_weights_reach_every_fit_and_need_a_weighted_model(self) -> None:
        """Protect the training_weight_function callback of scheduled top-down learning.

        The function receives the fit responses and the response limits and returns one weight per row. A model
        without weight support raises ValueError before any evaluation, and a custom fitter conflicts with it.
        Regression: the weights never reach the fit, a weightless model spends evaluations, or the model weight
        capability is not forwarded through the binding model.
        """
        from designoptrs import train_learning_workflow

        received: list[tuple[tuple[int, ...], FloatArray, FloatArray]] = []

        def weights(measures: FloatArray, lower: FloatArray, upper: FloatArray) -> FloatArray:
            """Record the call and return unit weights."""
            received.append((measures.shape, lower.copy(), upper.copy()))
            return np.ones(len(measures))

        evaluated: list[int] = []

        def evaluate(rows: FloatArray) -> FloatArray:
            """Return the exact response and count the evaluated rows."""
            evaluated.append(len(rows))
            return rows.copy()

        limits = ResponseLimits([0.2], [0.8])
        # A linear model predicts means only, so the point-prediction preset (random pools) serves its requests.
        train_learning_workflow(Surrogate(), evaluate, DesignBox([0.0], [1.0]), initialization="designs",
                                initial_designs=[[0.0], [0.5], [1.0]], strategy="scheduled_top_down", limits=limits,
                                options={"run": {"iterations": 1}},
                                strategy_options={"model_type": "point-prediction", "candidate_count": 8},
                                callbacks={"training_weight_function": weights}, seed=1)
        self.assertTrue(received)
        shape, lower, upper = received[0]
        self.assertEqual(shape, (3, 1))
        np.testing.assert_array_equal(lower, [0.2])
        np.testing.assert_array_equal(upper, [0.8])
        evaluated.clear()
        with self.assertRaisesRegex(ValueError, "sample weights"):
            train_learning_workflow(Surrogate("gaussian-process"), evaluate, DesignBox([0.0], [1.0]),
                                    initialization="designs", initial_designs=[[0.0], [1.0]],
                                    strategy="scheduled_top_down", limits=limits,
                                    callbacks={"training_weight_function": weights})
        self.assertEqual(evaluated, [])
        with self.assertRaisesRegex(ValueError, "supply one"):
            train_learning_workflow(Surrogate(), evaluate, DesignBox([0.0], [1.0]), strategy="scheduled_top_down",
                                    limits=limits, callbacks={"training_weight_function": weights,
                                                              "fitter": lambda model, samples, measures, stage: None})

    def test_mapping_training_weights_reach_every_fit_and_need_a_weighted_model(self) -> None:
        """Protect the training_weight_function callback of the scheduled top-down mapping workflow.

        The function receives the selected responses of each fit and the response limits, as in
        `train_learning_workflow`. A model without weight support raises ValueError before any evaluation, and a
        custom fitter conflicts with the function.
        Regression: `train_mapping_workflow` rejects the callback as an unknown lifecycle callback, or the
        weights never reach the fit.
        """
        from designoptrs import LearningEvaluation, train_mapping_workflow

        received: list[tuple[tuple[int, ...], FloatArray, FloatArray]] = []

        def weights(measures: FloatArray, lower: FloatArray, upper: FloatArray) -> FloatArray:
            """Record the call and return unit weights."""
            received.append((measures.shape, lower.copy(), upper.copy()))
            return np.ones(len(measures))

        evaluated: list[int] = []

        def evaluate(rows: FloatArray) -> LearningEvaluation[str]:
            """Return the exact response without physical channels and count the evaluated rows."""
            evaluated.append(len(rows))
            return LearningEvaluation(rows.copy(), np.empty((len(rows), 0)), "batch")

        limits = ResponseLimits([0.2], [0.8])
        result = train_mapping_workflow(
            Surrogate(), evaluate, DesignBox([0.0], [1.0]), initialization="designs",
            initial_designs=[[0.0], [0.5], [1.0]], strategy="scheduled_top_down", limits=limits,
            options={"run": {"iterations": 1}}, strategy_options={"model_type": "point-prediction", "candidate_count": 8},
            callbacks={"training_weight_function": weights}, seed=1)
        self.assertEqual(len(received), result["learning"]["model_fits"])
        shape, lower, upper = received[0]
        self.assertEqual(shape, (3, 1))
        np.testing.assert_array_equal(lower, [0.2])
        np.testing.assert_array_equal(upper, [0.8])
        evaluated.clear()
        with self.assertRaisesRegex(ValueError, "sample weights"):
            train_mapping_workflow(Surrogate("gaussian-process"), evaluate, DesignBox([0.0], [1.0]),
                                   initialization="designs", initial_designs=[[0.0], [1.0]],
                                   strategy="scheduled_top_down", limits=limits,
                                   callbacks={"training_weight_function": weights})
        self.assertEqual(evaluated, [])
        with self.assertRaisesRegex(ValueError, "supply one"):
            train_mapping_workflow(Surrogate(), evaluate, DesignBox([0.0], [1.0]), strategy="scheduled_top_down",
                                   limits=limits, callbacks={"training_weight_function": weights,
                                                             "fitter": lambda model, samples, measures, stage: None})

    def test_native_regional_samplers_keep_copied_proposals_and_separate_membership(self) -> None:
        """Literal proposals identify boundary ranking and explicit two-ray regional evidence without Python numerical search."""
        model = Surrogate()
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])

        def sampler(bounds: DesignBox, count: int) -> FloatArray:
            """Return literal finite proposals, including an already evaluated boundary design."""
            self.assertEqual(count, 3)
            return np.array([[0.25], [0.5], [0.75]])

        pool = sample_limit_random(model, DesignBox([0.0], [1.0]), 0, 3, upper=0.5,
                                   evaluation_ledger=[[0.5]], options={"retain_candidates": True, "region_growth_rate": 1.0}, sampler=sampler)
        self.assertEqual(pool["diagnostics"]["novel_candidates"], 2)
        self.assertIsNone(pool["is_in_requested_region"])
        self.assertEqual(pool["selection"]["designs"].shape, (1, 1))

        def starts(available: int, count: int) -> list[int]:
            """Choose the first available native training start for each ray."""
            return [0] * count

        def directions(count: int, dimension: int) -> FloatArray:
            """Return positive coordinate directions; native code handles normalization and both rays."""
            return np.ones((count, dimension))

        rays = sample_exploration_line_search(model, DesignBox([0.0], [1.0]), 0, 2, lower=0.25, upper=0.75,
                                              options={"retain_rays": True, "retain_history": True},
                                              start_selector=starts, direction_sampler=directions, seed=1)
        self.assertGreater(rays["diagnostics"]["predictor_rows"], 0)
        self.assertIsNotNone(rays["diagnostics"]["rays"])
        self.assertIsNotNone(rays["is_in_requested_region"])

    def test_custom_optimal_sampler_queries_native_functions_without_fabricated_convergence(self) -> None:
        """A safely scoped optimizer generator requests native gains and constraints while leaving unavailable reported metadata as None."""
        model = Surrogate("gaussian-process", options={"optimize_hyperparameters": False, "kernel_candidates": None, "basis_candidates": None})
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])

        def sampler(bounds: DesignBox, count: int) -> FloatArray:
            """Return an interior bounded start for every requested native trial."""
            return np.full((count, 1), 0.5)

        def optimizer(start: FloatArray, bounds: DesignBox, options: EffectiveAcquisitionOptimizerOptions) -> Generator[SamplingOptimizationQuery, FloatArray, SamplingOptimizationReport]:
            """Evaluate the supplied start through native gain and constraint queries, then return only observed coordinates and objective."""
            gains = yield {"kind": "acquisition", "samples": start[None, :]}
            residual = yield {"kind": "constraint", "samples": start[None, :]}
            self.assertLessEqual(residual[0], 0.0)
            return {"design": start, "objective": -float(gains[0])}

        result = sample_exploration_optimal_acquisition(model, DesignBox([0.0], [1.0]), 0,
                                                        lower=0.25, upper=0.75,
                                                        options={"trial_count": 1, "retain_candidates": True},
                                                        sampler=sampler, optimizer=optimizer)
        diagnostics = result["diagnostics"]
        self.assertIsNone(diagnostics["combined_converged"])
        self.assertIsNone(diagnostics["reported_optimizer_rows"])
        self.assertIsNone(diagnostics["reported_optimizer_iterations"])
        self.assertEqual(diagnostics["optimizer_calls"], 1)
        self.assertGreater(diagnostics["acquisition_calls"], 0)
        self.assertGreater(diagnostics["constraint_calls"], 0)
        self.assertIsNone(result["selection"]["optimizer_result"])
        np.testing.assert_array_equal(result["is_in_requested_region"], [True])

        def invalid_report(start: FloatArray, bounds: DesignBox, options: EffectiveAcquisitionOptimizerOptions) -> SamplingOptimizationReport:
            """Return an invalid Boolean iteration count to protect strict optimizer-report metadata."""
            return {"design": start, "objective": 0.0, "iterations": cast(int, True)}

        with self.assertRaises(TypeError):
            sample_limit_optimal_acquisition(model, DesignBox([0.0], [1.0]), 0, upper=0.5,
                                             options={"trial_count": 1}, sampler=sampler, optimizer=invalid_report)


if __name__ == "__main__":
    unittest.main()
