"""Protect native classifier score orientation, probabilities, prior fits, and one-label behavior."""

from __future__ import annotations

from typing import cast
import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import Classifier
from designoptrs.contracts import ClassifierKind, SvmClassifierOptions, SvmFitDiagnostics, SvmSearchValidation

FloatArray = NDArray[np.float64]


class NativeClassifierBehavior(unittest.TestCase):
    """Keep support-vector margins distinct from logistic model probabilities."""

    def test_rich_classifier_workflow_retains_physical_infinity_and_native_retry_evidence(self) -> None:
        """A one-class fit gains the other label after a native duplicate retry, with complete pre-update snapshots."""
        from designoptrs import ClassificationPredicate, DesignBox, LearningEvaluation, ResponseLimits, WorkflowClassifier, train_classifier_workflow
        from designoptrs.contracts import LearningFitStage

        initial = LearningEvaluation[str](np.full((3, 1), np.inf), np.empty((3, 0)), "initial")
        counts: list[int] = []
        stages: list[str] = []

        def sampler(bounds: DesignBox, count: int) -> FloatArray:
            """Return only known rows first, then the exact requested novel retry batch."""
            counts.append(count)
            if len(counts) == 1:
                return np.array([[-0.1], [0.0], [0.1]])
            return np.linspace(0.4, 0.9, count)[:, None]

        def evaluate(rows: FloatArray) -> LearningEvaluation[str]:
            """Return strict rejection/acceptance limits as signed-infinite physical responses."""
            return LearningEvaluation(np.where(rows > 0.2, -np.inf, np.inf), np.empty((len(rows), 0)), "new")

        def fitter(current: WorkflowClassifier, rows: FloatArray, labels: FloatArray, stage: LearningFitStage) -> None:
            """Fit exact native zero/one label targets on the transactional classifier adapter."""
            stages.append(stage["operation"])
            current.fit(rows, labels)
            rows[:] = 99.0
            labels[:] = 99.0

        def snapshot(current: WorkflowClassifier) -> WorkflowClassifier:
            """Copy the actual fitted classifier and known labels into an independent complete checkpoint."""
            data, labels = current.training_data, current.labels
            assert data is not None and labels is not None
            assert current.predicate is not None
            return WorkflowClassifier.from_fitted(current.classifier, data["samples"], labels, current.predicate)

        result = train_classifier_workflow(Classifier("svm", options={"standardize": False}), evaluate,
                                           DesignBox([-1.0], [1.0]), ResponseLimits([-np.inf], [0.0]),
                                           initialization="observations", initial_designs=[[-0.1], [0.0], [0.1]],
                                           initial_evaluation=initial, options={"run": {"iterations": 1}, "snapshot": {"mode": "full-models"}},
                                           strategy_options={"candidate_count": 3}, sampler=sampler,
                                           callbacks={"fitter": fitter, "model_snapshotter": snapshot})
        self.assertEqual(counts, [3, 30])
        self.assertEqual(stages, ["initial", "replace"])
        learning = result["learning"]
        self.assertEqual(learning["model_fits"], 2)
        self.assertEqual(learning["evaluated_rows"], 1)
        history = learning["history"]
        assert history is not None
        evidence = history[0]["strategy_diagnostics"]
        self.assertTrue(evidence["used_retry"])
        self.assertEqual(evidence["candidate_pools"], 2)
        self.assertEqual(evidence["proposed_rows"], 33)
        self.assertEqual(evidence["predictor_rows"], 33)
        checkpoint = history[0]["snapshot"]
        assert checkpoint is not None and checkpoint["model"] is not None
        np.testing.assert_array_equal(checkpoint["model"].labels, [False, False, False])
        model = learning["model"]
        assert model is not None
        np.testing.assert_array_equal(model.labels, [False, False, False, True])
        self.assertIsNone(model.predict([[0.5]]).standard_deviation)
        physical = result["performance"]
        assert physical is not None
        np.testing.assert_array_equal(physical[:, 0], [np.inf, np.inf, np.inf, -np.inf])
        feasibility = result["physical_feasibility"]
        assert feasibility is not None
        self.assertEqual(feasibility.shape, (4, 0))

    def test_rich_classifier_resume_costs_no_initial_work_and_preserves_callback_errors(self) -> None:
        """Explicit historical labels support narrowed domains, and native sampler failures keep Python identity."""
        from designoptrs import ClassificationPredicate, DesignBox, LearningEvaluation, ResponseLimits, WorkflowClassifier, train_classifier_workflow

        classifier = Classifier("logistic")
        classifier.fit([[-2.0], [-1.0], [1.0], [2.0]], [False, False, True, True])
        template = WorkflowClassifier.from_fitted(classifier, [[-2.0], [-1.0], [1.0], [2.0]], [False, False, True, True], ClassificationPredicate("performance", ResponseLimits([-np.inf], [0.0])))

        def evaluate(rows: FloatArray) -> LearningEvaluation[str]:
            """Return finite physical responses only if a new physical design is selected."""
            return LearningEvaluation(rows.copy(), metadata="new")

        idle = train_classifier_workflow(template, evaluate, DesignBox([-0.5], [0.5]), ResponseLimits([-np.inf], [0.0]),
                                         initialization="model", options={"run": {"iterations": 0}})
        self.assertEqual(idle["learning"]["evaluated_rows"], 0)
        self.assertEqual(idle["learning"]["model_fits"], 0)
        self.assertIsNone(idle["performance"])
        failure = LookupError("original classifier pool failure")

        def sampler(bounds: DesignBox, count: int) -> FloatArray:
            """Raise the exact original pool-provider exception."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            train_classifier_workflow(template, evaluate, DesignBox([-0.5], [0.5]), ResponseLimits([-np.inf], [0.0]),
                                      initialization="model", options={"run": {"iterations": 1}}, sampler=sampler)
        self.assertIs(raised.exception, failure)
        np.testing.assert_array_equal(template.labels, [False, False, True, True])

    def test_classifier_families_keep_orientation_copies_and_previous_fit(self) -> None:
        """Weighted fitting uses Boolean labels and retains its accepted state after invalid replacement data."""
        kinds: tuple[ClassifierKind, ...] = ("svm", "logistic")
        samples = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        labels = np.array([False, False, True, True])
        for kind in kinds:
            with self.subTest(kind=kind):
                model = Classifier(kind, options={"retain_history": True})
                self.assertIsNone(model.diagnostics)
                self.assertIsNone(model.support_vectors)
                model.fit(samples, labels, weights=[1.0, 2.0, 2.0, 1.0])
                prediction = model.classify([[-1.0], [1.0]])
                np.testing.assert_array_equal(prediction["labels"], [False, True])
                self.assertLess(prediction["decision"][0], 0.0)
                self.assertGreater(prediction["decision"][1], 0.0)
                diagnostics = model.diagnostics
                assert diagnostics is not None
                self.assertEqual(diagnostics["kind"], kind)
                self.assertTrue(diagnostics["converged"])
                if kind == "svm":
                    self.assertIsNone(prediction["probability_true"])
                    self.assertIsNotNone(model.support_vectors)
                else:
                    probability = prediction["probability_true"]
                    assert probability is not None
                    self.assertTrue(np.all((probability > 0.0) & (probability < 1.0)))
                with self.assertRaises(ValueError):
                    model.fit(samples, labels, weights=[-1.0, 1.0, 1.0, 1.0])
                prediction["labels"][:] = True
                np.testing.assert_array_equal(model.classify([[-1.0], [1.0]])["labels"], [False, True])
                with self.assertRaises(TypeError):
                    model.fit(samples, [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            Classifier("svm", options=cast(SvmClassifierOptions, {"unknown": 1}))
        with self.assertRaises(TypeError):
            Classifier("svm", options={"c": cast(float, np.complex128(1.0 + 2.0j))})
        with self.assertRaises(TypeError):
            Classifier("logistic", options={"maximum_iterations": cast(int, True)})

    def test_one_class_support_regions_and_constant_logistic_fits_remain_distinct(self) -> None:
        """SVM learns the occupied region with true-oriented scores; logistic reports its observed constant class."""
        samples = [[-0.1], [0.0], [0.1]]
        for observed in (False, True):
            with self.subTest(observed=observed):
                svm = Classifier("svm", options={"gamma": 1.0, "nu": 0.5, "standardize": False})
                svm.fit(samples, [observed] * 3)
                prediction = svm.classify([[0.0], [10.0]])
                np.testing.assert_array_equal(prediction["labels"], [observed, not observed])
                self.assertIsNone(prediction["probability_true"])
                diagnostics = svm.diagnostics
                assert diagnostics is not None and diagnostics["kind"] == "svm"
                self.assertEqual(diagnostics["one_class_label"], observed)
                logistic = Classifier("logistic")
                logistic.fit(samples, [observed] * 3)
                constant = logistic.classify([[-10.0], [10.0]])
                np.testing.assert_array_equal(constant["labels"], [observed, observed])
                np.testing.assert_array_equal(constant["probability_true"], [float(observed), float(observed)])
                details = logistic.diagnostics
                assert details is not None and details["kind"] == "logistic"
                self.assertEqual(details["constant_class"], observed)

    def test_svm_search_validation_selects_the_partition_of_the_search(self) -> None:
        """Protect the search_validation option of the SVM classifier.

        A supplied partition is the retained fold of each row, and a holdout search makes at most trials + 1 fits.
        Keys of another method and an unknown method raise ValueError. Regression: the option is ignored, so the
        default five-fold search runs, or a holdout record accepts k-fold keys.
        """
        samples = np.array([[-4.0], [-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0], [4.0]])
        labels = np.array([False, False, False, False, True, True, True, True])
        folds = [0, 1, 0, 1, 0, 1, 0, 1]
        partition = Classifier("svm", options={"hyperparameter_trials": 3, "retain_history": True,
                               "search_validation": {"method": "partition", "folds": folds}})
        partition.fit(samples, labels)
        diagnostics = cast(SvmFitDiagnostics, partition.diagnostics)
        retained = diagnostics["folds"]
        assert retained is not None
        np.testing.assert_array_equal(retained, folds)
        holdout = Classifier("svm", options={"hyperparameter_trials": 3,
                             "search_validation": {"method": "holdout", "fraction": 0.25}})
        holdout.fit(samples, labels)
        self.assertLessEqual(cast(SvmFitDiagnostics, holdout.diagnostics)["estimator_fits"], 4)
        with self.assertRaisesRegex(ValueError, "fold_count"):
            Classifier("svm", options={"search_validation": cast(SvmSearchValidation, {"method": "holdout", "fold_count": 2})})
        with self.assertRaises(ValueError):
            Classifier("svm", options={"search_validation": cast(SvmSearchValidation, {"method": "bootstrap"})})


if __name__ == "__main__":
    unittest.main()
