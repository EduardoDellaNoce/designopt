"""Test support-vector machine (SVM) classification and classifier active learning.

Classifier labels state whether physical responses satisfy their response limits.
A controlled classifier with its decision boundary at x = 0.5 isolates candidate ranking
from classifier fitting. Controlled samplers propose known, novel, and repeated designs,
and a coordinate ledger excludes past observations without inventing their responses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import MappingResult
from designopt.core.arrays import BoolArray, FloatArray
from designopt.core.geometry import Box
from designopt.surrogate import (
    ClassificationPrediction,
    SvmActiveLearningOptions,
    classify_designs,
    train_svm_active,
    train_svm_classifier,
)
from designopt.surrogate.classification import validate_classification_batch

UNIT_BOX = Box([0.0], [1.0])


@dataclass
class BoundaryClassifier:
    """Predict the signed score x - 0.5 and retain the supplied training observations.

    Absolute score ranks candidates by their distance from the boundary.
    """

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return one classification and finite score for each query row."""
        scores = designs[:, 0] - 0.5
        return ClassificationPrediction(scores >= 0, scores)


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> BoundaryClassifier:
    """Retain actual observation rows as the classifier's fitted data."""
    return BoundaryClassifier(designs.copy(), labels.copy())


def forbidden(*args: object, **kwargs: object) -> object:
    """Fail if physical evaluation or fitting runs after a required rejection."""
    raise AssertionError("unexpected collaborator work")


def test_optional_svm_training_handles_two_and_one_class_data() -> None:
    """Two-class labels and one-class inlier/outlier decisions retain their meaning."""
    designs = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    labels = np.array([False, False, True, True])
    two_class = train_svm_classifier(designs, labels, two_class_options={"C": 10.0})
    assert_array_equal(two_class.predict(designs).labels, labels)
    one_class = train_svm_classifier(
        np.array([[-2.0], [-1.75], [-1.5], [-1.25], [-1.0]]),
        np.zeros(5, dtype=bool),
        one_class_options={"nu": 0.1, "gamma": 1.0},
    )
    assert one_class.is_one_class
    one_prediction = one_class.predict(np.array([[-1.5], [10.0]]))
    assert_array_equal(one_prediction.labels, [False, True])
    assert one_prediction.boundary_distance[0] > 0.0
    assert one_prediction.boundary_distance[1] < 0.0


def test_svm_sample_weights_change_the_fitted_label() -> None:
    """A tenfold weight on the true label decides two observations at one coordinate."""
    classifier = train_svm_classifier(
        [[0.0], [0.0]],
        [False, True],
        sample_weight=np.array([1.0, 10.0]),
        two_class_options={"kernel": "linear", "class_weight": None},
    )
    assert_array_equal(classifier.predict([[0.0]]).labels, [True])


def test_fitted_svm_returns_no_labels_for_an_empty_query() -> None:
    """A valid empty query gives an empty label vector."""
    classifier = train_svm_classifier([[0.0], [1.0]], [False, True])
    assert classifier.predict(np.empty((0, 1))).labels.shape == (0,)


@pytest.mark.parametrize("labels", [[0, np.nan, 1], [-1, 1, 1], [0, 2, 1]])
def test_svm_training_rejects_missing_and_nonbinary_labels(labels: object) -> None:
    """Unknown labels cannot silently become true-class observations."""
    with pytest.raises(ValueError, match="labels"):
        train_svm_classifier(np.array([[0.0], [0.5], [1.0]]), np.asarray(labels))


def test_classification_batch_validation_rejects_misaligned_rows() -> None:
    """One classification for two queries is rejected."""
    with pytest.raises(ValueError, match="classification_batch"):
        validate_classification_batch(ClassificationPrediction([True], [0.0]), 2)


def test_classifier_truth_keeps_negative_infinity_neutral_for_upper_only_bounds() -> None:
    """A negative-infinity response satisfies an upper-only requirement.

    Adding a finite lower bound rejects that response through the inclusive lower comparison.
    """
    measures = np.array([[-np.inf], [0.2], [1.2]])
    assert_array_equal(classify_designs(measures, -np.inf, 1.0), [True, True, False])
    assert_array_equal(classify_designs(measures, 0.0, 1.0), [False, True, False])


@pytest.mark.parametrize("bound", [-np.inf, np.nan])
def test_classifier_truth_rejects_positive_infinity_when_bounds_are_disabled(bound: float) -> None:
    """A physical rejection signal never becomes a true label through disabled bounds."""
    upper = np.inf if bound == -np.inf else np.nan
    labels = classify_designs(np.array([[-np.inf], [0.0], [np.inf]]), bound, upper)
    assert_array_equal(labels, [True, True, False])


@pytest.mark.parametrize("measures", [[[np.nan]], [[[0.0]]], [["invalid"]]])
def test_classifier_truth_rejects_nan_or_malformed_measure_arrays(measures: object) -> None:
    """Signed-infinity support does not accept missing or malformed physical truth."""
    with pytest.raises(ValueError, match="measures"):
        classify_designs(np.asarray(measures))


def test_svm_trainer_receives_options_and_iterations_trace_mapping_channels() -> None:
    """The injected trainer receives both option mappings; records keep every mapping output."""
    observed_options: list[tuple[object, object]] = []

    def trainer(
        designs: FloatArray,
        labels: BoolArray,
        two_options: Mapping[str, object] | None,
        one_options: Mapping[str, object] | None,
    ) -> BoundaryClassifier:
        observed_options.append((two_options, one_options))
        return BoundaryClassifier(designs.copy(), labels.copy())

    def mapping(designs: FloatArray) -> MappingResult:
        return MappingResult(designs[:, :1], 1.0 - designs[:, :1], {"designs": designs.tolist()})

    result = train_svm_active(
        mapping,
        UNIT_BOX,
        0.5,
        1.0,
        iterations=1,
        number_initial_evaluations=2,
        classifier_trainer=trainer,
        two_class_options={"C": 4.0},
        one_class_options={"nu": 0.1},
        candidate_count=2,
        initial_sampling_function=lambda box, count, rng: np.array([[0.2], [0.8]]),
        sampling_function=lambda box, count, rng: np.array([[0.49], [0.2]]),
        rng=np.random.default_rng(3),
    )
    assert observed_options
    assert all(options == ({"C": 4.0}, {"nu": 0.1}) for options in observed_options)
    # The score |x - 0.5| ranks the novel 0.49 nearest to the boundary.
    assert_allclose(result.iterations[0].evaluated_designs, [[0.49]], rtol=1e-12, atol=1e-12)
    assert result.design_samples.shape == (3, 1)
    assert result.iterations[0].mapping_metadata == {"designs": [[0.49]]}
    assert_allclose(result.iterations[0].performance, [[0.49]], atol=1e-12)
    assert_allclose(result.iterations[0].physical_feasibility, [[0.51]], atol=1e-12)


def test_svm_options_reject_zero_new_samples_per_iteration() -> None:
    """Each classifier round must request at least one new design."""
    with pytest.raises(ValueError, match="number_new_samples"):
        SvmActiveLearningOptions(number_new_samples_per_iteration=0)


@pytest.mark.parametrize("level,emits", [("info", True), (None, False), ("off", False)])
def test_svm_logging_level_controls_records_on_an_injected_logger(
    level: str | None, emits: bool
) -> None:
    """An info level emits progress records; None and off emit none at any logger severity."""
    records: list[logging.LogRecord] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.Logger("svm-progress", level=logging.DEBUG)
    logger.addHandler(Handler())
    train_svm_active(
        lambda designs: designs[:, :1],
        UNIT_BOX,
        0.5,
        1.0,
        iterations=1,
        number_initial_evaluations=2,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
        logging_level=level,
        logger=logger,
        rng=np.random.default_rng(4),
    )
    assert bool(records) is emits


def test_completion_log_reports_actual_budget_limited_round(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Completion evidence includes an actual round count and stable stop token."""
    caplog.set_level(logging.INFO, logger="designopt.surrogate.classification")
    result = train_svm_active(
        lambda x: x,
        UNIT_BOX,
        initial_model=BoundaryClassifier(np.array([[0.25]]), np.array([True])),
        classifier_trainer=fit_boundary_classifier,
        iterations=4,
        candidate_count=2,
        sampling_function=lambda box, count, rng: np.resize(np.array([[0.25], [0.75]]), (count, 1)),
        max_evaluations=1,
    )
    assert result.completed_rounds == 1
    assert result.effective_options.maximum_evaluations == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("evaluation_budget" in message and "1" in message for message in messages)


def test_resumed_multioutput_svm_broadcasts_scalar_limits_without_copying_model() -> None:
    """Resuming accepts the same scalar limits and need not copy a live classifier."""
    fitted = train_svm_classifier(np.array([[0.0], [1.0]]), np.array([True, False]))

    class LiveClassifier:
        design_samples = fitted.design_samples
        labels = fitted.labels

        def predict(self, designs: np.ndarray) -> object:
            return fitted.predict(designs)

        def __deepcopy__(self, memo: object) -> object:
            raise TypeError("live resources")

    result = train_svm_active(
        lambda x: np.column_stack((x[:, 0], x[:, 0] ** 2)),
        UNIT_BOX,
        upper_limits=0.75,
        initial_model=LiveClassifier(),
        iterations=1,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.linspace(0.2, 0.8, count)[:, None],
        retain_candidates=False,
        logging_level="off",
    )
    assert result.iterations[0].performance.shape[1] == 2
    assert result.iterations[0].model_before_update is None
    assert result.iterations[0].candidate_designs.size == 0


@pytest.mark.parametrize("retry", [False, True])
def test_classifier_query_boundary_precedes_expensive_evaluation(retry: bool) -> None:
    """Both standard and retry prediction batches reject missing result rows."""

    class MalformedClassifier(BoundaryClassifier):
        def predict(self, designs: np.ndarray) -> ClassificationPrediction:
            """Violate the selected query batch while keeping the other valid."""
            rows = designs.shape[0]
            if not retry or rows > 2:
                rows -= 1
            return ClassificationPrediction(np.ones(rows, dtype=bool), np.zeros(rows))

    with pytest.raises(ValueError, match="classification_batch"):
        train_svm_active(
            forbidden,
            UNIT_BOX,
            initial_model=MalformedClassifier(np.array([[0.25]]), np.array([True])),
            iterations=1,
            candidate_count=2,
            duplicate_retry_multiplier=2,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.25),
            logging_level="off",
        )


def test_initial_ledger_filters_known_and_duplicate_rows_before_evaluation() -> None:
    """Only the novel middle design supplies an initial training observation."""
    evaluated: list[np.ndarray] = []

    def measure(designs: np.ndarray) -> np.ndarray:
        """Record evaluated coordinates and return an analytic signed response."""
        evaluated.extend(designs.copy())
        return designs[:, :1] - 0.6

    result = train_svm_active(
        measure,
        UNIT_BOX,
        iterations=0,
        number_initial_evaluations=4,
        initial_sampling_function=lambda box, count, rng: np.array([[0.0], [0.5], [0.5], [1.0]]),
        initial_evaluation_ledger=np.array([[0.0], [1.0]]),
        classifier_trainer=fit_boundary_classifier,
        logging_level="off",
    )
    assert_allclose(evaluated, [[0.5]], atol=1e-12)
    assert_allclose(result.design_samples, [[0.5]], atol=1e-12)
    assert_allclose(result.performance_measures, [[-0.1]], atol=1e-12)
    assert_array_equal(result.labels, [True])
    assert result.evaluated_rows == 1
    assert result.model_fits == 1
    assert_allclose(np.sort(result.evaluation_ledger[:, 0]), [0.0, 0.5, 1.0], atol=1e-12)


def test_exhausted_initial_ledger_returns_unavailable_model_without_labels() -> None:
    """Known coordinates alone cannot create responses or a fitted classifier."""
    result = train_svm_active(
        forbidden,
        UNIT_BOX,
        iterations=2,
        number_initial_evaluations=2,
        initial_sampling_function=lambda box, count, rng: np.array([[0.0], [1.0]]),
        initial_evaluation_ledger=np.array([[0.0], [1.0]]),
        classifier_trainer=forbidden,
        logging_level="off",
    )
    assert result.model is None
    assert result.stop_reason == "no_novel_designs"
    assert result.design_samples.shape == (0, 1)
    assert result.labels.size == 0
    assert result.performance_measures is None
    assert result.physical_feasibility_measures is None
    assert result.initial_evaluation.performance is None
    assert result.initial_evaluation.physical_feasibility is None
    assert result.evaluated_rows == 0
    assert result.model_fits == 0
    assert result.completed_rounds == 0
    assert_allclose(result.evaluation_ledger, [[0.0], [1.0]], atol=1e-12)


def test_resumed_ledger_excludes_rows_absent_from_classifier_training_data() -> None:
    """Past evaluations remain ineligible even when the model does not retain them."""
    evaluated: list[np.ndarray] = []

    def measure(designs: np.ndarray) -> np.ndarray:
        """Record only physical observations selected from the eligible candidates."""
        evaluated.extend(designs.copy())
        return designs[:, :1]

    result = train_svm_active(
        measure,
        UNIT_BOX,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        initial_evaluation_ledger=np.array([[0.6]]),
        classifier_trainer=fit_boundary_classifier,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.array([[0.5], [0.6], [0.7]]),
        iterations=1,
        logging_level="off",
    )
    assert_allclose(evaluated, [[0.7]], atol=1e-12)
    assert result.evaluated_rows == 1
    assert_allclose(np.sort(result.evaluation_ledger[:, 0]), [0.5, 0.6, 0.7], atol=1e-12)


@pytest.mark.parametrize("iterations", [0, 1])
def test_classifier_resume_accepts_history_outside_narrower_proposal_box(iterations: int) -> None:
    """Retain old labels while a narrow proposal box bounds new physical observations.

    Proposal bounds preserve the response limits that define historical labels.
    The ledger excludes a previously evaluated point absent from fitted data.
    Zero iterations check passive resume. One iteration checks new bounded evaluation.
    """
    evaluated: list[np.ndarray] = []

    def measure(designs: np.ndarray) -> np.ndarray:
        """Record new designs and return an analytic signed response."""
        evaluated.extend(designs.copy())
        return designs[:, :1] - 0.5

    result = train_svm_active(
        measure,
        Box([0.25], [0.75]),
        initial_model=BoundaryClassifier(np.array([[0.0], [1.0]]), np.array([True, False])),
        initial_evaluation_ledger=np.array([[-1.0], [0.5], [2.0]]),
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        sampling_function=lambda box, count, rng: np.array([[0.5], [0.6]]),
        iterations=iterations,
        logging_level="off",
    )
    expected_designs = [[0.0], [1.0]] if iterations == 0 else [[0.0], [1.0], [0.6]]
    assert_allclose(result.design_samples, expected_designs, atol=1e-12)
    assert_array_equal(result.labels, [True, False] if iterations == 0 else [True, False, False])
    if iterations:
        assert_allclose(evaluated, [[0.6]], atol=1e-12)
        assert_allclose(result.iterations[0].performance, [[0.1]], atol=1e-12)
    else:
        assert not evaluated
        assert result.performance_measures is None
    assert result.evaluated_rows == iterations
    assert result.model_fits == iterations


def test_classifier_resume_rejects_new_candidates_outside_narrower_box() -> None:
    """Reject exterior new designs before they can provide labels.

    Broad-domain labels stay valid because the feasibility rule is unchanged.
    The sampler must still obey the current proposal box.
    """
    with pytest.raises(ValueError, match="out-of-bounds"):
        train_svm_active(
            forbidden,
            Box([0.25], [0.75]),
            initial_model=BoundaryClassifier(np.array([[0.0], [1.0]]), np.array([True, False])),
            candidate_count=1,
            sampling_function=lambda box, count, rng: np.array([[0.9]]),
            iterations=1,
            logging_level="off",
        )


@pytest.mark.parametrize("initial", [False, True])
def test_repeat_control_preserves_multiple_observations_at_one_coordinate(initial: bool) -> None:
    """Enabled repeats retain both same-coordinate observations and their different labels."""
    result = train_svm_active(
        lambda designs: np.array([[-0.1], [0.1]]),
        UNIT_BOX,
        initial_model=None if initial else BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        initial_evaluation_ledger=np.array([[0.5]]),
        classifier_trainer=fit_boundary_classifier,
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        iterations=0 if initial else 1,
        number_initial_evaluations=2,
        candidate_count=2,
        number_new_samples_per_iteration=2,
        allow_repeated_evaluations=True,
        logging_level="off",
    )
    assert result.evaluated_rows == 2
    assert_array_equal(result.labels[-2:], [True, False])
    assert_allclose(result.design_samples[-2:], [[0.5], [0.5]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.5]], atol=1e-12)


def test_duplicate_retry_pool_multiplies_the_candidate_count_and_finds_a_novel_design() -> None:
    """A retry draws candidate_count times the multiplier and can recover a novel design."""

    def sample(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Offer a novel row only in a pool larger than the standard request."""
        designs = np.full((count, 1), 0.5)
        if count > 2:
            designs[-1] = 0.6
        return designs

    result = train_svm_active(
        lambda designs: designs[:, :1],
        UNIT_BOX,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        duplicate_retry_multiplier=10,
        sampling_function=sample,
        iterations=1,
        logging_level="off",
    )
    assert result.iterations[0].used_duplicate_retry
    # The retry pool holds candidate_count * duplicate_retry_multiplier = 2 * 10 rows.
    assert result.iterations[0].candidate_designs.shape == (20, 1)
    assert_allclose(result.iterations[0].evaluated_designs, [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1


def test_svm_duplicate_retry_leaves_known_rows_unevaluated() -> None:
    """A duplicate retry that finds only known rows evaluates no design."""
    result = train_svm_active(
        forbidden,
        UNIT_BOX,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([True])),
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        duplicate_retry_multiplier=3,
        iterations=1,
        logging_level="off",
    )
    assert result.evaluated_rows == 0
    assert result.iterations[0].used_duplicate_retry
    assert result.iterations[0].evaluated_designs.shape == (0, 1)


def test_svm_resume_selects_novel_ranked_rows_before_batch_truncation() -> None:
    """Known best-scoring designs are removed before truncating the new-candidate batch."""
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        evaluated.append(x.copy())
        return x[:, :1]

    result = train_svm_active(
        measure,
        UNIT_BOX,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([True])),
        classifier_trainer=fit_boundary_classifier,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.array([[0.5], [0.6], [0.7]]),
        number_new_samples_per_iteration=2,
        iterations=3,
        max_evaluations=1,
        logging_level="off",
    )
    assert_allclose(evaluated[0], [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1
    assert result.stop_reason == "evaluation_budget"


@pytest.mark.parametrize("known", [[[np.inf]], [[0.2, 0.3]]])
def test_invalid_initial_evaluation_ledger_fails_before_physical_evaluation(known: object) -> None:
    """Ledger coordinates must be finite (infinity fails) and match the design width."""
    with pytest.raises(ValueError, match="initial_evaluation_ledger"):
        train_svm_active(
            forbidden,
            UNIT_BOX,
            initial_evaluation_ledger=np.asarray(known),
            classifier_trainer=forbidden,
            logging_level="off",
        )


def test_classifier_limits_must_broadcast_to_the_initial_measure_width() -> None:
    """Three limit pairs cannot label a two-output response, so no classifier is trained."""
    with pytest.raises(ValueError, match="limits"):
        train_svm_active(
            lambda designs: np.column_stack((designs[:, 0], designs[:, 0])),
            UNIT_BOX,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            iterations=0,
            number_initial_evaluations=2,
            classifier_trainer=forbidden,
            initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
            logging_level=None,
            rng=np.random.default_rng(4),
        )


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("choice", ["performance", "physical-feasibility"])
def test_svm_physical_truth_preserves_requirement_signals_and_fits_boolean_labels(
    initial: bool, choice: str
) -> None:
    """Initialization and later observations classify selected signals and retain both groups."""

    def truth(designs: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        """Return one inactive, one finite, and one rejected selected response."""
        signals = np.where(designs < 0.4, -np.inf, np.where(designs > 0.6, np.inf, 0.0))
        other = designs.copy()
        if choice == "performance":
            return signals, other, {"source": "physical-truth"}
        return other, signals, {"source": "physical-truth"}

    result = train_svm_active(
        truth,
        UNIT_BOX,
        lower_limits=-np.inf,
        upper_limits=np.inf,
        initial_model=None if initial else BoundaryClassifier(np.array([[0.1]]), np.array([False])),
        classifier_trainer=fit_boundary_classifier,
        initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.5], [0.75]]),
        sampling_function=lambda box, count, rng: np.array([[0.25], [0.5], [0.75]]),
        measure_choice=choice,
        number_initial_evaluations=3,
        candidate_count=3,
        number_new_samples_per_iteration=3,
        iterations=0 if initial else 1,
        logging_level="off",
    )
    evaluated = result.initial_designs if initial else result.iterations[0].evaluated_designs
    labels = result.labels if initial else result.iterations[0].labels
    order = np.argsort(evaluated[:, 0])
    assert_allclose(evaluated[order], [[0.25], [0.5], [0.75]], atol=1e-12)
    assert_array_equal(labels[order], [True, True, False])
    assert result.model is not None
    assert result.model.labels.dtype == np.dtype(bool)
    assert result.evaluated_rows == 3
    evaluation = result.initial_evaluation if initial else result.iterations[0]
    selected = (
        evaluation.performance if choice == "performance" else evaluation.physical_feasibility
    )
    other = evaluation.physical_feasibility if choice == "performance" else evaluation.performance
    assert_array_equal(selected[order], [[-np.inf], [0.0], [np.inf]])
    assert_allclose(other[order], [[0.25], [0.5], [0.75]], atol=1e-12)
    metadata = evaluation.metadata if initial else evaluation.mapping_metadata
    assert metadata == {"source": "physical-truth"}


@pytest.mark.parametrize("choice", ["performance", "physical-feasibility"])
def test_unselected_positive_infinity_does_not_change_classifier_labels(choice: str) -> None:
    """Only selected response requirements determine the classifier's physical-truth labels."""

    def truth(designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return finite selected responses and unselected rejection signals."""
        if choice == "performance":
            return np.zeros_like(designs), np.full_like(designs, np.inf)
        return np.full_like(designs, np.inf), np.zeros_like(designs)

    result = train_svm_active(
        truth,
        UNIT_BOX,
        classifier_trainer=fit_boundary_classifier,
        measure_choice=choice,
        number_initial_evaluations=1,
        initial_sampling_function=lambda box, count, rng: np.array([[0.5]]),
        iterations=0,
        logging_level="off",
    )
    assert_array_equal(result.labels, [True])


@pytest.mark.parametrize("initial", [False, True])
def test_svm_nan_truth_still_fails_before_training(initial: bool) -> None:
    """Initialization and update fitting reject NaN instead of inventing a false label."""
    with pytest.raises(ValueError, match="performance"):
        train_svm_active(
            lambda designs: np.full_like(designs, np.nan),
            UNIT_BOX,
            initial_model=None
            if initial
            else BoundaryClassifier(np.array([[0.1]]), np.array([False])),
            classifier_trainer=forbidden,
            number_initial_evaluations=1,
            candidate_count=1,
            initial_sampling_function=lambda box, count, rng: np.array([[0.5]]),
            sampling_function=lambda box, count, rng: np.array([[0.5]]),
            iterations=0 if initial else 1,
            logging_level="off",
        )
