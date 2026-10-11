"""Check physical-evaluation eligibility and bounded classifier candidate retries.

Controlled samplers propose known, novel, and repeated designs. The trainer fits only
physically observed labels. A coordinate ledger excludes past observations without
inventing their responses. Row and estimated-array byte limits bound retry pools.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.classification import (
    ClassificationPrediction,
    classify_designs,
    train_svm_active,
)


@dataclass
class BoundaryClassifier:
    """Predict a signed score around the fixed boundary at one half.

    The stored design and label arrays are the supplied training observations.
    Absolute score ranks candidates by their distance from that boundary.
    """

    design_samples: np.ndarray
    labels: np.ndarray

    def predict(self, designs: np.ndarray) -> ClassificationPrediction:
        """Return one classification and finite score for each query row."""
        scores = designs[:, 0] - 0.5
        return ClassificationPrediction(scores >= 0, scores)


def fit_boundary_classifier(
    designs: np.ndarray,
    labels: np.ndarray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> BoundaryClassifier:
    """Retain actual observation rows as the classifier's fitted data."""
    return BoundaryClassifier(designs.copy(), labels.copy())


def test_initial_ledger_filters_known_and_duplicate_rows_before_evaluation() -> None:
    """Only the novel middle design supplies an initial training observation."""
    evaluated: list[np.ndarray] = []

    def measure(designs: np.ndarray) -> np.ndarray:
        """Record evaluated coordinates and return an analytic signed response."""
        evaluated.extend(designs.copy())
        return designs[:, :1] - 0.6

    result = train_svm_active(
        measure,
        Box([0.0], [1.0]),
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

    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject any attempted physical evaluation or fit without novel rows."""
        raise AssertionError("known-only initialization must not evaluate or fit")

    result = train_svm_active(
        forbidden,
        Box([0.0], [1.0]),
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
    assert result.work.outer_fits == 0
    assert result.work.completed_predictor_rows == 0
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
        Box([0.0], [1.0]),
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

    Parameters
    ----------
    iterations : int
        Zero checks passive resume. One checks new bounded evaluation.

    Notes
    -----
    Proposal bounds preserve the response limits that define historical labels.
    The ledger excludes a previously evaluated point absent from fitted data.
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

    def forbidden(designs: np.ndarray) -> np.ndarray:
        """Fail if an invalid candidate reaches physical evaluation."""
        raise AssertionError("exterior candidates must not be evaluated")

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

    def measure(designs: np.ndarray) -> np.ndarray:
        """Model two noisy observations with different signs at the same coordinate."""
        return np.array([[-0.1], [0.1]])

    result = train_svm_active(
        measure,
        Box([0.0], [1.0]),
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


@pytest.mark.parametrize("cap", ["rows", "bytes"])
def test_duplicate_retry_shrinks_to_each_work_cap_and_can_find_a_novel_design(cap: str) -> None:
    """A permitted retry can recover a novel design while respecting either resource cap."""
    policy = (
        ResourceBudgetPolicy(maximum_samples=3)
        if cap == "rows"
        else ResourceBudgetPolicy(maximum_memory_estimate_bytes=216)
    )

    def sample(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Offer a novel row only in a larger pool and reject oversized requests."""
        if count > 3:
            raise AssertionError("retry exceeded its resource cap")
        designs = np.full((count, 1), 0.5)
        if count > 2:
            designs[-1] = 0.6
        return designs

    result = train_svm_active(
        lambda designs: designs[:, :1],
        Box([0.0], [1.0]),
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        duplicate_retry_multiplier=10,
        sampling_function=sample,
        resource_policy=policy,
        iterations=1,
        logging_level="off",
    )

    assert result.iterations[0].used_duplicate_retry
    assert_allclose(result.iterations[0].evaluated_designs, [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1


@pytest.mark.parametrize("cap", ["rows", "bytes"])
def test_explicit_candidate_request_exceeding_a_cap_fails_before_initial_evaluation(
    cap: str,
) -> None:
    """A strict candidate request is validated before any costly initialization work."""

    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject mapping, fitting, and sampling when preflight should fail."""
        raise AssertionError("invalid candidate configuration reached expensive work")

    policy = (
        ResourceBudgetPolicy(maximum_samples=1)
        if cap == "rows"
        else ResourceBudgetPolicy(maximum_memory_estimate_bytes=100)
    )
    with pytest.raises(OverflowError, match="maximum_"):
        train_svm_active(
            forbidden,
            Box([0.0], [1.0]),
            classifier_trainer=forbidden,
            initial_sampling_function=forbidden,
            sampling_function=forbidden,
            candidate_count=2,
            resource_policy=policy,
            logging_level="off",
        )


@pytest.mark.parametrize("known", [[[np.nan]], [[np.inf]], [[0.2, 0.3]]])
def test_invalid_initial_evaluation_ledger_fails_before_physical_evaluation(known: object) -> None:
    """Ledger coordinates must be finite and dimensionally compatible."""

    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject any physical evaluation or fit with malformed ledger inputs."""
        raise AssertionError("invalid ledger reached expensive work")

    with pytest.raises(ValueError, match="initial_evaluation_ledger"):
        train_svm_active(
            forbidden,
            Box([0.0], [1.0]),
            initial_evaluation_ledger=np.asarray(known),
            classifier_trainer=forbidden,
            logging_level="off",
        )


def test_classifier_truth_keeps_negative_infinity_neutral_for_upper_only_bounds() -> None:
    """A negative-infinity response satisfies an upper-only requirement.

    The finite upper limit remains active in both calls.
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
        Box([0.0], [1.0]),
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
        Box([0.0], [1.0]),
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

    def forbidden_fit(*args: object, **kwargs: object) -> None:
        """Reject training when physical truth is malformed."""
        raise AssertionError("NaN truth reached classifier training")

    with pytest.raises(ValueError, match="performance"):
        train_svm_active(
            lambda designs: np.full_like(designs, np.nan),
            Box([0.0], [1.0]),
            initial_model=None
            if initial
            else BoundaryClassifier(np.array([[0.1]]), np.array([False])),
            classifier_trainer=forbidden_fit,
            number_initial_evaluations=1,
            candidate_count=1,
            initial_sampling_function=lambda box, count, rng: np.array([[0.5]]),
            sampling_function=lambda box, count, rng: np.array([[0.5]]),
            iterations=0 if initial else 1,
            logging_level="off",
        )
