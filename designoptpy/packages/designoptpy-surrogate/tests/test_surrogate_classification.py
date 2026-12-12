# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test support-vector machine (SVM) classification and classifier active learning."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core import MappingResult
from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    ActiveLearningSnapshotPolicy,
    ClassificationPredicate,
    ClassificationPrediction,
    PeriodicSearchSvmTrainer,
    SklearnSvmClassifier,
    SnapshotMode,
    SvmActiveLearningOptions,
    SvmHoldoutValidation,
    SvmKFoldValidation,
    SvmPartitionValidation,
    classify_designs,
    train_svm_active,
    train_svm_classifier,
)
from designoptpy.surrogate.classification import (
    _stratified_folds,
    _stratified_holdout,
    validate_classification_batch,
)

UNIT_BOX = Box([0.0], [1.0])
# Labels of the controlled resumed classifiers: feasible when the response is <= 0.
AT_MOST_ZERO = ClassificationPredicate("performance", -np.inf, 0.0)


@dataclass
class BoundaryClassifier:
    """Predict the signed score x - 0.5 and retain the training observations."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return one label and one signed score per query row."""
        scores = designs[:, 0] - 0.5
        return ClassificationPrediction(scores >= 0, scores)


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> BoundaryClassifier:
    """Return a ``BoundaryClassifier`` that keeps copies of the observations."""
    return BoundaryClassifier(designs.copy(), labels.copy())


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if physical evaluation or fitting runs after a required rejection."""
    raise AssertionError("unexpected collaborator work")


def test_optional_svm_training_handles_two_and_one_class_data() -> None:
    """Two-class and one-class SVM fits keep the meaning of their Boolean labels."""
    designs = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    labels = np.array([False, False, True, True])
    two_class = train_svm_classifier(
        designs, labels, two_class_options={"C": 10.0}, hyperparameter_trials=None
    )
    assert_array_equal(two_class.predict(designs).labels, labels)
    assert two_class.box_constraint == 10.0
    # One-class fits use standardized designs. The sample variance 5/32 makes gamma = 5/32
    # the kernel exp(-(u - v)**2) in original units, which puts the middle row clearly
    # inside. With gamma = 1, the middle row becomes a support vector on the boundary.
    one_class = train_svm_classifier(
        np.array([[-2.0], [-1.75], [-1.5], [-1.25], [-1.0]]),
        np.zeros(5, dtype=bool),
        one_class_options={"nu": 0.1, "gamma": 5.0 / 32.0},
    )
    assert one_class.is_one_class
    one_prediction = one_class.predict(np.array([[-1.5], [10.0]]))
    assert_array_equal(one_prediction.labels, [False, True])
    # The scores are positive for True, also in a one-class fit of False.
    assert one_prediction.decision_score[0] < 0.0
    assert one_prediction.decision_score[1] > 0.0


def test_imbalanced_labels_use_class_prior_standardization_and_keep_the_rare_class() -> None:
    """Class-prior weights standardize imbalanced labels and keep the rare class."""
    designs = np.array([[0.0], [1.0], [2.0], [10.0]])
    labels = np.array([False, False, False, True])
    classifier = train_svm_classifier(designs, labels)
    assert classifier.center is not None and classifier.scale is not None
    # Class-prior weights 1/6, 1/6, 1/6, 1/2 give the mean 5.5, not the plain mean 3.25.
    assert_allclose(classifier.center, [5.5], rtol=1e-12)
    # Weighted squared deviations 20.58333 divided by 1 - sum(w**2) = 2/3 give 30.875.
    assert_allclose(classifier.scale, [np.sqrt(30.875)], rtol=1e-12)
    # One True row is too few for stratified folds, so fixed C = 1 and scale 1 apply.
    assert (classifier.box_constraint, classifier.kernel_scale) == (1.0, 1.0)
    assert classifier.search_score is None
    assert_array_equal(classifier.predict([[0.0], [10.0]]).labels, [False, True])
    weighted = train_svm_classifier(designs, labels, sample_weight=np.array([1.0, 1.0, 10.0, 1.0]))
    # The tenfold weight moves the center within its class: False weights 1/12, 1/12, 10/12.
    assert weighted.center is not None
    assert_allclose(weighted.center, [(2.0 * 10.0 / 12.0 + 1.0 / 12.0) / 2.0 + 5.0], rtol=1e-12)


def test_constant_coordinate_is_centered_and_counts_in_the_kernel_scale() -> None:
    """A constant column keeps scale 1 and still counts in the kernel scale sqrt(d)."""
    designs = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    labels = np.array([False, False, True, True])
    classifier = train_svm_classifier(designs, labels, hyperparameter_trials=None)
    assert classifier.center is not None and classifier.scale is not None
    # Equal weights 1/4 give the mean 1.5 and the variance 1.25 / 0.75 = 5/3.
    assert_allclose(classifier.center, [1.5, 5.0], rtol=1e-12)
    assert_allclose(classifier.scale, [np.sqrt(5.0 / 3.0), 1.0], rtol=1e-12)
    # Counting the constant column gives d = 2, so kernel scale sqrt(2) and gamma = 1/2.
    assert classifier.kernel_scale == pytest.approx(np.sqrt(2.0))
    assert_array_equal(classifier.predict([[0.0, 5.0], [3.0, 5.0]]).labels, [False, True])


def test_constant_coordinate_keeps_unit_scale_under_imbalanced_class_weights() -> None:
    """A constant column keeps scale 1 under class weights whose sum has roundoff."""
    designs = np.column_stack((np.arange(7.0), np.full(7, 7.0)))
    labels = np.arange(7) == 6
    classifier = train_svm_classifier(designs, labels, hyperparameter_trials=None)
    assert classifier.center is not None and classifier.scale is not None
    # Weights 1/12 per False row and 1/2 for the True row can sum the constant 7 to
    # 6.999999999999999. Dividing by that residual would give a scale near 1e-15.
    assert classifier.center[1] == 7.0
    assert classifier.scale[1] == 1.0
    # With such a scale, the step 7 -> 7.1 would move 1e14 standardized units and flip a label.
    assert_array_equal(classifier.predict([[6.0, 7.0], [6.0, 7.1]]).labels, [True, True])


def test_svm_search_breaks_ties_by_training_accuracy() -> None:
    """Among tied best search scores, the refit that reproduces the training labels wins."""
    # With 11 rows, the first trial with a perfect pooled score has a tiny C and labels
    # every row False after the refit.
    designs = np.linspace(0.0, 1.0, 11).reshape(-1, 1)
    labels = designs[:, 0] <= 0.5
    classifier = train_svm_classifier(designs, labels)
    assert classifier.search_score == 1.0
    assert classifier.training_score == 1.0
    assert_array_equal(classifier.predict(designs).labels, labels)


def test_svm_search_selects_reproducible_hyperparameters_in_the_search_range() -> None:
    """The default search repeats its choice and stays in [1e-3, 1e3]."""
    designs = np.array([[0.0], [0.1], [0.9], [1.0]])
    labels = np.array([False, False, True, True])
    # Two rows per class give min(5, 4) = 4 folds; the fixed default seed repeats the search.
    first = train_svm_classifier(designs, labels)
    second = train_svm_classifier(designs, labels)
    assert first.box_constraint is not None and first.kernel_scale is not None
    assert 1e-3 <= first.box_constraint <= 1e3
    assert 1e-3 <= first.kernel_scale <= 1e3
    assert first.search_score is not None and 0.0 <= first.search_score <= 1.0
    assert (first.box_constraint, first.kernel_scale) == (
        second.box_constraint,
        second.kernel_scale,
    )
    with pytest.raises(ValueError, match="hyperparameter_trials=None"):
        train_svm_classifier(designs, labels, two_class_options={"C": 2.0})


def test_svm_search_workers_select_the_serial_pair_and_score() -> None:
    """Search threads select the serial pair and score, and reject a random_state of None."""
    designs = np.linspace(0.0, 1.0, 24)[:, None]
    # Overlapping label groups make trial scores differ, so the first maximum decides.
    # Every random draw of the search occurs before the trials.
    labels = (designs[:, 0] > 0.4) ^ (np.arange(24) % 7 == 0)
    options = {"random_state": 3}
    serial = train_svm_classifier(designs, labels, two_class_options=options)
    threaded = train_svm_classifier(designs, labels, two_class_options=options, search_workers=3)
    assert (threaded.box_constraint, threaded.kernel_scale, threaded.search_score) == (
        serial.box_constraint,
        serial.kernel_scale,
        serial.search_score,
    )
    with pytest.raises(ValueError, match="integer random_state"):
        train_svm_classifier(
            designs, labels, two_class_options={"random_state": None}, search_workers=2
        )


@pytest.mark.parametrize(
    "labels,trials",
    [([False, False, True, True], None), ([False, False, False, True], 2)],
    ids=["search-off", "minority-too-small"],
)
def test_svm_search_workers_have_no_effect_without_a_search(
    labels: list[bool], trials: int | None
) -> None:
    """Search workers need no random_state and change nothing when no search runs."""
    designs = np.linspace(0.0, 1.0, 4)[:, None]
    serial = train_svm_classifier(designs, labels, hyperparameter_trials=trials)
    threaded = train_svm_classifier(designs, labels, hyperparameter_trials=trials, search_workers=2)
    assert threaded.search_score is None
    assert (threaded.box_constraint, threaded.kernel_scale) == (
        serial.box_constraint,
        serial.kernel_scale,
    )
    np.testing.assert_array_equal(
        threaded.decision_function(designs), serial.decision_function(designs)
    )


def test_periodic_search_trainer_reuses_the_searched_pair_between_searches() -> None:
    """Interval 2 searches at the first and third two-class fits; one-class fits do not count."""
    trainer = PeriodicSearchSvmTrainer(search_interval=2, hyperparameter_trials=4)
    designs = np.array([[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]])
    labels = np.array([False, False, False, True, True, True])
    # The one-class fit comes first and does not count toward the interval.
    one_class = trainer(designs[:3], labels[:3], None, None)
    first = trainer(designs, labels, None, None)
    second = trainer(designs[1:], labels[1:], None, None)
    third = trainer(designs[:-1], labels[:-1], None, None)
    assert isinstance(one_class, SklearnSvmClassifier)
    assert isinstance(first, SklearnSvmClassifier)
    assert isinstance(second, SklearnSvmClassifier)
    assert isinstance(third, SklearnSvmClassifier)
    assert one_class.search_score is None
    assert first.search_score is not None and third.search_score is not None
    assert second.search_score is None
    assert second.box_constraint == first.box_constraint
    with pytest.raises(ValueError, match="search_interval"):
        PeriodicSearchSvmTrainer(search_interval=0)


def test_svm_search_score_ignores_a_zero_weight_row() -> None:
    """A zero-weight row counts in neither the fold fits nor the search score."""
    # False rows at 0..4 and True rows at 10..19 are separable; one True row at 2.5 is not.
    # Unweighted, that row lowers the pooled True recall, so no trial scores 1.
    designs = np.concatenate((np.arange(5.0), np.arange(10.0, 20.0), [2.5]))[:, None]
    labels = np.arange(16) >= 5
    unweighted = train_svm_classifier(designs, labels)
    weighted = train_svm_classifier(
        designs, labels, sample_weight=np.concatenate((np.ones(15), [0.0]))
    )
    assert unweighted.search_score is not None and unweighted.search_score < 1.0
    assert weighted.search_score == 1.0


@pytest.mark.parametrize(("per_label", "fold_count"), [(2, 4), (3, 5)])
def test_svm_search_folds_follow_a_stratified_partition(per_label: int, fold_count: int) -> None:
    """Small label groups give min(5, n) folds with both labels in every training part."""
    labels = np.repeat([False, True], per_label)
    folds = _stratified_folds(labels, np.random.default_rng(0))
    assert sorted(set(folds.tolist())) == list(range(fold_count))
    for fold in range(fold_count):
        training = labels[folds != fold]
        assert np.any(training) and not np.all(training)
    # scikit-learn StratifiedKFold rejects 3 rows per label with 5 folds; this search runs.
    designs = np.linspace(0.0, 1.0, 2 * per_label)[:, None]
    classifier = train_svm_classifier(designs, labels)
    assert classifier.search_score is not None and 0.0 <= classifier.search_score <= 1.0


def _overlapping_labels() -> tuple[FloatArray, BoolArray]:
    """Return 20 random 2-D designs with labels that do not depend on them."""
    generator = np.random.default_rng(11)
    designs = generator.uniform(size=(20, 2))
    return designs, generator.permutation(np.arange(20) >= 8)


def test_svm_explicit_five_fold_validation_matches_the_default_search() -> None:
    """Explicit five-fold validation records select the same pair and score as the default."""
    # The default is five static stratified folds drawn from the same generator.
    designs, labels = _overlapping_labels()
    results = [
        train_svm_classifier(designs, labels, hyperparameter_trials=5, search_validation=value)
        for value in (
            None,
            SvmKFoldValidation(),
            SvmKFoldValidation(fold_count=5, repartition=False),
        )
    ]
    pairs = {(model.box_constraint, model.kernel_scale, model.search_score) for model in results}
    assert len(pairs) == 1


@pytest.mark.parametrize(
    ("fraction", "false_rows", "true_rows", "false_validated", "true_validated"),
    [
        (0.2, 10, 10, 2, 2),
        (0.2, 2, 8, 1, 2),
        (0.5, 3, 5, 2, 3),
        (0.9, 2, 20, 1, 18),
        (0.25, 4, 6, 1, 2),
        (1e-9, 5, 5, 1, 1),
    ],
)
def test_svm_holdout_validates_the_documented_class_counts(
    fraction: float,
    false_rows: int,
    true_rows: int,
    false_validated: int,
    true_validated: int,
) -> None:
    """Holdout validates ``min(max(floor(f * n_k + 0.5), 1), n_k - 1)`` rows per label."""
    # For example, 0.2 * 2 + 0.5 rounds down to 0, and the lower bound gives 1 row.
    # The bounds keep both labels in both parts. DesignOptRs shares this rule.
    target = np.repeat([False, True], [false_rows, true_rows])
    validated = _stratified_holdout(target, fraction, np.random.default_rng(0))
    assert np.count_nonzero(validated & ~target) == false_validated
    assert np.count_nonzero(validated & target) == true_validated


def test_svm_holdout_search_scores_only_the_validation_rows() -> None:
    """A holdout search scores only the validation rows."""
    designs, labels = _overlapping_labels()
    model = train_svm_classifier(
        designs,
        labels,
        hyperparameter_trials=5,
        search_validation=SvmHoldoutValidation(0.25),
    )
    assert model.search_score is not None
    # 8 False and 12 True rows validate 2 False and 3 True rows, so the score
    # 0.5 * (a / 2 + b / 3) is a multiple of 1/12. All 20 rows would in general not give one.
    scaled = 12.0 * model.search_score
    assert abs(scaled - round(scaled)) < 1e-12


def test_svm_repartition_with_one_trial_draws_the_static_partition() -> None:
    """One repartitioned trial equals the static search, and a seed repeats repartitions."""
    designs, labels = _overlapping_labels()
    # The search draws the trial values first and then one partition per trial.
    repartition = SvmKFoldValidation(repartition=True)
    static = train_svm_classifier(designs, labels, hyperparameter_trials=1)
    single = train_svm_classifier(
        designs, labels, hyperparameter_trials=1, search_validation=repartition
    )
    assert (single.box_constraint, single.kernel_scale, single.search_score) == (
        static.box_constraint,
        static.kernel_scale,
        static.search_score,
    )
    first, second = (
        train_svm_classifier(
            designs, labels, hyperparameter_trials=3, rng=4, search_validation=repartition
        )
        for _ in range(2)
    )
    assert (first.box_constraint, first.kernel_scale, first.search_score) == (
        second.box_constraint,
        second.kernel_scale,
        second.search_score,
    )


def _search_with(validation: object) -> SklearnSvmClassifier:
    """Run a two-trial search on four rows with a caller validation value."""
    designs = np.array([[0.0], [0.1], [0.9], [1.0]])
    labels = np.array([False, False, True, True])
    return train_svm_classifier(
        designs,
        labels,
        hyperparameter_trials=2,
        search_validation=validation,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("make_invalid", "error", "message"),
    [
        (lambda: SvmKFoldValidation(fold_count=1), ValueError, "fold_count"),
        (lambda: SvmHoldoutValidation(1.0), ValueError, r"fraction must lie in \(0, 1\)"),
        (lambda: SvmHoldoutValidation(0.0), ValueError, r"fraction must lie in \(0, 1\)"),
        (lambda: SvmHoldoutValidation(True), TypeError, "fraction"),
        (lambda: SvmKFoldValidation(repartition=1), TypeError, "repartition must be bool"),  # type: ignore[arg-type]
        (lambda: SvmPartitionValidation(np.array([0.0, 1.0])), ValueError, "nonnegative"),
        # An unsigned fold above the int64 maximum would wrap to a negative stored value.
        (
            lambda: SvmPartitionValidation(np.array([0, 2**63, 0, 2**63], dtype=np.uint64)),
            ValueError,
            "int64 maximum",
        ),
        (lambda: _search_with("k-fold"), TypeError, "search_validation must be"),
        (
            lambda: _search_with(SvmPartitionValidation(np.array([0, 1, 0]))),
            ValueError,
            "one fold per training row",
        ),
        (
            lambda: _search_with(SvmPartitionValidation(np.array([0, 2, 0, 2]))),
            ValueError,
            "without gaps",
        ),
        (
            lambda: _search_with(SvmPartitionValidation(np.array([0, 0, 0, 0]))),
            ValueError,
            "at least two folds",
        ),
        # With labels F, F, T, T, fold 0 leaves only True rows in its training part.
        (
            lambda: _search_with(SvmPartitionValidation(np.array([0, 0, 1, 1]))),
            ValueError,
            "both labels in every training part",
        ),
        # The periodic trainer refits on more rows, so it rejects a partition when built.
        (
            lambda: PeriodicSearchSvmTrainer(
                search_validation=SvmPartitionValidation(np.array([0, 1, 0, 1]))
            ),
            ValueError,
            "needs k-fold or holdout validation",
        ),
    ],
    ids=[
        "one-fold-count",
        "fraction-one",
        "fraction-zero",
        "fraction-bool",
        "repartition-int",
        "float-folds",
        "unsigned-folds-above-int64",
        "not-a-record",
        "wrong-length",
        "fold-gap",
        "single-fold",
        "one-label-training-part",
        "periodic-trainer-partition",
    ],
)
def test_svm_search_validation_rejects_invalid_partitions(
    make_invalid: Callable[[], object], error: type[Exception], message: str
) -> None:
    """Invalid validation records and partitions raise before any fit or evaluation."""
    with pytest.raises(error, match=message):
        make_invalid()


def test_periodic_search_trainer_forwards_the_search_validation() -> None:
    """The periodic trainer uses its search validation, here a holdout."""
    designs, labels = _overlapping_labels()
    holdout = SvmHoldoutValidation(0.25)
    trainer = PeriodicSearchSvmTrainer(
        search_interval=1, hyperparameter_trials=5, search_validation=holdout
    )
    trained = trainer(designs, labels, None, None)
    direct = train_svm_classifier(
        designs, labels, hyperparameter_trials=5, search_validation=holdout
    )
    five_fold = train_svm_classifier(designs, labels, hyperparameter_trials=5)
    assert isinstance(trained, SklearnSvmClassifier)
    pair = (trained.box_constraint, trained.kernel_scale, trained.search_score)
    assert pair == (direct.box_constraint, direct.kernel_scale, direct.search_score)
    # For these labels the five-fold pair differs, so the trainer must have used the holdout.
    assert pair != (five_fold.box_constraint, five_fold.kernel_scale, five_fold.search_score)


def test_fitted_svm_returns_no_labels_for_an_empty_query() -> None:
    """An empty query gives an empty label vector."""
    classifier = train_svm_classifier([[0.0], [1.0]], [False, True])
    assert classifier.predict(np.empty((0, 1))).labels.shape == (0,)


@dataclass
class ScriptedEstimator:
    """Return fixed decision scores and fixed estimator labels for any query."""

    scores: FloatArray
    labels: FloatArray

    def decision_function(self, samples: FloatArray) -> FloatArray:
        """Return the fixed scores."""
        return self.scores

    def predict(self, samples: FloatArray) -> FloatArray:
        """Return the fixed labels."""
        return self.labels


def test_two_class_svm_reports_misaligned_scores_with_the_alignment_message() -> None:
    """Misaligned scores raise the label-alignment error from both query methods."""
    # One valid label but two scores; checking scores first gave the batch-size message.
    estimator = ScriptedEstimator(np.ones(2), np.ones(1))
    classifier = SklearnSvmClassifier(estimator, np.array([[0.0], [1.0]]), np.array([False, True]))
    for query_method in (classifier.predict, classifier.decision_function):
        with pytest.raises(
            ValueError, match="labels and decision scores must be finite and aligned"
        ):
            query_method(np.array([[0.5]]))


def test_svm_decision_function_does_not_read_the_estimator_labels() -> None:
    """Invalid estimator labels make ``predict`` fail but leave the scores available."""
    # The label 7 is not binary; the score 0.25 is finite.
    estimator = ScriptedEstimator(np.array([0.25]), np.array([7.0]))
    classifier = SklearnSvmClassifier(estimator, np.array([[0.0], [1.0]]), np.array([False, True]))
    query = np.array([[0.5]])
    assert_array_equal(classifier.decision_function(query), [0.25])
    with pytest.raises(ValueError, match="labels must contain boolean"):
        classifier.predict(query)


@pytest.mark.parametrize("labels", [[0, np.nan, 1], [-1, 1, 1], [0, 2, 1]])
def test_svm_training_rejects_missing_and_nonbinary_labels(
    labels: list[int | float] | list[int],
) -> None:
    """Missing or nonbinary training labels raise instead of becoming True labels."""
    with pytest.raises(ValueError, match="labels"):
        train_svm_classifier(np.array([[0.0], [0.5], [1.0]]), np.asarray(labels))


def test_classification_batch_validation_rejects_misaligned_rows() -> None:
    """One classification for two queries raises."""
    with pytest.raises(ValueError, match="classification_batch"):
        validate_classification_batch(ClassificationPrediction([True], [0.0]), 2)


def test_classifier_truth_keeps_negative_infinity_neutral_for_upper_only_bounds() -> None:
    """A negative-infinity response satisfies an upper-only requirement."""
    measures = np.array([[-np.inf], [0.2], [1.2]])
    assert_array_equal(classify_designs(measures, -np.inf, 1.0), [True, True, False])
    # A finite lower bound rejects -inf through the inclusive lower comparison.
    assert_array_equal(classify_designs(measures, 0.0, 1.0), [False, True, False])


@pytest.mark.parametrize("bound", [-np.inf, np.nan])
def test_classifier_truth_rejects_positive_infinity_when_bounds_are_disabled(bound: float) -> None:
    """A positive-infinity rejection signal stays False when the bounds are disabled."""
    upper = np.inf if bound == -np.inf else np.nan
    labels = classify_designs(np.array([[-np.inf], [0.0], [np.inf]]), bound, upper)
    assert_array_equal(labels, [True, True, False])


@pytest.mark.parametrize("measures", [[[np.nan]], [[[0.0]]], [["invalid"]]])
def test_classifier_truth_rejects_nan_or_malformed_measure_arrays(
    measures: list[list[float]] | list[list[list[float]]] | list[list[str]],
) -> None:
    """Not-a-number (NaN) or malformed measures raise instead of becoming labels."""
    with pytest.raises(ValueError, match="measures"):
        classify_designs(np.asarray(measures))


def test_svm_trainer_receives_options_and_iterations_trace_mapping_channels() -> None:
    """The trainer receives both option mappings, and records keep every mapping output."""
    observed_options: list[tuple[object, object]] = []

    def trainer(
        designs: FloatArray,
        labels: BoolArray,
        two_options: Mapping[str, object] | None,
        one_options: Mapping[str, object] | None,
    ) -> BoundaryClassifier:
        """Record both option mappings and return a ``BoundaryClassifier``."""
        observed_options.append((two_options, one_options))
        return BoundaryClassifier(designs.copy(), labels.copy())

    def mapping(designs: FloatArray) -> MappingResult:
        """Return performance x, feasibility 1 - x, and the evaluated designs as metadata."""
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
    assert result.iterations[0].response_metadata == {"designs": [[0.49]]}
    assert_allclose(result.iterations[0].performance, [[0.49]], atol=1e-12)
    assert_allclose(result.iterations[0].physical_feasibility, [[0.51]], atol=1e-12)


def test_svm_options_reject_zero_new_samples_per_iteration() -> None:
    """A zero new-sample count per round raises."""
    with pytest.raises(ValueError, match="number_new_samples"):
        SvmActiveLearningOptions(number_new_samples_per_iteration=0)


def test_svm_records_the_retry_and_the_unified_empty_round_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A round without a novel design logs the retry pool, the stop warning, and its times."""
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.classification")
    result = train_svm_active(
        lambda designs: designs[:, :1],
        UNIT_BOX,
        0.5,
        1.0,
        iterations=1,
        number_initial_evaluations=2,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        # Every initial and pool row is the known design 0.2, so round 1 finds nothing.
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
        rng=np.random.default_rng(4),
    )
    assert result.stop_reason == "no-novel-designs"
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.classification"]
    # Stage times depend on the machine, so only their number form is checked.
    # The skipped evaluation and fitting stages report exactly 0.
    seconds = r"[0-9.e+-]+"
    expected = [
        (logging.INFO, r"Performing initial sampling\.\.\."),
        (
            logging.INFO,
            rf"Initial model fitted: new evaluations 1; evaluation {seconds} s, "
            rf"fitting {seconds} s",
        ),
        (logging.INFO, r"Starting iteration 1\.\.\."),
        (
            logging.INFO,
            # The retry pool has max(2, min(10 * 2, 2_000_000, 67_108_864 // 11)) = 20 rows.
            r"No new unique samples to evaluate in iteration 1\. "
            r"Trying a candidate pool of 20 rows\.\.\.",
        ),
        (logging.WARNING, r"No new points to evaluate found in iteration 1\. Stopping\."),
        (
            logging.INFO,
            rf"Done with iteration 1: new evaluations 0; proposal {seconds} s, "
            r"evaluation 0 s, fitting 0 s",
        ),
        (logging.INFO, r"Completed 0 rounds; no-novel-designs"),
    ]
    assert len(records) == len(expected)
    for record, (level, pattern) in zip(records, expected, strict=True):
        assert record.levelno == level
        assert re.fullmatch(pattern, record.getMessage()), record.getMessage()


def test_completion_log_reports_actual_budget_limited_round(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The completion log reports completed rounds and the budget stop token."""
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.classification")
    result = train_svm_active(
        lambda x: x,
        UNIT_BOX,
        None,
        0.0,
        initial_model=BoundaryClassifier(np.array([[0.25]]), np.array([True])),
        resume_predicate=AT_MOST_ZERO,
        classifier_trainer=fit_boundary_classifier,
        iterations=4,
        candidate_count=2,
        sampling_function=lambda box, count, rng: np.resize(np.array([[0.25], [0.75]]), (count, 1)),
        max_evaluations=1,
    )
    assert result.completed_rounds == 1
    assert result.effective_options.maximum_evaluations == 1
    messages = [record.getMessage() for record in caplog.records]
    assert "Completed 1 rounds; evaluation-budget" in messages


def test_resumed_multioutput_svm_broadcasts_scalar_limits_without_copying_model() -> None:
    """Resuming broadcasts scalar limits, and metrics-only history does not copy the model."""
    fitted = train_svm_classifier(np.array([[0.0], [1.0]]), np.array([True, False]))

    class LiveClassifier:
        """Forward predictions of a fitted classifier and refuse to be copied."""

        design_samples = fitted.design_samples
        labels = fitted.labels

        def predict(self, designs: np.ndarray) -> ClassificationPrediction:
            """Return the prediction of the fitted classifier."""
            return fitted.predict(designs)

        def __deepcopy__(self, memo: dict[int, object]) -> Never:
            """Raise TypeError to simulate live external resources."""
            raise TypeError("live resources")

    result = train_svm_active(
        lambda x: np.column_stack((x[:, 0], x[:, 0] ** 2)),
        UNIT_BOX,
        None,
        0.75,
        initial_model=LiveClassifier(),
        resume_predicate=ClassificationPredicate("performance", -np.inf, [0.75, 0.75]),
        iterations=1,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.linspace(0.2, 0.8, count)[:, None],
        retain_candidates=False,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.METRICS_ONLY),
    )
    assert result.iterations[0].performance.shape[1] == 2
    assert result.iterations[0].model_before_update is None
    assert result.iterations[0].candidate_designs.size == 0


@pytest.mark.parametrize("retry", [False, True])
def test_classifier_query_boundary_precedes_expensive_evaluation(retry: bool) -> None:
    """Standard and retry prediction batches with missing rows raise before evaluation."""

    class MalformedClassifier(BoundaryClassifier):
        """Return a truncated prediction batch for the selected query batch."""

        def predict(self, designs: np.ndarray) -> ClassificationPrediction:
            """Drop one row from the selected query batch."""
            rows = designs.shape[0]
            if not retry or rows > 2:
                rows -= 1
            return ClassificationPrediction(np.ones(rows, dtype=bool), np.zeros(rows))

    with pytest.raises(ValueError, match="classification_batch"):
        train_svm_active(
            forbidden,
            UNIT_BOX,
            None,
            0.0,
            initial_model=MalformedClassifier(np.array([[0.25]]), np.array([True])),
            resume_predicate=AT_MOST_ZERO,
            iterations=1,
            candidate_count=2,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.25),
        )


@pytest.mark.parametrize(
    "predicate",
    [
        None,
        ClassificationPredicate("physical-feasibility", -np.inf, 0.0),
        ClassificationPredicate("performance", -np.inf, 0.1),
        ClassificationPredicate("performance", [-np.inf, -np.inf, -np.inf], 0.0),
    ],
    ids=["missing", "other-measures", "other-limit", "other-width"],
)
def test_resume_requires_the_predicate_of_the_earlier_labels(
    predicate: ClassificationPredicate | None,
) -> None:
    """A resume without the same labeling rule raises before sampling or evaluation."""
    # The current rule is performance <= 0 with one output.
    with pytest.raises(ValueError, match="resume_predicate"):
        train_svm_active(
            forbidden,
            UNIT_BOX,
            [-np.inf, -np.inf],
            0.0,
            initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([True])),
            resume_predicate=predicate,
            classifier_trainer=forbidden,
            sampling_function=forbidden,
        )


def test_resume_accepts_a_matching_predicate_and_returns_the_current_one() -> None:
    """NaN, scalar, and vector limits of the same rule resume and return the normalized rule."""
    result = train_svm_active(
        lambda designs: designs[:, :1],
        UNIT_BOX,
        np.nan,
        0.0,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        resume_predicate=ClassificationPredicate(1, [-np.inf], [0.0]),
        classifier_trainer=fit_boundary_classifier,
        iterations=0,
    )
    assert result.predicate is not None
    # The result holds the normalized rule, ready for the next resume.
    assert result.predicate.matches(AT_MOST_ZERO)
    assert_allclose(result.predicate.lower_limits, [-np.inf])


@pytest.mark.parametrize("iterations", [0, 1])
def test_classifier_resume_accepts_history_outside_narrower_proposal_box(iterations: int) -> None:
    """A narrower proposal box keeps old labels outside it and bounds new evaluations."""
    evaluated: list[np.ndarray] = []

    def measure(designs: np.ndarray) -> np.ndarray:
        """Record new designs and return the signed response x - 0.5."""
        evaluated.extend(designs.copy())
        return designs[:, :1] - 0.5

    # The rows 0 and 1 lie outside the new box; the unchanged limits keep their labels valid.
    result = train_svm_active(
        measure,
        Box([0.25], [0.75]),
        None,
        0.0,
        initial_model=BoundaryClassifier(np.array([[0.0], [1.0]]), np.array([True, False])),
        resume_predicate=AT_MOST_ZERO,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=1,
        sampling_function=lambda box, count, rng: np.array([[0.6]]),
        iterations=iterations,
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
    """New candidates outside a narrower proposal box raise before evaluation."""
    # Old labels stay valid, but new samples must obey the current proposal box.
    with pytest.raises(ValueError, match="out-of-bounds"):
        train_svm_active(
            forbidden,
            Box([0.25], [0.75]),
            None,
            0.0,
            initial_model=BoundaryClassifier(np.array([[0.0], [1.0]]), np.array([True, False])),
            resume_predicate=AT_MOST_ZERO,
            candidate_count=1,
            sampling_function=lambda box, count, rng: np.array([[0.9]]),
            iterations=1,
        )


@pytest.mark.parametrize("initial", [False, True])
def test_repeat_control_preserves_multiple_observations_at_one_coordinate(initial: bool) -> None:
    """Enabled repeats keep two observations and their different labels at one coordinate."""
    result = train_svm_active(
        lambda designs: np.array([[-0.1], [0.1]]),
        UNIT_BOX,
        None,
        0.0,
        initial_model=None if initial else BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        resume_predicate=None if initial else AT_MOST_ZERO,
        classifier_trainer=fit_boundary_classifier,
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        iterations=0 if initial else 1,
        number_initial_evaluations=2,
        candidate_count=2,
        number_new_samples_per_iteration=2,
        allow_repeated_evaluations=True,
    )
    assert result.evaluated_rows == 2
    assert_array_equal(result.labels[-2:], [True, False])
    assert_allclose(result.design_samples[-2:], [[0.5], [0.5]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.5]], atol=1e-12)


def test_duplicate_retry_pool_is_ten_times_the_candidate_count_and_finds_a_novel_design() -> None:
    """A retry draws ten times the candidate count and can find a novel design."""

    def sample(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Offer a novel row only in a pool larger than the standard request."""
        designs = np.full((count, 1), 0.5)
        if count > 2:
            designs[-1] = 0.6
        return designs

    result = train_svm_active(
        lambda designs: designs[:, :1],
        UNIT_BOX,
        None,
        0.0,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([False])),
        resume_predicate=AT_MOST_ZERO,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        sampling_function=sample,
        iterations=1,
    )
    assert result.iterations[0].used_duplicate_retry
    # The pool has max(C, min(10 * C, 2_000_000, floor(67_108_864 / (3 * d + 8)))) rows.
    # C = 2 candidates and d = 1 design variable give 20 rows.
    assert result.iterations[0].candidate_designs.shape == (20, 1)
    assert_allclose(result.iterations[0].evaluated_designs, [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1


def test_svm_duplicate_retry_leaves_known_rows_unevaluated() -> None:
    """A retry that finds only known rows evaluates nothing and stops the run."""
    result = train_svm_active(
        forbidden,
        UNIT_BOX,
        None,
        0.0,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([True])),
        resume_predicate=AT_MOST_ZERO,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=2,
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        iterations=2,
    )
    assert result.evaluated_rows == 0
    assert result.iterations[0].used_duplicate_retry
    assert result.iterations[0].evaluated_designs.shape == (0, 1)
    assert result.stop_reason == "no-novel-designs"
    assert len(result.iterations) == 1


def test_svm_resume_selects_novel_ranked_rows_before_batch_truncation() -> None:
    """Known best-scoring designs are removed before the new-candidate batch is truncated."""
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        """Record physical designs and return their first coordinate as one output."""
        evaluated.append(x.copy())
        return x[:, :1]

    result = train_svm_active(
        measure,
        UNIT_BOX,
        None,
        0.0,
        initial_model=BoundaryClassifier(np.array([[0.5]]), np.array([True])),
        resume_predicate=AT_MOST_ZERO,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=3,
        sampling_function=lambda box, count, rng: np.array([[0.5], [0.6], [0.7]]),
        number_new_samples_per_iteration=2,
        iterations=3,
        max_evaluations=1,
    )
    assert_allclose(evaluated[0], [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1
    assert result.stop_reason == "evaluation-budget"


def test_classifier_limits_must_broadcast_to_the_initial_measure_width() -> None:
    """Limits that do not broadcast to the measure width raise before training."""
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
            rng=np.random.default_rng(4),
        )


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("choice", ["performance", "physical-feasibility"])
def test_svm_physical_truth_preserves_requirement_signals_and_fits_boolean_labels(
    initial: bool, choice: str
) -> None:
    """Signed-infinity signals stay in the records, and the classifier fits Boolean labels."""

    def truth(designs: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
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
        resume_predicate=None if initial else ClassificationPredicate(choice, -np.inf, np.inf),
        classifier_trainer=fit_boundary_classifier,
        initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.5], [0.75]]),
        sampling_function=lambda box, count, rng: np.array([[0.25], [0.5], [0.75]]),
        measure_choice=choice,
        number_initial_evaluations=3,
        candidate_count=3,
        number_new_samples_per_iteration=3,
        iterations=0 if initial else 1,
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
    metadata = evaluation.metadata if initial else evaluation.response_metadata
    assert metadata == {"source": "physical-truth"}


@pytest.mark.parametrize("choice", ["performance", "physical-feasibility"])
def test_unselected_positive_infinity_does_not_change_classifier_labels(choice: str) -> None:
    """Positive infinity in the unselected measures does not change the labels."""

    def truth(designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return finite selected responses and unselected rejection signals."""
        if choice == "performance":
            return np.zeros_like(designs), np.full_like(designs, np.inf)
        return np.full_like(designs, np.inf), np.zeros_like(designs)

    result = train_svm_active(
        truth,
        UNIT_BOX,
        None,
        0.0,
        classifier_trainer=fit_boundary_classifier,
        measure_choice=choice,
        number_initial_evaluations=1,
        initial_sampling_function=lambda box, count, rng: np.array([[0.5]]),
        iterations=0,
    )
    assert_array_equal(result.labels, [True])


@pytest.mark.parametrize("initial", [False, True])
def test_svm_nan_truth_still_fails_before_training(initial: bool) -> None:
    """NaN truth at initialization or update raises instead of becoming a False label."""
    with pytest.raises(ValueError, match="performance"):
        train_svm_active(
            lambda designs: np.full_like(designs, np.nan),
            UNIT_BOX,
            None,
            0.0,
            initial_model=None
            if initial
            else BoundaryClassifier(np.array([[0.1]]), np.array([False])),
            resume_predicate=None if initial else AT_MOST_ZERO,
            classifier_trainer=forbidden,
            number_initial_evaluations=1,
            candidate_count=1,
            initial_sampling_function=lambda box, count, rng: np.array([[0.5]]),
            sampling_function=lambda box, count, rng: np.array([[0.5]]),
            iterations=0 if initial else 1,
        )


@pytest.mark.parametrize("retain_trace", [True, False])
def test_svm_trainer_counts_requested_rounds_also_without_a_trace(retain_trace: bool) -> None:
    """``proposal_rounds`` counts every round that drew a pool, also without a trace."""

    def known_rows(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return the initial designs 0.2 and 0.8 repeated to ``count`` rows."""
        return np.resize(np.array([[0.2], [0.8]]), (count, 1))

    settings: dict[str, object] = {
        "number_initial_evaluations": 2,
        "classifier_trainer": fit_boundary_classifier,
        "candidate_count": 2,
        "initial_sampling_function": known_rows,
        "sampling_function": known_rows,
        "retain_trace": retain_trace,
        "rng": 6,
    }
    mapping = lambda designs: designs[:, :1]  # noqa: E731
    # With repeats, each of two rounds evaluates a design, so both count and complete.
    two_rounds = train_svm_active(
        mapping, UNIT_BOX, 0.5, 1.0, iterations=2, allow_repeated_evaluations=True, **settings
    )
    # Without repeats, round 1 draws only known rows: it counts once, also with its retry
    # pool, but completes nothing.
    empty_round = train_svm_active(mapping, UNIT_BOX, 0.5, 1.0, iterations=2, **settings)
    # The two initial evaluations use the whole budget, so no round starts.
    no_round = train_svm_active(
        mapping, UNIT_BOX, 0.5, 1.0, iterations=2, max_evaluations=2, **settings
    )
    assert (two_rounds.proposal_rounds, two_rounds.completed_rounds) == (2, 2)
    assert (empty_round.proposal_rounds, empty_round.completed_rounds) == (1, 0)
    assert empty_round.stop_reason == "no-novel-designs"
    assert (no_round.proposal_rounds, no_round.completed_rounds) == (0, 0)
    for result in (two_rounds, empty_round, no_round):
        expected_records = result.proposal_rounds if retain_trace else 0
        assert len(result.iterations) == expected_records
