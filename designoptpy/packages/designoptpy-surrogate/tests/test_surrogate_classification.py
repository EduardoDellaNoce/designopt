# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test support-vector machine (SVM) classification and classifier active learning.

Classifier labels state whether physical responses satisfy their response limits.
A controlled classifier with its decision boundary at x = 0.5 isolates candidate ranking
from classifier fitting. Controlled samplers propose known, novel, and repeated designs,
and the in-run ledger excludes past observations without inventing their responses.
"""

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
    """Predict the signed score x - 0.5 and retain the supplied training observations.

    Absolute score ranks candidates by their distance from the boundary.
    """

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return one classification and finite score for each query row.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        ClassificationPrediction
            Boolean labels and signed decision scores, with one entry per query row.
        """
        scores = designs[:, 0] - 0.5
        return ClassificationPrediction(scores >= 0, scores)


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_class_options: Mapping[str, object] | None,
    one_class_options: Mapping[str, object] | None,
) -> BoundaryClassifier:
    """Retain actual observation rows as the classifier's fitted data.

    Parameters
    ----------
    designs : FloatArray
        Design coordinates with one row per sample and one column per coordinate.
    labels : BoolArray
        Boolean observation labels aligned with the design rows.
    two_class_options : Mapping[str, object] | None
        Optional two-class classifier settings accepted by the trainer protocol.
    one_class_options : Mapping[str, object] | None
        Optional one-class classifier settings accepted by the trainer protocol.

    Returns
    -------
    BoundaryClassifier
        Controlled classifier retaining copies of the supplied designs and Boolean labels.
    """
    return BoundaryClassifier(designs.copy(), labels.copy())


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if physical evaluation or fitting runs after a required rejection.

    Parameters
    ----------
    *args : object
        Positional collaborator arguments accepted by the deliberate rejection sentinel.
    **kwargs : object
        Keyword collaborator arguments accepted by the deliberate rejection sentinel.

    Returns
    -------
    Never
        Does not return. Raises AssertionError when invoked.

    Raises
    ------
    AssertionError
        The deliberate failure occurs whenever this callback is invoked.
    """
    raise AssertionError("unexpected collaborator work")


def test_optional_svm_training_handles_two_and_one_class_data() -> None:
    """Two-class labels and one-class inlier/outlier decisions retain their meaning.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The one-class estimator works on standardized designs, so its ``gamma`` acts in units of the
    sample standard deviation. The five one-class rows have the sample variance 5/32, so ``gamma =
    5/32`` is the kernel ``exp(-(u - v)**2)`` in the original units. That kernel is wide enough that
    the middle row lies clearly inside the fitted region. With ``gamma = 1``, the kernel scale is
    about 2.5 times smaller. The middle row then becomes a support vector. Its score lies within
    the solver tolerance of the boundary.

    Regression: Prevent two-class and one-class support-vector fits from reversing their Boolean
    label meaning.
    """
    designs = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    labels = np.array([False, False, True, True])
    two_class = train_svm_classifier(
        designs, labels, two_class_options={"C": 10.0}, hyperparameter_trials=None
    )
    assert_array_equal(two_class.predict(designs).labels, labels)
    assert two_class.box_constraint == 10.0
    one_class = train_svm_classifier(
        np.array([[-2.0], [-1.75], [-1.5], [-1.25], [-1.0]]),
        np.zeros(5, dtype=bool),
        one_class_options={"nu": 0.1, "gamma": 5.0 / 32.0},
    )
    assert one_class.is_one_class
    one_prediction = one_class.predict(np.array([[-1.5], [10.0]]))
    assert_array_equal(one_prediction.labels, [False, True])
    assert one_prediction.boundary_distance[0] > 0.0
    assert one_prediction.boundary_distance[1] < 0.0


def test_imbalanced_labels_use_class_prior_standardization_and_keep_the_rare_class() -> None:
    """Three False rows at 0, 1, 2 and one True row at 10 get equal class weight.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The uniform class prior gives the weights 1/6, 1/6, 1/6, and 1/2. The weighted mean is (0 + 1 +
    2) / 6 + 10 / 2 = 5.5, not the plain mean 3.25. The weighted squared deviations sum to 20.58333;
    divided by 1 - sum(w**2) = 2/3 they give the variance 30.875. One True row
    is too few for stratified folds, so the fixed C = 1 and kernel scale sqrt(1) = 1 apply. A
    tenfold weight on the third False row moves the center within its class only: the False weights
    become 1/12, 1/12, and 10/12 of 1/2.

    Regression: Prevent imbalanced labels from losing the rare class through unweighted
    standardization or priors.
    """
    designs = np.array([[0.0], [1.0], [2.0], [10.0]])
    labels = np.array([False, False, False, True])
    classifier = train_svm_classifier(designs, labels)
    assert classifier.center is not None and classifier.scale is not None
    assert_allclose(classifier.center, [5.5], rtol=1e-12)
    assert_allclose(classifier.scale, [np.sqrt(30.875)], rtol=1e-12)
    assert (classifier.box_constraint, classifier.kernel_scale) == (1.0, 1.0)
    assert classifier.search_score is None
    assert_array_equal(classifier.predict([[0.0], [10.0]]).labels, [False, True])
    weighted = train_svm_classifier(designs, labels, sample_weight=np.array([1.0, 1.0, 10.0, 1.0]))
    assert weighted.center is not None
    assert_allclose(weighted.center, [(2.0 * 10.0 / 12.0 + 1.0 / 12.0) / 2.0 + 5.0], rtol=1e-12)


def test_constant_coordinate_is_centered_and_counts_in_the_kernel_scale() -> None:
    """A design column without spread keeps scale 1, and d = 2 gives kernel scale sqrt(2).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The balanced labels give equal weights 1/4. The first column has mean 1.5 and the variance 1.25
    / 0.75 = 5/3. The constant second column is only centered. Counting it in the number of
    columns d gives the kernel scale sqrt(d) and gamma = 1 / d = 1/2.

    Regression: Prevent constant coordinates from receiving zero scale or disappearing from
    kernel dimensionality.
    """
    designs = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    labels = np.array([False, False, True, True])
    classifier = train_svm_classifier(designs, labels, hyperparameter_trials=None)
    assert classifier.center is not None and classifier.scale is not None
    assert_allclose(classifier.center, [1.5, 5.0], rtol=1e-12)
    assert_allclose(classifier.scale, [np.sqrt(5.0 / 3.0), 1.0], rtol=1e-12)
    assert classifier.kernel_scale == pytest.approx(np.sqrt(2.0))
    assert_array_equal(classifier.predict([[0.0, 5.0], [3.0, 5.0]]).labels, [False, True])


def test_constant_coordinate_keeps_unit_scale_under_imbalanced_class_weights() -> None:
    """An exactly constant coordinate gets center 7 and scale 1 with six False rows and one True.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The class-prior weights are 1/12 for each False row and 1/2 for the True row. Their weighted sum
    of the constant 7 can round to 6.999999999999999. Dividing by that rounding residual would give
    a scale near 1e-15, so the query change 7 -> 7.1 would move about 1e14 standardized units and
    flip the label. The constant-coordinate rule keeps the label True at both queries next to the
    True row.

    Regression: Prevent roundoff in class-weighted constant coordinates from creating tiny scales
    and false label changes.
    """
    designs = np.column_stack((np.arange(7.0), np.full(7, 7.0)))
    labels = np.arange(7) == 6
    classifier = train_svm_classifier(designs, labels, hyperparameter_trials=None)
    assert classifier.center is not None and classifier.scale is not None
    assert classifier.center[1] == 7.0
    assert classifier.scale[1] == 1.0
    assert_array_equal(classifier.predict([[6.0, 7.0], [6.0, 7.1]]).labels, [True, True])


def test_svm_search_selects_reproducible_hyperparameters_in_the_search_range() -> None:
    """The default 50-trial search repeats its choice and stays in [1e-3, 1e3].

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two rows per class give min(5, 4) = 4 stratified folds. The fixed default seed repeats the
    trials and the fold shuffle, so two default fits select the same box constraint and kernel
    scale.

    Regression: Prevent default support-vector searches from losing reproducibility or leaving
    documented parameter ranges.
    """
    designs = np.array([[0.0], [0.1], [0.9], [1.0]])
    labels = np.array([False, False, True, True])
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
    """Three search threads select the pair and the score of the serial search.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Parallel trials changed the selected pair through their schedule, or
    accepted a shared random state whose draws would depend on that schedule.

    The two overlapping label groups make the trial scores differ, so the first maximum
    decides the selection. Every random draw of the search occurs before the trials.
    """
    designs = np.linspace(0.0, 1.0, 24)[:, None]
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
        train_svm_classifier(designs, labels, search_workers=2)


@pytest.mark.parametrize(
    "labels,trials",
    [([False, False, True, True], None), ([False, False, False, True], 2)],
    ids=["search-off", "minority-too-small"],
)
def test_svm_search_workers_have_no_effect_without_a_search(
    labels: list[bool], trials: int | None
) -> None:
    """Two workers without a random_state give the serial fixed fit when no search runs.

    Parameters
    ----------
    labels : list[bool]
        Case value: balanced labels, or labels whose smaller class has one row.
    trials : int | None
        Case value: ``None`` switches the search off; ``2`` requests a search that the
        one-row minority class prevents.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The integer-seed requirement of thread workers also rejected fits that run
    no search, although the option has no effect there.
    """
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
    """With interval 2, the first and third two-class fits search; the second reuses.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The periodic trainer searched at a reuse fit, reported a search score
    without a search, or counted a one-class fit toward the interval.

    The one-class fit comes first and does not count. A reused fit has the box constraint
    of the preceding search and no search score.
    """
    trainer = PeriodicSearchSvmTrainer(search_interval=2, hyperparameter_trials=4)
    designs = np.array([[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]])
    labels = np.array([False, False, False, True, True, True])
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
    """A zero observation weight removes a row from the fits and from the search score.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Five False rows at 0, ..., 4 and ten True rows at 10, ..., 19 are separable. One more True row
    at 2.5 lies among the False rows, so a classifier trained without it predicts False there.
    Unweighted, that row lowers the pooled True recall, so no trial reaches the balanced accuracy 1.
    With weight zero, the row counts neither in the fold fits nor in the weighted pooled balanced
    accuracy, so the best trial scores 1.

    Regression: Prevent zero-weight observations from lowering the pooled hyperparameter-search
    score.
    """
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
    """2+2 and 3+3 rows give min(5, n) nonempty folds with both labels in every training part.

    Parameters
    ----------
    per_label : int
        Case value: ``2``, ``3``.
    fold_count : int
        Case value: ``4``, ``5``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rows of each label are shuffled. The label groups follow each other, and one continuous
    modulo-K sequence deals them to the folds. Three rows per label with five folds is a
    partition that scikit-learn StratifiedKFold rejects. The search then still runs and records
    its score.

    Regression: Prevent small class groups from using incompatible stratified folds or losing
    valid training labels.
    """
    labels = np.repeat([False, True], per_label)
    folds = _stratified_folds(labels, np.random.default_rng(0))
    assert sorted(set(folds.tolist())) == list(range(fold_count))
    for fold in range(fold_count):
        training = labels[folds != fold]
        assert np.any(training) and not np.all(training)
    designs = np.linspace(0.0, 1.0, 2 * per_label)[:, None]
    classifier = train_svm_classifier(designs, labels)
    assert classifier.search_score is not None and 0.0 <= classifier.search_score <= 1.0


def _overlapping_labels() -> tuple[FloatArray, BoolArray]:
    """Return 20 random 2-D designs with 8 False and 12 True labels in random order.

    Returns
    -------
    tuple[FloatArray, BoolArray]
        Designs of shape ``(20, 2)`` and labels that do not depend on the designs, so the
        labels overlap and the trial scores differ.
    """
    generator = np.random.default_rng(11)
    designs = generator.uniform(size=(20, 2))
    return designs, generator.permutation(np.arange(20) >= 8)


def test_svm_explicit_five_fold_validation_matches_the_default_search() -> None:
    """None and the explicit five-fold records select the same pair with the same score.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The default validation is five static stratified folds. The explicit records draw the
    same partition from the same generator, so the search repeats exactly.

    Regression: Prevent the validation option from changing the default search.
    """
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
    """A holdout validates ``min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)`` rows per label.

    Parameters
    ----------
    fraction : float
        Holdout fraction of the case.
    false_rows, true_rows : int
        Rows of each label.
    false_validated, true_validated : int
        Expected validation rows of each label.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    For example, ``0.2 * 2 + 0.5`` rounds down to zero and the lower bound gives one row,
    and ``0.9 * 2 + 0.5`` rounds down to two and the upper bound ``n_k - 1`` gives one row.
    The bounds keep both labels in the training part and in the validation part.

    Regression: Prevent another holdout rounding than the documented rule, which
    DesignOptRs shares.
    """
    target = np.repeat([False, True], [false_rows, true_rows])
    validated = _stratified_holdout(target, fraction, np.random.default_rng(0))
    assert np.count_nonzero(validated & ~target) == false_validated
    assert np.count_nonzero(validated & target) == true_validated


def test_svm_holdout_search_scores_only_the_validation_rows() -> None:
    """A holdout score is a balanced accuracy over 2 False and 3 True validation rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``fraction=0.25`` with 8 False and 12 True rows validates 2 False and 3 True rows.
    The score ``0.5 * (a / 2 + b / 3)`` with ``a`` and ``b`` correct rows is then a
    multiple of 1/12. A score over all 20 rows would be ``0.5 * (a / 8 + b / 12)``, which
    is in general not a multiple of 1/12.

    Regression: Prevent the holdout score from using training rows or another split.
    """
    designs, labels = _overlapping_labels()
    model = train_svm_classifier(
        designs,
        labels,
        hyperparameter_trials=5,
        search_validation=SvmHoldoutValidation(0.25),
    )
    assert model.search_score is not None
    scaled = 12.0 * model.search_score
    assert abs(scaled - round(scaled)) < 1e-12


def test_svm_repartition_with_one_trial_draws_the_static_partition() -> None:
    """One repartitioned trial equals the static search, and a seed repeats repartitions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The search draws the trial values first and then one partition per trial. With one
    trial, both choices draw the same single partition from the same generator state.
    With three trials, the same seed draws the same three partitions again.

    Regression: Prevent a change of the documented draw order, or a repartitioned search
    that does not repeat with its seed.
    """
    designs, labels = _overlapping_labels()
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
    """Run a two-trial search on four rows with a caller validation value.

    Parameters
    ----------
    validation : object
        Value passed as ``search_validation``.

    Returns
    -------
    SklearnSvmClassifier
        The fitted classifier; the invalid cases raise before.
    """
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
        (
            lambda: _search_with(SvmPartitionValidation(np.array([0, 0, 1, 1]))),
            ValueError,
            "both labels in every training part",
        ),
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
    """Invalid validation records and supplied partitions raise before any SVC fit.

    Parameters
    ----------
    make_invalid : Callable[[], object]
        Builds the invalid record or runs the search with it.
    error : type[Exception]
        Expected exception type.
    message : str
        Pattern of the expected message.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The records check their fields at construction. The search checks a supplied
    partition against the four training rows before the first fit. With the labels
    ``F, F, T, T``, the folds ``[0, 0, 1, 1]`` leave only True rows in the training part
    of fold 0. The periodic trainer refits on more rows after every round, so it rejects
    a supplied partition when it is built, before any evaluation. An unsigned fold number
    above the ``int64`` maximum would wrap to a negative value in the stored ``int64``
    copy, so the record rejects it.

    Regression: Prevent an invalid partition from reaching the fits, an unsigned fold
    number from being stored as a negative value, or the active route from accepting a
    partition that fails after expensive evaluations.
    """
    with pytest.raises(error, match=message):
        make_invalid()


def test_periodic_search_trainer_forwards_the_search_validation() -> None:
    """The periodic trainer with a holdout selects the pair of the holdout search.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With ``search_interval=1``, every two-class fit searches. The trainer and the direct
    call use the same seed, trials, and holdout, so they select the same pair. For these
    labels, the holdout pair differs from the five-fold pair, so the comparison shows that
    the trainer used the holdout.

    Regression: Prevent the active route from ignoring the search validation.
    """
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
    assert pair != (five_fold.box_constraint, five_fold.kernel_scale, five_fold.search_score)


def test_fitted_svm_returns_no_labels_for_an_empty_query() -> None:
    """A valid empty query gives an empty label vector.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a fitted classifier from returning labels for an empty query.
    """
    classifier = train_svm_classifier([[0.0], [1.0]], [False, True])
    assert classifier.predict(np.empty((0, 1))).labels.shape == (0,)


@dataclass
class ScriptedEstimator:
    """Return fixed decision scores and fixed estimator labels for any query."""

    scores: FloatArray
    labels: FloatArray

    def decision_function(self, samples: FloatArray) -> FloatArray:
        """Return the fixed scores.

        Parameters
        ----------
        samples : FloatArray
            Standardized query designs; ignored.

        Returns
        -------
        FloatArray
            ``scores``.
        """
        return self.scores

    def predict(self, samples: FloatArray) -> FloatArray:
        """Return the fixed labels.

        Parameters
        ----------
        samples : FloatArray
            Standardized query designs; ignored.

        Returns
        -------
        FloatArray
            ``labels``.
        """
        return self.labels


def test_two_class_svm_reports_misaligned_scores_with_the_alignment_message() -> None:
    """Two scores for one query raise the label-alignment error from both query methods.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The score-only refactor checked the score count before the labels, so
    ``predict`` reported ``"classification_batch must match query rows"`` instead of its
    earlier alignment message.

    The estimator gives one valid label per query, so the label and score counts differ.
    """
    estimator = ScriptedEstimator(np.ones(2), np.ones(1))
    classifier = SklearnSvmClassifier(estimator, np.array([[0.0], [1.0]]), np.array([False, True]))
    for query_method in (classifier.predict, classifier.decision_function):
        with pytest.raises(ValueError, match="labels and distances must be finite and aligned"):
            query_method(np.array([[0.5]]))


def test_svm_decision_function_does_not_read_the_estimator_labels() -> None:
    """Invalid estimator labels make ``predict`` fail but leave the scores available.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: ``decision_function`` again called the estimator ``predict`` and validated
    labels that a score does not use, or ``predict`` stopped validating them.

    The estimator returns the label 7, which is not binary, and the finite score 0.25.
    """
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
    """Unknown labels cannot silently become true-class observations.

    Parameters
    ----------
    labels : list[int | float] | list[int]
        Case value: ``[0, np.nan, 1]``, ``[-1, 1, 1]``, ``[0, 2, 1]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent missing or nonbinary training labels from becoming true observations.
    """
    with pytest.raises(ValueError, match="labels"):
        train_svm_classifier(np.array([[0.0], [0.5], [1.0]]), np.asarray(labels))


def test_classification_batch_validation_rejects_misaligned_rows() -> None:
    """One classification for two queries is rejected.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent misaligned classifier result rows from passing the consumer boundary.
    """
    with pytest.raises(ValueError, match="classification_batch"):
        validate_classification_batch(ClassificationPrediction([True], [0.0]), 2)


def test_classifier_truth_keeps_negative_infinity_neutral_for_upper_only_bounds() -> None:
    """A negative-infinity response satisfies an upper-only requirement.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Adding a finite lower bound rejects that response through the inclusive lower comparison.

    Regression: Prevent negative-infinity truth from losing neutral upper-only requirement
    semantics.
    """
    measures = np.array([[-np.inf], [0.2], [1.2]])
    assert_array_equal(classify_designs(measures, -np.inf, 1.0), [True, True, False])
    assert_array_equal(classify_designs(measures, 0.0, 1.0), [False, True, False])


@pytest.mark.parametrize("bound", [-np.inf, np.nan])
def test_classifier_truth_rejects_positive_infinity_when_bounds_are_disabled(bound: float) -> None:
    """A physical rejection signal never becomes a true label through disabled bounds.

    Parameters
    ----------
    bound : float
        Case value: ``-np.inf``, ``np.nan``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent positive-infinity rejection signals from passing when response bounds are
    disabled.
    """
    upper = np.inf if bound == -np.inf else np.nan
    labels = classify_designs(np.array([[-np.inf], [0.0], [np.inf]]), bound, upper)
    assert_array_equal(labels, [True, True, False])


@pytest.mark.parametrize("measures", [[[np.nan]], [[[0.0]]], [["invalid"]]])
def test_classifier_truth_rejects_nan_or_malformed_measure_arrays(
    measures: list[list[float]] | list[list[list[float]]] | list[list[str]],
) -> None:
    """Signed-infinity support does not accept missing or malformed physical truth.

    Parameters
    ----------
    measures : list[list[float]] | list[list[list[float]]] | list[list[str]]
        Case value: ``[[np.nan]]``, ``[[[0.0]]]``, ``[['invalid']]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent not a number (NaN) or malformed physical measures from becoming
    classification labels.
    """
    with pytest.raises(ValueError, match="measures"):
        classify_designs(np.asarray(measures))


def test_svm_trainer_receives_options_and_iterations_trace_mapping_channels() -> None:
    """The injected trainer receives both option mappings; records keep every mapping output.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent classifier options or iteration mapping measures from being dropped.
    """
    observed_options: list[tuple[object, object]] = []

    def trainer(
        designs: FloatArray,
        labels: BoolArray,
        two_options: Mapping[str, object] | None,
        one_options: Mapping[str, object] | None,
    ) -> BoundaryClassifier:
        """Record both classifier option mappings and copy the observed designs and labels.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        labels : BoolArray
            Boolean observation labels aligned with the design rows.
        two_options : Mapping[str, object] | None
            Optional two-class classifier settings accepted by the trainer protocol.
        one_options : Mapping[str, object] | None
            Optional one-class classifier settings accepted by the trainer protocol.

        Returns
        -------
        BoundaryClassifier
            Controlled classifier retaining copies of the supplied designs and Boolean labels.
        """
        observed_options.append((two_options, one_options))
        return BoundaryClassifier(designs.copy(), labels.copy())

    def mapping(designs: FloatArray) -> MappingResult:
        """Return performance x, feasibility 1 - x, and the evaluated coordinate metadata.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Performance x, feasibility 1 - x, and the evaluated coordinate metadata.
        """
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
    """Each classifier round must request at least one new design.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent classifier rounds from accepting a zero new-sample request.
    """
    with pytest.raises(ValueError, match="number_new_samples"):
        SvmActiveLearningOptions(number_new_samples_per_iteration=0)


def test_svm_records_the_retry_and_the_unified_empty_round_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A round without a novel design records the retry pool, the stop warning, and its times.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Pytest fixture that captures emitted logging records and restores its logging changes.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both initial rows are the design 0.2, so the run evaluates one distinct initial design.
    Every candidate of the first pool and of the retry pool is the known design 0.2, so round 1
    finds nothing, evaluates nothing, and stops the run. The retry pool holds
    ``max(2, min(10 * 2, 2_000_000, 67_108_864 // (3 * 1 + 8))) = 20`` rows. A measured stage
    time depends on the machine, so the pattern ``seconds`` checks only its number form. The
    skipped evaluation and fitting stages report exactly 0.

    Regression: Prevent lost retry progress, a stop warning whose text differs from the other
    learners, or a lost round summary for an empty round.
    """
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
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
        sampling_function=lambda box, count, rng: np.full((count, 1), 0.2),
        rng=np.random.default_rng(4),
    )
    assert result.stop_reason == "no-novel-designs"
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.classification"]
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
    """Completion evidence includes an actual round count and stable stop token.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Pytest fixture that captures emitted logging records and restores its logging changes.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent budget-limited completion logs from reporting requested rather than
    completed rounds.
    """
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
    assert any("evaluation-budget" in message and "1" in message for message in messages)


def test_resumed_multioutput_svm_broadcasts_scalar_limits_without_copying_model() -> None:
    """Resuming accepts the same scalar limits; metrics-only history need not copy a model.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent scalar multioutput limits or metrics-only history from forcing a resumed
    model copy.
    """
    fitted = train_svm_classifier(np.array([[0.0], [1.0]]), np.array([True, False]))

    class LiveClassifier:
        """Forward fitted classifier predictions but reject copying to model live external
        resources.
        """

        design_samples = fitted.design_samples
        labels = fitted.labels

        def predict(self, designs: np.ndarray) -> ClassificationPrediction:
            """Delegate prediction to the previously fitted classifier without copying its live
            state.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            ClassificationPrediction
                ``fitted.predict(designs)``.
            """
            return fitted.predict(designs)

        def __deepcopy__(self, memo: dict[int, object]) -> Never:
            """Raise TypeError when a workflow attempts to copy the simulated live classifier.

            Parameters
            ----------
            memo : dict[int, object]
                Deep-copy identity table; the deliberate copy-failure fixture does not inspect it.

            Returns
            -------
            Never
                Does not return. Raises TypeError when invoked.

            Raises
            ------
            TypeError
                The deliberate failure occurs whenever this callback is invoked.
            """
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
    """Both standard and retry prediction batches reject missing result rows.

    Parameters
    ----------
    retry : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed standard or retry prediction batches from reaching physical
    evaluation.
    """

    class MalformedClassifier(BoundaryClassifier):
        """Return a truncated prediction batch until the controlled small-batch retry is
        permitted.
        """

        def predict(self, designs: np.ndarray) -> ClassificationPrediction:
            """Violate the selected query batch while keeping the other valid.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            ClassificationPrediction
                Boolean labels and signed decision scores, with one entry per query row.
            """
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
    """A resumed run without the same labeling rule fails before sampling or evaluation.

    Parameters
    ----------
    predicate : ClassificationPredicate | None
        Earlier labeling rule: missing, changed-measures, changed-limit, or incompatible-width
        cases.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The current rule is "performance <= 0" with one output. A missing predicate, different measures,
    another limit, or limits that cannot broadcast to a common width fail.

    Regression: Prevent resumed classifiers from combining labels produced by different
    feasibility predicates.
    """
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
    """not a number (NaN) means no limit, and a scalar limit equals a vector of the same values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The result predicate holds the normalized rule, ready for the next resume.

    Regression: Prevent equivalent scalar, vector, and disabled limits from rejecting a valid
    classifier resume.
    """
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
    assert result.predicate.matches(AT_MOST_ZERO)
    assert_allclose(result.predicate.lower_limits, [-np.inf])


@pytest.mark.parametrize("iterations", [0, 1])
def test_classifier_resume_accepts_history_outside_narrower_proposal_box(iterations: int) -> None:
    """Retain old labels while a narrow proposal box bounds new physical observations.

    Parameters
    ----------
    iterations : int
        Case value: ``0``, ``1``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Proposal bounds preserve the response limits that define historical labels. The ledger starts
    from the retained training rows 0 and 1, outside the new box. Zero iterations check passive
    resume. One iteration checks new bounded evaluation.

    Regression: Prevent narrower proposal bounds from discarding valid historical classifier
    observations.
    """
    evaluated: list[np.ndarray] = []

    def measure(designs: np.ndarray) -> np.ndarray:
        """Record new designs and return an analytic signed response.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        np.ndarray
            ``designs[:, :1] - 0.5``.
        """
        evaluated.extend(designs.copy())
        return designs[:, :1] - 0.5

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
    """Reject exterior new designs before they can provide labels.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Broad-domain labels stay valid because the feasibility rule is unchanged. The sampler must still
    obey the current proposal box.

    Regression: Prevent retained broad history from permitting new exterior classifier
    observations.
    """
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
    """Enabled repeats retain both same-coordinate observations and their different labels.

    Parameters
    ----------
    initial : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent repeat-enabled learning from collapsing distinct noisy labels at one
    coordinate.
    """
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
    """A retry draws ten times the candidate count and can recover a novel design.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With C candidates per round and d design variables, the retry pool has
    max(C, min(10 * C, 2_000_000, floor(67_108_864 / (3 * d + 8)))) rows. C = 2 and
    d = 1 give 20 rows.

    Regression: Prevent duplicate retry from using an undersized pool or missing an available
    novel design.
    """

    def sample(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Offer a novel row only in a pool larger than the standard request.

        Parameters
        ----------
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        np.ndarray
            ``designs``.
        """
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
    assert result.iterations[0].candidate_designs.shape == (20, 1)
    assert_allclose(result.iterations[0].evaluated_designs, [[0.6]], atol=1e-12)
    assert result.evaluated_rows == 1


def test_svm_duplicate_retry_leaves_known_rows_unevaluated() -> None:
    """A duplicate retry that finds only known rows evaluates no design and stops the run.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an exhausted duplicate retry from evaluating known rows or continuing
    learning.
    """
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
    """Known best-scoring designs are removed before truncating the new-candidate batch.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent batch truncation from discarding novel candidates behind known best-scoring
    rows.
    """
    evaluated: list[np.ndarray] = []

    def measure(x: np.ndarray) -> np.ndarray:
        """Record physical designs and return their first coordinate as one output.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.

        Returns
        -------
        np.ndarray
            ``x[:, :1]``.
        """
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
    """Three limit pairs cannot label a two-output response, so no classifier is trained.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent incompatible limit widths from reaching classifier training.
    """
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
    """Initialization and later observations classify selected signals and retain both groups.

    Parameters
    ----------
    initial : bool
        Case value: ``False``, ``True``.
    choice : str
        Case value: ``'performance'``, ``'physical-feasibility'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent signed-infinity physical signals from being lost or fitted as numeric
    responses instead of Boolean labels.
    """

    def truth(designs: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
        """Return one inactive, one finite, and one rejected selected response.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, dict[str, str]]
            ``(other, signals, {'source': 'physical-truth'})``, using the controlled values
            described above.
        """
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
    """Only selected response requirements determine the classifier's physical-truth labels.

    Parameters
    ----------
    choice : str
        Case value: ``'performance'``, ``'physical-feasibility'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent unselected positive-infinity measures from changing the classifier's labels.
    """

    def truth(designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return finite selected responses and unselected rejection signals.

        Parameters
        ----------
        designs : np.ndarray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(np.full_like(designs, np.inf), np.zeros_like(designs))``, using the controlled values
            described above.
        """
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
    """Initialization and update fitting reject not a number (NaN) instead of inventing a false
    label.

    Parameters
    ----------
    initial : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent NaN initialization or update truth from reaching classifier fitting.
    """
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
    """``proposal_rounds`` counts every round that drew a pool, with or without a trace.

    Parameters
    ----------
    retain_trace : bool
        Whether the round records are kept.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The initial designs are ``0.2`` and ``0.8``. With repeated evaluations allowed, each of
    two rounds evaluates a design, so both count and both complete. When the pool and the
    retry pool hold only the initial designs, round 1 has no novel design: it drew its pools,
    so it counts once (the retry pool adds no round), but it completes nothing and stops the
    run. With ``max_evaluations=2`` the initial evaluations use the budget, so no round starts.

    Regression: the counter skips the empty round, counts the retry pool as a round, counts a
    budget-prevented round, or depends on trace retention.
    """

    def known_rows(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return the initial designs ``0.2`` and ``0.8`` repeated to ``count`` rows.

        Parameters
        ----------
        box : Box
            Design bounds; unused.
        count : int
            Requested number of rows.
        rng : numpy.random.Generator
            Random generator; unused.

        Returns
        -------
        FloatArray
            ``count`` rows that alternate between ``0.2`` and ``0.8``.
        """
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
    two_rounds = train_svm_active(
        mapping, UNIT_BOX, 0.5, 1.0, iterations=2, allow_repeated_evaluations=True, **settings
    )
    empty_round = train_svm_active(mapping, UNIT_BOX, 0.5, 1.0, iterations=2, **settings)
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
