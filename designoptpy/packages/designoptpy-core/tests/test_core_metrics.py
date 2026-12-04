# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check binary confusion matrices and count-based classification metrics."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.metrics import (
    classification_evaluation_metrics,
    classification_metrics,
    confusion_matrix,
)


def test_each_label_combination_belongs_to_one_category() -> None:
    """Each expected/predicted label pair falls in exactly one confusion category."""
    matrix = confusion_matrix([1, 1, 0, 0], [1, 0, 1, 0])
    assert matrix.true_positive_count == 1
    assert matrix.true_negative_count == 1
    assert matrix.false_positive_count == 1
    assert matrix.false_negative_count == 1


def test_balanced_category_counts_give_half_accuracy_and_f1() -> None:
    """Balanced category counts give accuracy and F1 of one half and zero correlation."""
    metrics = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    # Two of four predictions are correct. F1 is 2 / (2 + 1 + 1).
    # Matthews correlation has numerator 1 * 1 - 1 * 1, which is zero.
    assert metrics.accuracy == pytest.approx(0.5, abs=1e-12)
    assert metrics.f1_score == pytest.approx(0.5, abs=1e-12)
    assert metrics.matthews_correlation == pytest.approx(0.0, abs=1e-12)


def test_undefined_ratio_is_nan() -> None:
    """Precision and recall with zero denominators are NaN."""
    # No predicted or expected positives give zero denominators.
    metrics = classification_metrics([0, 0], [0, 0])
    assert np.isnan(metrics.precision)
    assert np.isnan(metrics.recall)


@pytest.mark.parametrize(
    ("expected", "predicted", "token"),
    [([0, 2], [0, 1], "expected"), ([0, 1], [0, 2], "predicted")],
)
def test_nonbinary_labels_are_rejected(
    expected: list[int], predicted: list[int], token: str
) -> None:
    """Nonbinary expected or predicted labels fail with the name of their input."""
    with pytest.raises(ValueError, match=token):
        confusion_matrix(expected, predicted)


def test_confusion_matrix_preserves_label_shape() -> None:
    """Confusion membership arrays keep the shape of the labels."""
    expected = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
    predicted = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
    matrix = confusion_matrix(expected, predicted)
    assert_array_equal(
        matrix.false_positive, [[False, False, True, False], [False, False, False, True]]
    )


def test_confusion_matrix_rejects_mismatched_label_shapes() -> None:
    """Labels with different shapes are rejected instead of broadcast."""
    with pytest.raises(ValueError, match=r"expected.*predicted"):
        confusion_matrix(np.array([[1], [0]]), np.array([[1, 0]]))


def test_independent_confusion_results_compare_classification_values() -> None:
    """Confusion records compare by category values, not by array identity."""
    first = confusion_matrix([1, 0, 1, 0], [1, 1, 0, 0])
    # Numeric and Boolean spellings define the same labels.
    same = confusion_matrix([True, False, True, False], [True, True, False, False])
    different = confusion_matrix([1, 0, 1, 0], [1, 0, 0, 0])
    assert first.true_positive_count == 1
    assert first.false_positive_count == 1
    assert first == same
    assert first != different


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # FP, FN, TP, TN = 2, 1, 3, 4: accuracy 7/10, precision 3/5, recall 3/4,
        # specificity 4/6, F1 2 * 3 / (2 * 3 + 2 + 1), balanced accuracy 17/24, rates 1/3
        # and 1/4, and MCC (3 * 4 - 2 * 1) / sqrt(5 * 4 * 6 * 5) = 10 / sqrt(600).
        (
            (2, 1, 3, 4),
            [0.7, 0.6, 0.75, 2 / 3, 2 / 3, 17 / 24, 1 / 3, 1 / 4, 10 / np.sqrt(600)],
        ),
        ((False, False, True, True), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
    ],
    ids=["numeric", "logical"],
)
def test_evaluation_metrics_accept_nonnegative_scalar_counts(
    counts: tuple[int | bool, int | bool, int | bool, int | bool], expected: list[float]
) -> None:
    """Numeric and Boolean scalar counts give the exact metric formulas."""
    assert_allclose(classification_evaluation_metrics(*counts), expected)


def test_evaluation_metrics_reduce_binary_membership_by_test_column() -> None:
    """Membership arrays reduce to counts per test column, with NaN only in that column."""
    array_metrics = classification_evaluation_metrics(
        [[0, 1], [0, 0]], [[1, 0], [0, 0]], [[0, 0], [1, 1]], [[0, 0], [0, 0]]
    )
    # Column one has FP, FN, TP, TN = 0, 1, 1, 0 and column two 1, 0, 1, 0. Column one has no
    # actual negative, so its specificity, balanced accuracy, and false-positive rate are 0/0.
    # Each column has a zero MCC marginal sum (TN + FP in column one, TN + FN in column two).
    expected = (
        [0.5, 0.5],
        [1.0, 0.5],
        [0.5, 1.0],
        [np.nan, 0.0],
        [2 / 3, 2 / 3],
        [np.nan, 0.5],
        [np.nan, 1.0],
        [0.5, 0.0],
        [np.nan, np.nan],
    )
    for actual, wanted in zip(array_metrics, expected, strict=True):
        assert_allclose(actual, wanted, equal_nan=True)


@pytest.mark.parametrize("count", [1.0, 1e6])
def test_equal_counts_give_half_at_any_count_scale(count: float) -> None:
    """Equal counts give ratios of one half at any count scale."""
    actual = classification_evaluation_metrics(count, count, count, count)
    # Equal counts give the ratio 1/2 and an MCC of exactly zero (chance-level prediction).
    assert_allclose(actual, [0.5] * 8 + [0.0], rtol=1e-15, atol=0.0)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # With fp = fn = 0 the MCC is 1. Division of each count by the total would
        # underflow tp = 1e-308 to zero and give 0/0.
        ((0.0, 0.0, 1e-308, 4.4942328371557893e307), 1.0),
        # A false positive of 1e-300 changes the MCC by less than one unit in the last place.
        ((1e-300, 0.0, 1.0, 1.0), 1.0),
        ((1.0, 1.0, 1.0, 1.0), 0.0),
        ((2.0, 1.0, 3.0, 4.0), 10 / np.sqrt(600)),
        # Without positives, the marginal sum tp + fp is zero, so the MCC is NaN.
        ((0.0, 0.0, 0.0, 5.0), np.nan),
        ((1e200, 1e200, 1e200, 1e200), 0.0),
    ],
    ids=["tiny-beside-huge", "tiny-false-positive", "equal", "mixed", "no-positive", "huge"],
)
def test_matthews_correlation_keeps_a_tiny_count_beside_a_huge_count(
    counts: tuple[float, float, float, float], expected: float
) -> None:
    """The Matthews correlation coefficient keeps a tiny count beside a huge count."""
    actual = classification_evaluation_metrics(*counts)[8]
    assert_allclose(actual, expected, rtol=1e-14, atol=0.0, equal_nan=True)


def test_evaluation_metrics_zero_denominators_are_nan() -> None:
    """All-zero counts give NaN for every metric."""
    assert np.all(np.isnan(classification_evaluation_metrics(0.0, 0.0, 0.0, 0.0)))


def test_count_sums_outside_the_numeric_domain_raise() -> None:
    """A count sum outside the float64 range raises instead of returning an accuracy."""
    with pytest.raises(ValueError, match="accuracy"):
        # The accuracy denominator 1e308 + 1e308 + 2 exceeds the float64 range.
        classification_evaluation_metrics(1e308, 1e308, 1.0, 1.0)


def test_evaluation_metrics_reject_mixed_scalar_and_membership_inputs() -> None:
    """Count mode rejects scalar totals mixed with membership arrays."""
    with pytest.raises(ValueError, match="scalar counts"):
        classification_evaluation_metrics(0, [[0], [0]], [[1], [0]], [[0], [1]])
