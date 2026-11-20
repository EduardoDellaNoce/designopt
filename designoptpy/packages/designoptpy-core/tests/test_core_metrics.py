# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check binary confusion matrices and count-based classification metrics.

Literal labels and counts give hand-computed category memberships and ratios. An undefined
ratio, with a zero denominator, is NaN.
"""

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
    """Check each label combination belongs to one category.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The four expected/predicted Boolean pairs each occur once, so each category count must equal
    one.

    Regression: Confusion categories must not swap false positives and false negatives.
    """
    matrix = confusion_matrix([1, 1, 0, 0], [1, 0, 1, 0])
    assert matrix.true_positive_count == 1
    assert matrix.true_negative_count == 1
    assert matrix.false_positive_count == 1
    assert matrix.false_negative_count == 1


def test_balanced_category_counts_give_half_accuracy_and_f1() -> None:
    """Check balanced category counts give half accuracy and F1.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two correct predictions out of four give accuracy 1/2. F1 is 2/(2+1+1), and the correlation
    numerator is zero.

    Regression: Balanced counts must retain the hand-calculated accuracy, F1, and correlation.
    """
    metrics = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    # Two of four predictions are correct. F1 is 2 / (2 + 1 + 1).
    # Matthews correlation has numerator 1 * 1 - 1 * 1, which is zero.
    assert metrics.accuracy == pytest.approx(0.5, abs=1e-12)
    assert metrics.f1_score == pytest.approx(0.5, abs=1e-12)
    assert metrics.matthews_correlation == pytest.approx(0.0, abs=1e-12)


def test_undefined_ratio_is_nan() -> None:
    """Check undefined ratio is NaN.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    No predicted or expected positives leave precision and recall with zero denominators.

    Regression: Undefined precision and recall must remain NaN rather than claim a valid ratio.
    """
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
    """Check nonbinary labels are rejected.

    Parameters
    ----------
    expected : list[int]
        Expected-label sequence; the value two is invalid in the selected case.
    predicted : list[int]
        Predicted binary-label sequence with an invalid value in the selected case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The value two cannot denote a binary class in either input.

    Regression: Nonbinary expected or predicted labels must fail with their output name.
    """
    with pytest.raises(ValueError, match=token):
        confusion_matrix(expected, predicted)


def test_confusion_matrix_preserves_label_shape() -> None:
    """Check confusion matrix preserves label shape.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    False positives occur only where the prediction is true and the expected label is false,
    independently in each row.

    Regression: Confusion membership arrays must retain the original label shape.
    """
    expected = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
    predicted = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
    matrix = confusion_matrix(expected, predicted)
    assert_array_equal(
        matrix.false_positive, [[False, False, True, False], [False, False, False, True]]
    )


def test_confusion_matrix_rejects_mismatched_label_shapes() -> None:
    """Check confusion matrix rejects mismatched label shapes.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A column and row describe different sample layouts and cannot be paired element by element.

    Regression: Equal-size labels with different shapes must not broadcast into a confusion matrix.
    """
    with pytest.raises(ValueError, match=r"expected.*predicted"):
        confusion_matrix(np.array([[1], [0]]), np.array([[1, 0]]))


def test_independent_confusion_results_compare_classification_values() -> None:
    """Check independent confusion results compare classification values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Numeric and Boolean spellings define the same labels. Changing one predicted label changes the
    record.

    Regression: Confusion records must compare category values rather than array identity.
    """
    first = confusion_matrix([1, 0, 1, 0], [1, 1, 0, 0])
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
    """Check evaluation metrics accept nonnegative scalar counts.

    Parameters
    ----------
    counts : tuple[int | bool, int | bool, int | bool, int | bool]
        Parameterized scalar counts or invalid grid counts described in Notes.
    expected : list[float]
        Literal expected values calculated independently for this parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Nonnegative numeric counts and Boolean counts are valid. The literal expectations use the stated
    false-positive, false-negative, true-positive, and true-negative totals.

    Regression: Scalar count inputs must retain their exact metric formulas.
    """
    assert_allclose(classification_evaluation_metrics(*counts), expected)


def test_evaluation_metrics_reduce_binary_membership_by_test_column() -> None:
    """Check evaluation metrics reduce binary membership by test column.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each column defines a distinct classification problem. Zero denominators must remain NaN in that
    column alone.

    Regression: Membership arrays must reduce counts independently by test column.
    """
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
    """Check equal counts give half at any count scale.

    Parameters
    ----------
    count : float
        Parameterized count or count scale used by the stated numerical case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Equal category counts make the first eight ratios 1/2 and the Matthews correlation zero.

    Regression: Metric ratios must not depend on a common finite count scale.
    """
    actual = classification_evaluation_metrics(count, count, count, count)
    # Equal counts give the ratio 1/2 and an MCC of exactly zero (chance-level prediction).
    assert_allclose(actual, [0.5] * 8 + [0.0], rtol=1e-15, atol=0.0)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((0.0, 0.0, 1e-308, 4.4942328371557893e307), 1.0),
        ((1e-300, 0.0, 1.0, 1.0), 1.0),
        ((1.0, 1.0, 1.0, 1.0), 0.0),
        ((2.0, 1.0, 3.0, 4.0), 10 / np.sqrt(600)),
        ((0.0, 0.0, 0.0, 5.0), np.nan),
        ((1e200, 1e200, 1e200, 1e200), 0.0),
    ],
    ids=["tiny-beside-huge", "tiny-false-positive", "equal", "mixed", "no-positive", "huge"],
)
def test_matthews_correlation_keeps_a_tiny_count_beside_a_huge_count(
    counts: tuple[float, float, float, float], expected: float
) -> None:
    """Check that the Matthews correlation keeps tiny counts beside huge counts.

    Parameters
    ----------
    counts : tuple[float, float, float, float]
        False-positive, false-negative, true-positive, and true-negative scalar counts.
    expected : float
        Exact Matthews correlation coefficient (MCC) of the counts, or NaN when undefined.

    Returns
    -------
    None
        No value.

    Notes
    -----
    With ``fp = fn = 0`` the prediction is perfect, so the MCC is 1 for any positive ``tp``
    and ``tn``. The first case puts ``tp = 1e-308`` beside a quarter of the largest double.
    Dividing each count by the total underflows ``tp`` to zero and gives ``0/0``. A false
    positive of ``1e-300`` beside unit counts changes the MCC by less than one unit in the last
    place. Equal counts give 0. The mixed case has the exact value
    ``(3*4 - 2*1)/sqrt(5*4*6*5) = 10/sqrt(600)``. Without positives, the marginal sum
    ``tp + fp`` is zero, so the MCC is NaN.

    Regression: a tiny positive count next to a huge negative count must not turn a perfect
    prediction into NaN.
    """
    actual = classification_evaluation_metrics(*counts)[8]
    assert_allclose(actual, expected, rtol=1e-14, atol=0.0, equal_nan=True)


def test_evaluation_metrics_zero_denominators_are_nan() -> None:
    """Check evaluation metrics zero denominators are NaN.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Every metric denominator is zero, so every reported value must be NaN.

    Regression: All-zero counts must not invent defined classification ratios.
    """
    assert np.all(np.isnan(classification_evaluation_metrics(0.0, 0.0, 0.0, 0.0)))


def test_count_sums_outside_the_numeric_domain_raise() -> None:
    """Check count sums outside the numeric domain raise.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The accuracy denominator 2e308 + 2 exceeds the double-precision range.

    Regression: Count-sum overflow must raise rather than return a misleading accuracy.
    """
    with pytest.raises(ValueError, match="accuracy"):
        classification_evaluation_metrics(1e308, 1e308, 1.0, 1.0)


def test_evaluation_metrics_reject_mixed_scalar_and_membership_inputs() -> None:
    """Check evaluation metrics reject mixed scalar and membership inputs.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The two input representations have different reduction rules and cannot be combined in one call.

    Regression: Count mode must not mix scalar totals with membership arrays.
    """
    with pytest.raises(ValueError, match="scalar counts"):
        classification_evaluation_metrics(0, [[0], [0]], [[1], [0]], [[0], [1]])
