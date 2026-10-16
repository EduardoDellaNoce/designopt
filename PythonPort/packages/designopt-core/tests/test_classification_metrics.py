"""Check binary classification masks and count-based metrics.

Literal counts and label arrays verify category membership and sample-axis reductions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.core.metrics import (
    classification_evaluation_metrics,
    classification_metrics,
    confusion_matrix,
)


class ClassificationMetricTests(unittest.TestCase):
    """Check binary category counts, defined ratios, and input validation."""

    def test_each_category_has_one_sample(self) -> None:
        """Each expected/predicted label combination belongs to one distinct category."""

        matrix = confusion_matrix([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(matrix.true_positive_count, 1)
        self.assertEqual(matrix.true_negative_count, 1)
        self.assertEqual(matrix.false_positive_count, 1)
        self.assertEqual(matrix.false_negative_count, 1)

    def test_balanced_category_counts_give_half_accuracy_and_f1(self) -> None:
        """One sample per category gives half accuracy and F1, and zero correlation."""

        metrics = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        # Two of four predictions are correct. F1 is 2 / (2 + 1 + 1).
        # Matthews correlation has numerator 1 * 1 - 1 * 1, which is zero.
        self.assertAlmostEqual(metrics.accuracy, 0.5, delta=1e-12)
        self.assertAlmostEqual(metrics.f1_score, 0.5, delta=1e-12)
        self.assertAlmostEqual(metrics.matthews_correlation, 0.0, delta=1e-12)

    def test_undefined_ratio_is_nan(self) -> None:
        """Absent positive labels leave precision and recall unavailable."""

        metrics = classification_metrics([0, 0], [0, 0])
        # No predicted positives means precision divides by zero.
        # No expected positives means recall divides by zero. NaN preserves this absence.
        self.assertTrue(np.isnan(metrics.precision))
        self.assertTrue(np.isnan(metrics.recall))

    def test_nonbinary_expected_and_predicted_labels_are_rejected(self) -> None:
        """Each label input identifies its own invalid nonbinary value."""

        for expected, predicted, token in (
            ([0, 2], [0, 1], "expected"),
            ([0, 1], [0, 2], "predicted"),
        ):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, token):
                confusion_matrix(expected, predicted)

    def test_confusion_matrix_preserves_label_shape(self) -> None:
        """The false-positive mask retains each sample and test-column position."""

        expected = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
        predicted = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
        matrix = confusion_matrix(expected, predicted)
        np.testing.assert_array_equal(
            matrix.false_positive,
            [[False, False, True, False], [False, False, False, True]],
        )

    def test_confusion_matrix_rejects_mismatched_label_shapes(self) -> None:
        """Labels must have matching shapes before elementwise category comparison."""

        with self.assertRaisesRegex(ValueError, "expected.*predicted"):
            confusion_matrix(np.array([[1], [0]]), np.array([[1, 0]]))

    def test_evaluation_metrics_accept_nonnegative_scalar_counts(self) -> None:
        """Count ratios use the total population and the relevant predicted or true class."""

        count_metrics = classification_evaluation_metrics(2, 1, 3, 4)
        # Accuracy is 7/10, precision is 3/5, recall is 3/4, and specificity is 4/6.
        # F1 is 2 * 3 / (2 * 3 + 2 + 1).
        np.testing.assert_allclose(count_metrics, [0.7, 0.6, 0.75, 2 / 3, 2 / 3])
        logical_count_metrics = classification_evaluation_metrics(False, False, True, True)
        np.testing.assert_allclose(logical_count_metrics, [1.0, 1.0, 1.0, 1.0, 1.0])

    def test_evaluation_metrics_reduce_binary_membership_by_test_column(self) -> None:
        """Each column keeps its own ratios after summing membership along the sample axis."""

        array_metrics = classification_evaluation_metrics(
            [[0, 1], [0, 0]],
            [[1, 0], [0, 0]],
            [[0, 0], [1, 1]],
            [[0, 0], [0, 0]],
        )
        expected = ([0.5, 0.5], [1.0, 0.5], [0.5, 1.0], [np.nan, 0.0], [2 / 3, 2 / 3])
        for actual, wanted in zip(array_metrics, expected, strict=True):
            np.testing.assert_allclose(actual, wanted, equal_nan=True)

    def test_equal_counts_give_half_at_any_count_scale(self) -> None:
        """All five ratios have the hand-computed value one half for equal counts."""

        for count in (1.0, 1e6):
            with self.subTest(count=count):
                actual = classification_evaluation_metrics(count, count, count, count)
                np.testing.assert_allclose(actual, [0.5] * 5, rtol=1e-15)

    def test_evaluation_metrics_zero_denominators_are_nan(self) -> None:
        """Zero counts leave every ratio without participating samples."""

        self.assertTrue(np.all(np.isnan(classification_evaluation_metrics(0.0, 0.0, 0.0, 0.0))))

    def test_count_sums_outside_the_numeric_domain_raise(self) -> None:
        """The accuracy denominator 2e308 + 2 exceeds the double-precision range."""

        with self.assertRaisesRegex(ValueError, "accuracy"):
            classification_evaluation_metrics(1e308, 1e308, 1.0, 1.0)

    def test_evaluation_metrics_reject_mixed_scalar_and_membership_inputs(self) -> None:
        """One request uses either four scalar counts or four binary membership arrays."""

        with self.assertRaisesRegex(ValueError, "scalar counts"):
            classification_evaluation_metrics(0, [[0], [0]], [[1], [0]], [[0], [1]])


if __name__ == "__main__":
    unittest.main()
