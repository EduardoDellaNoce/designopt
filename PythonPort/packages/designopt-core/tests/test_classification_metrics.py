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
    def test_counts_and_metrics(self) -> None:
        expected = np.array([1, 1, 0, 0])
        predicted = np.array([1, 0, 1, 0])
        matrix = confusion_matrix(expected, predicted)
        self.assertEqual(matrix.true_positive_count, 1)
        self.assertEqual(matrix.true_negative_count, 1)
        metrics = classification_metrics(expected, predicted)
        self.assertAlmostEqual(metrics.accuracy, 0.5, delta=1e-12)
        self.assertAlmostEqual(metrics.f1_score, 0.5, delta=1e-12)
        self.assertAlmostEqual(metrics.matthews_correlation, 0.0, delta=1e-12)

    def test_undefined_ratio_is_nan(self) -> None:
        metrics = classification_metrics([0, 0], [0, 0])
        self.assertTrue(np.isnan(metrics.precision))
        self.assertTrue(np.isnan(metrics.recall))

    def test_rejects_nonbinary(self) -> None:
        with self.assertRaises(ValueError):
            confusion_matrix([0, 2], [0, 1])

    def test_confusion_matrix_preserves_shape_and_rejects_shape_mismatch(self) -> None:
        """Label arrays retain test columns and require identical shapes."""

        expected = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=bool)
        predicted = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
        matrix = confusion_matrix(expected, predicted)
        np.testing.assert_array_equal(
            matrix.false_positive,
            [[False, False, True, False], [False, False, False, True]],
        )
        with self.assertRaises(ValueError):
            confusion_matrix(np.array([[1], [0]]), np.array([[1, 0]]))

    def test_evaluation_metrics_accept_counts_and_binary_test_columns(self) -> None:
        """Counts and membership arrays give the same classification ratios for each column."""

        count_metrics = classification_evaluation_metrics(2, 1, 3, 4)
        np.testing.assert_allclose(count_metrics, [0.7, 0.6, 0.75, 2 / 3, 2 / 3])
        logical_count_metrics = classification_evaluation_metrics(False, False, True, True)
        np.testing.assert_allclose(logical_count_metrics, [1.0, 1.0, 1.0, 1.0, 1.0])
        array_metrics = classification_evaluation_metrics(
            [[0, 1], [0, 0]],
            [[1, 0], [0, 0]],
            [[0, 0], [1, 1]],
            [[0, 0], [0, 0]],
        )
        expected = ([0.5, 0.5], [1.0, 0.5], [0.5, 1.0], [np.nan, 0.0], [2 / 3, 2 / 3])
        for actual, wanted in zip(array_metrics, expected, strict=True):
            np.testing.assert_allclose(actual, wanted, equal_nan=True)

        with self.assertRaises(ValueError):
            classification_evaluation_metrics(0, [[0], [0]], [[1], [0]], [[0], [1]])


if __name__ == "__main__":
    unittest.main()
