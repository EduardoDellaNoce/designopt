"""Tests for binary classification metrics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.metrics import classification_metrics, confusion_matrix


class ClassificationMetricTests(unittest.TestCase):
    def test_counts_and_metrics(self) -> None:
        expected = np.array([1, 1, 0, 0])
        predicted = np.array([1, 0, 1, 0])
        matrix = confusion_matrix(expected, predicted)
        self.assertEqual(matrix.true_positive_count, 1)
        self.assertEqual(matrix.true_negative_count, 1)
        metrics = classification_metrics(expected, predicted)
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.f1_score, 0.5)
        self.assertEqual(metrics.matthews_correlation, 0.0)

    def test_undefined_ratio_is_nan(self) -> None:
        metrics = classification_metrics([0, 0], [0, 0])
        self.assertTrue(np.isnan(metrics.precision))
        self.assertTrue(np.isnan(metrics.recall))

    def test_rejects_nonbinary(self) -> None:
        with self.assertRaises(ValueError):
            confusion_matrix([0, 2], [0, 1])


if __name__ == "__main__":
    unittest.main()
