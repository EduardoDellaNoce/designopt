"""Binary classification diagnostics without a machine-learning dependency.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]


def _labels(value: object, name: str) -> BoolArray:
    array = np.asarray(value)
    if array.ndim != 1:
        array = array.reshape(-1)
    if array.dtype == np.bool_:
        return array.copy()
    if not np.issubdtype(array.dtype, np.number) or not np.all(np.isin(array, (0, 1))):
        raise ValueError(f"{name} must contain only boolean or binary labels")
    return array.astype(np.bool_)


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    """Binary classification membership masks and counts."""

    true_positive: BoolArray
    true_negative: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray

    @property
    def true_positive_count(self) -> int:
        return int(np.count_nonzero(self.true_positive))

    @property
    def true_negative_count(self) -> int:
        return int(np.count_nonzero(self.true_negative))

    @property
    def false_positive_count(self) -> int:
        return int(np.count_nonzero(self.false_positive))

    @property
    def false_negative_count(self) -> int:
        return int(np.count_nonzero(self.false_negative))

    @property
    def sample_count(self) -> int:
        return int(self.true_positive.size)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Common binary metrics; undefined ratios are represented by NaN."""

    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_score: float
    balanced_accuracy: float
    false_positive_rate: float
    false_negative_rate: float
    matthews_correlation: float


def confusion_matrix(expected: object, predicted: object) -> ConfusionMatrix:
    """Build membership masks for expected and predicted binary labels."""
    truth = _labels(expected, "expected")
    estimate = _labels(predicted, "predicted")
    if truth.shape != estimate.shape:
        raise ValueError("expected and predicted labels must have equal shapes")
    return ConfusionMatrix(
        true_positive=truth & estimate,
        true_negative=~truth & ~estimate,
        false_positive=~truth & estimate,
        false_negative=truth & ~estimate,
    )


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else np.nan


def classification_metrics(expected: object, predicted: object) -> ClassificationMetrics:
    """Compute binary metrics from two equally sized label vectors."""
    matrix = confusion_matrix(expected, predicted)
    tp = float(matrix.true_positive_count)
    tn = float(matrix.true_negative_count)
    fp = float(matrix.false_positive_count)
    fn = float(matrix.false_negative_count)
    accuracy = _ratio(tp + tn, tp + tn + fp + fn)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    f1_score = _ratio(2 * tp, 2 * tp + fp + fn)
    false_positive_rate = _ratio(fp, fp + tn)
    false_negative_rate = _ratio(fn, fn + tp)
    has_balanced_inputs = np.isfinite(recall) and np.isfinite(specificity)
    balanced = (recall + specificity) / 2 if has_balanced_inputs else np.nan
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    matthews = _ratio(tp * tn - fp * fn, denominator)
    return ClassificationMetrics(
        accuracy,
        precision,
        recall,
        specificity,
        f1_score,
        balanced,
        false_positive_rate,
        false_negative_rate,
        matthews,
    )
