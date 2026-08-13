"""Binary classification diagnostics without a machine-learning dependency.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


def _is_binary_array(array: np.ndarray) -> bool:
    return bool(
        array.dtype == np.bool_
        or (
            np.issubdtype(array.dtype, np.number)
            and not np.iscomplexobj(array)
            and np.all(np.isfinite(array))
            and np.all((array == 0) | (array == 1))
        )
    )


def _labels(value: object, name: str) -> BoolArray:
    array = np.asarray(value)
    if not _is_binary_array(array):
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


def classification_evaluation_metrics(
    false_positive: object,
    false_negative: object,
    true_positive: object,
    true_negative: object,
) -> tuple[
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
]:
    """Compute classification metrics from counts or membership arrays.

    Four scalar nonnegative counts produce scalar metrics. Four identically
    shaped binary arrays are reduced along their first axis, preserving one
    metric value per remaining test column.
    """

    raw = tuple(
        np.asarray(value)
        for value in (false_positive, false_negative, true_positive, true_negative)
    )
    scalar = tuple(value.ndim == 0 for value in raw)
    if all(scalar):
        counts: list[float] = []
        for value in raw:
            if (
                not (value.dtype == np.bool_ or np.issubdtype(value.dtype, np.number))
                or np.iscomplexobj(value)
                or not bool(np.isfinite(value))
                or float(value) < 0.0
            ):
                raise ValueError("scalar counts must be finite, real, and nonnegative")
            counts.append(float(value))
        fp, fn, tp, tn = (np.asarray(value, dtype=np.float64) for value in counts)
    elif any(scalar):
        raise ValueError("inputs must all be scalar counts or all be binary arrays")
    else:
        shape = raw[0].shape
        if any(value.shape != shape for value in raw[1:]):
            raise ValueError("binary membership arrays must have identical shapes")
        if any(not _is_binary_array(value) for value in raw):
            raise ValueError("membership arrays must contain only binary values")
        fp, fn, tp, tn = (np.sum(value, axis=0, dtype=np.float64) for value in raw)

    with np.errstate(divide="ignore", invalid="ignore"):
        accuracy = (tn + tp) / (fp + fn + tp + tn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        specificity = tn / (tn + fp)
        f1_score = 2.0 * tp / (2.0 * tp + fp + fn)
    if all(scalar):
        return (
            float(accuracy),
            float(precision),
            float(recall),
            float(specificity),
            float(f1_score),
        )
    return (
        np.asarray(accuracy, dtype=np.float64),
        np.asarray(precision, dtype=np.float64),
        np.asarray(recall, dtype=np.float64),
        np.asarray(specificity, dtype=np.float64),
        np.asarray(f1_score, dtype=np.float64),
    )
