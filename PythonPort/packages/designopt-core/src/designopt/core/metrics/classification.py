"""Calculate binary classification diagnostics without a machine-learning dependency.

Compare expected and predicted labels to form four confusion-matrix categories: true/false
positive and true/false negative. True means the prediction matches the expected class. Positive
is the class labeled one or true. Metrics combine their counts into ratios. Scaling the
participating counts avoids intermediate overflow.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designopt.core.validation import is_binary_label_array as _is_binary_array


def _labels(value: object, name: str) -> BoolArray:
    """Validate binary values and convert them to Boolean labels with the same shape."""
    array = np.asarray(value)
    if not _is_binary_array(array):
        raise ValueError(f"{name} must contain only boolean or binary labels")
    return array.astype(np.bool_)


@dataclass(frozen=True, slots=True, eq=False)
class ConfusionMatrix(ImmutableArrayRecord):
    """Store the four binary classification masks and calculate their counts.

    The masks are mutually exclusive and together cover every label entry.

    Each field is a Boolean array with the original label shape. The masks are mutually
    exclusive and together cover all label entries.
    """

    true_positive: BoolArray
    true_negative: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray

    @property
    def true_positive_count(self) -> int:
        """Count entries with both expected and predicted positive labels.

        Returns
        -------
        int
            Count of true entries in :attr:`true_positive`.
        """
        return int(np.count_nonzero(self.true_positive))

    @property
    def true_negative_count(self) -> int:
        """Count entries with both expected and predicted negative labels.

        Returns
        -------
        int
            Count of true entries in :attr:`true_negative`.
        """
        return int(np.count_nonzero(self.true_negative))

    @property
    def false_positive_count(self) -> int:
        """Count entries with expected negative and predicted positive labels.

        Returns
        -------
        int
            Count of true entries in :attr:`false_positive`.
        """
        return int(np.count_nonzero(self.false_positive))

    @property
    def false_negative_count(self) -> int:
        """Count entries with expected positive and predicted negative labels.

        Returns
        -------
        int
            Count of true entries in :attr:`false_negative`.
        """
        return int(np.count_nonzero(self.false_negative))

    @property
    def sample_count(self) -> int:
        """Count all label entries across every array dimension.

        Returns
        -------
        int
            Size of each mutually exclusive confusion-matrix mask.
        """
        return int(self.true_positive.size)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Store binary classification ratios and correlation measures.

    Precision is the fraction of predicted positives that are correct. Recall is the fraction of
    expected positives detected; specificity is the fraction of expected negatives rejected. F1
    is the harmonic mean of precision and recall. Balanced accuracy averages recall and
    specificity. Matthews correlation compares both binary label vectors.

    An undefined zero denominator produces NaN instead of a numeric score.

    Attributes are accuracy, positive precision, recall/sensitivity, specificity, F1 score,
    balanced accuracy, false-positive rate, false-negative rate, and Matthews correlation
    coefficient. Any ratio with a zero denominator is represented by NaN.
    """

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
    """Compare expected and predicted binary labels and return the four classification masks.

    Parameters
    ----------
    expected, predicted : array_like
        Equally shaped Boolean or finite numeric 0/1 arrays.

    Returns
    -------
    ConfusionMatrix
        Four membership masks with the original shape.

    Both inputs may be Boolean or finite numeric 0/1 arrays and must have equal shapes.
    """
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
    """Divide the counts. If the denominator is zero, return NaN."""
    return numerator / denominator if denominator else np.nan


def _count_ratio(
    counts: tuple[FloatArray, ...],
    numerator_weights: tuple[float, ...],
    denominator_weights: tuple[float, ...],
) -> FloatArray:
    """Scale participating counts before calculating their ratio.

    Parameters
    ----------
    counts : tuple of numpy.ndarray
        Validated nonnegative finite count arrays with equal shapes.
    numerator_weights, denominator_weights : tuple of float
        One fixed multiplier per participating count array.

    Returns
    -------
    numpy.ndarray
        Weighted count ratios with the common count shape. Zero divided by zero remains NaN.

    Notes
    -----
    A common scale preserves the ratio and prevents intermediate count sums from overflowing.
    """
    values = np.stack(counts)
    scale = np.max(values, axis=0)
    values = values / np.where(scale > 0.0, scale, 1.0)
    coefficient_shape = (len(counts),) + (1,) * (values.ndim - 1)
    numerator = np.sum(values * np.asarray(numerator_weights).reshape(coefficient_shape), axis=0)
    denominator = np.sum(
        values * np.asarray(denominator_weights).reshape(coefficient_shape), axis=0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(numerator / denominator, dtype=np.float64)


def classification_metrics(expected: object, predicted: object) -> ClassificationMetrics:
    """Calculate binary classification metrics from equally shaped expected and predicted label
    arrays.

    Parameters
    ----------
    expected, predicted : array_like
        Equally shaped binary label arrays.

    Returns
    -------
    ClassificationMetrics
        Metrics calculated from all array entries together.

    Returns a :class:`ClassificationMetrics` record. Counts are aggregated over every array
    element, and undefined metrics are NaN.
    """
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
    """Calculate nine metrics from four counts or four classification membership arrays.

    Membership arrays reduce along the sample axis. Scale participating counts to preserve
    representable ratios without intermediate overflow.

    Parameters
    ----------
    false_positive, false_negative, true_positive, true_negative : object
        Either four finite nonnegative scalar counts or four identically shaped binary
        membership arrays.

    Returns
    -------
    accuracy, precision, recall, specificity, f1_score : float or numpy.ndarray
        Scalars for scalar-count input. Array inputs are summed over axis zero, preserving
        their remaining test dimensions.

    Notes
    -----
    Four scalar nonnegative counts produce scalar metrics. Four identically shaped binary arrays
    are reduced along their first axis, preserving one metric value per remaining test column.
    Scaling all counts by the same positive factor leaves these ratios unchanged. Zero
    denominators return NaN. Scaled sums avoid intermediate overflow for finite large counts.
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

    accuracy = _count_ratio((tn, tp, fp, fn), (1.0, 1.0, 0.0, 0.0), (1.0,) * 4)
    precision = _count_ratio((tp, fp), (1.0, 0.0), (1.0, 1.0))
    recall = _count_ratio((tp, fn), (1.0, 0.0), (1.0, 1.0))
    specificity = _count_ratio((tn, fp), (1.0, 0.0), (1.0, 1.0))
    f1_score = _count_ratio((tp, fp, fn), (2.0, 0.0, 0.0), (2.0, 1.0, 1.0))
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
