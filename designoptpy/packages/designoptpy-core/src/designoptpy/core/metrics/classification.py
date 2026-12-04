# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Binary classification diagnostics: confusion masks, counts, and ratio metrics.

A binary classifier puts each sample in the positive class (label one or true) or in the
negative class. A comparison of the expected and the predicted label puts each sample in one
of four confusion-matrix categories. "True" means that the prediction matches the expected
class:

- true positive (tp): expected positive, predicted positive;
- true negative (tn): expected negative, predicted negative;
- false positive (fp): expected negative, predicted positive;
- false negative (fn): expected positive, predicted negative.

The metrics are ratios of the four counts:

- accuracy, ``(tp + tn)/(tp + tn + fp + fn)``: the fraction of correct predictions;
- precision, ``tp/(tp + fp)``: the fraction of predicted positives that are correct;
- recall (also sensitivity), ``tp/(tp + fn)``: the fraction of expected positives detected;
- specificity, ``tn/(tn + fp)``: the fraction of expected negatives rejected;
- F1 score, ``2*tp/(2*tp + fp + fn)``: the harmonic mean of precision and recall;
- balanced accuracy, ``(recall + specificity)/2``;
- false-positive rate, ``fp/(fp + tn)``, and false-negative rate, ``fn/(fn + tp)``. They
  equal ``1 - specificity`` and ``1 - recall``;
- Matthews correlation coefficient (MCC),
  ``(tp*tn - fp*fn)/sqrt((tp + fp)*(tp + fn)*(tn + fp)*(tn + fn))``. It is the correlation
  of the expected and the predicted labels: +1 for a perfect prediction, 0 for a prediction
  no better than chance, and -1 for a reversed one.

Accuracy can mislead when the classes are imbalanced. A classifier that predicts only the
majority class can have a high accuracy, but its balanced accuracy is 0.5. Balanced accuracy
and the MCC summarize such labels better.

A ratio with a zero denominator has no participating samples. It is undefined, not zero, so
the functions return NaN for it. Scaling all counts by one positive factor leaves every ratio
unchanged, so the counts can be weighted and fractional.

Supported numeric domain: finite, nonnegative counts in double precision, such as sample
counts. A count sum that is not finite is outside this domain and raises ``ValueError``.

:func:`classification_evaluation_metrics` evaluates the MCC in a factored form, which is safe
for large weighted counts. With the marginal roots ``pp = sqrt(tp + fp)``,
``ap = sqrt(tp + fn)``, ``an = sqrt(tn + fp)``, and ``pn = sqrt(tn + fn)``:

``MCC = (sqrt(tp)/pp)*(sqrt(tp)/ap)*(sqrt(tn)/an)*(sqrt(tn)/pn)
- (sqrt(fp)/pp)*(sqrt(fn)/ap)*(sqrt(fp)/an)*(sqrt(fn)/pn)``.

In exact arithmetic this equals the plain formula. Each factor lies in ``[0, 1]``, because
each numerator count is part of its marginal sum. So no product can overflow, and no partial
product is smaller than its final term: a tiny count beside a huge count keeps its value.
A zero marginal sum gives ``0/0``, so the MCC is NaN. Limits: a term below the smallest
subnormal number rounds to zero, and two nearly equal terms lose relative accuracy when they
are subtracted, as in the plain formula. The result lies in ``[-1, 1]`` up to rounding and is
not clamped. :func:`classification_metrics` uses the plain formula, because its counts are
entry counts of arrays in memory, far below the overflow range.

Examples
--------
>>> from designoptpy.core.metrics import (
...     classification_evaluation_metrics, classification_metrics)
>>> metrics = classification_metrics([1, 1, 0, 0], [1, 0, 0, 0])
>>> metrics.precision, metrics.recall, metrics.balanced_accuracy
(1.0, 0.5, 0.75)

The factored MCC keeps a tiny true-positive count beside a huge true-negative count:

>>> classification_evaluation_metrics(0.0, 0.0, 1e-308, 4.49e307)[-1]
1.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import is_binary_label_array as _is_binary_array


def _labels(value: ArrayLike, name: str) -> BoolArray:
    """Validate binary values and convert them to Boolean labels with the same shape.

    Parameters
    ----------
    value : array_like
        Boolean labels or finite numeric zeros and ones, of any shape.
    name : str
        Argument name for the error message.

    Returns
    -------
    numpy.ndarray of bool
        Labels with the input shape; numeric one becomes True.

    Raises
    ------
    ValueError
        If an entry is not Boolean and not a finite numeric zero or one.
    """
    array = np.asarray(value)
    if not _is_binary_array(array):
        raise ValueError(f"{name} must contain only boolean or binary labels")
    return array.astype(np.bool_)


@dataclass(frozen=True, slots=True, eq=False)
class ConfusionMatrix(ImmutableArrayRecord):
    """Store the four confusion-matrix masks of binary labels and count them.

    :func:`confusion_matrix` creates this record. The masks are mutually exclusive and together
    cover every label entry. The module docstring defines the four categories.

    Attributes
    ----------
    true_positive, true_negative, false_positive, false_negative : numpy.ndarray of bool
        Read-only membership masks with the shape of the labels.
    """

    true_positive: BoolArray
    true_negative: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray

    @property
    def true_positive_count(self) -> int:
        """Number of entries in :attr:`true_positive`."""
        return int(np.count_nonzero(self.true_positive))

    @property
    def true_negative_count(self) -> int:
        """Number of entries in :attr:`true_negative`."""
        return int(np.count_nonzero(self.true_negative))

    @property
    def false_positive_count(self) -> int:
        """Number of entries in :attr:`false_positive`."""
        return int(np.count_nonzero(self.false_positive))

    @property
    def false_negative_count(self) -> int:
        """Number of entries in :attr:`false_negative`."""
        return int(np.count_nonzero(self.false_negative))

    @property
    def sample_count(self) -> int:
        """Number of label entries, over all array dimensions."""
        return int(self.true_positive.size)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Store the binary classification metrics of one label comparison.

    The module docstring defines each metric. NaN marks an undefined metric: its denominator is
    zero, so it has no participating samples. Balanced accuracy is NaN when recall or specificity
    is NaN.

    Attributes
    ----------
    accuracy, precision, recall, specificity, f1_score, balanced_accuracy : float
        Ratios in ``[0, 1]``, or NaN.
    false_positive_rate, false_negative_rate : float
        Error rates in ``[0, 1]``, or NaN.
    matthews_correlation : float
        Matthews correlation coefficient in ``[-1, 1]``, or NaN.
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


def confusion_matrix(expected: ArrayLike, predicted: ArrayLike) -> ConfusionMatrix:
    """Compare expected and predicted binary labels and return the four confusion-matrix masks.

    Parameters
    ----------
    expected, predicted : array_like
        Boolean or finite numeric 0/1 label arrays with equal shapes.

    Returns
    -------
    ConfusionMatrix
        Four membership masks with the shape of the labels.

    Raises
    ------
    ValueError
        If an entry is not a Boolean or a finite numeric zero or one, or the shapes differ.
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
    """Divide two counts of one metric; a zero denominator gives NaN (undefined, not zero).

    Parameters
    ----------
    numerator : float
        Count expression. It is nonnegative, except for the MCC numerator, which can be negative.
    denominator : float
        Nonnegative count expression.

    Returns
    -------
    float
        ``numerator / denominator``, or NaN for a zero denominator.
    """
    return numerator / denominator if denominator else np.nan


def _count_ratio(name: str, numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    """Divide two count sums of one metric elementwise; zero divided by zero gives NaN.

    Parameters
    ----------
    name : str
        Metric name for the error message.
    numerator, denominator : numpy.ndarray
        Count sums with equal shapes. Each numerator is at most its denominator.

    Returns
    -------
    numpy.ndarray
        Ratios with the common count shape.

    Raises
    ------
    ValueError
        If a count sum is not finite. An infinite sum would give a wrong ratio, such as 0 or
        NaN, instead of an error.
    """
    if not (np.all(np.isfinite(numerator)) and np.all(np.isfinite(denominator))):
        raise ValueError(f"{name} count sums are not finite; the counts are outside the domain")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(numerator / denominator, dtype=np.float64)


def _matthews_correlation(
    tp: FloatArray, tn: FloatArray, fp: FloatArray, fn: FloatArray
) -> FloatArray:
    """Calculate the MCC in the factored form of the module docstring.

    Parameters
    ----------
    tp, tn, fp, fn : numpy.ndarray
        Finite, nonnegative count sums with equal shapes. Each marginal sum, such as
        ``tp + fp``, is finite. Counts can be fractional.

    Returns
    -------
    numpy.ndarray
        MCC with the common count shape, in ``[-1, 1]`` up to rounding. NaN where one of the
        four marginal sums is zero.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        predicted_positive = np.sqrt(tp + fp)
        actual_positive = np.sqrt(tp + fn)
        actual_negative = np.sqrt(tn + fp)
        predicted_negative = np.sqrt(tn + fn)
        root_tp, root_tn, root_fp, root_fn = (np.sqrt(count) for count in (tp, tn, fp, fn))
        positive = (
            (root_tp / predicted_positive)
            * (root_tp / actual_positive)
            * (root_tn / actual_negative)
            * (root_tn / predicted_negative)
        )
        negative = (
            (root_fp / predicted_positive)
            * (root_fn / actual_positive)
            * (root_fp / actual_negative)
            * (root_fn / predicted_negative)
        )
    return np.asarray(positive - negative, dtype=np.float64)


def classification_metrics(expected: ArrayLike, predicted: ArrayLike) -> ClassificationMetrics:
    """Calculate the binary classification metrics of expected and predicted label arrays.

    The metrics use the counts of all array entries together.

    Parameters
    ----------
    expected, predicted : array_like
        Boolean or finite numeric 0/1 label arrays with equal shapes.

    Returns
    -------
    ClassificationMetrics
        The metrics; an undefined metric is NaN.

    Raises
    ------
    ValueError
        As for :func:`confusion_matrix`.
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
    false_positive: ArrayLike,
    false_negative: ArrayLike,
    true_positive: ArrayLike,
    true_negative: ArrayLike,
) -> tuple[
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
]:
    """Calculate nine metrics from four counts or from four confusion-matrix membership arrays.

    Note the argument order: false positives, false negatives, true positives, true negatives.
    Membership arrays are summed along their first axis (the sample axis), which gives one value
    per remaining test column. Scalar counts give ``float`` outputs. Arrays give ``float64``
    arrays with the input shape without its first axis. The MCC uses the factored form of the
    module docstring.

    Parameters
    ----------
    false_positive, false_negative, true_positive, true_negative : array_like
        Either four finite, nonnegative, real scalar counts, which can be fractional (for
        example weighted counts), or four binary membership arrays with identical shapes and at
        least one dimension.

    Returns
    -------
    accuracy, precision, recall, specificity, f1_score : float or numpy.ndarray
        Ratios in ``[0, 1]``, or NaN where undefined.
    balanced_accuracy : float or numpy.ndarray
        NaN where recall or specificity is undefined.
    false_positive_rate, false_negative_rate : float or numpy.ndarray
        Error rates in ``[0, 1]``, or NaN where undefined.
    matthews_correlation : float or numpy.ndarray
        MCC in ``[-1, 1]`` up to rounding; NaN where one of its four marginal sums is zero.

    Raises
    ------
    ValueError
        If a scalar count is not finite, real, and nonnegative; if scalar counts and arrays are
        mixed; if the arrays differ in shape or hold a value other than 0, 1, or a Boolean; or
        if a count sum is not finite (the message names the metric).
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

    # Counts outside the domain can overflow these sums. _count_ratio reports them by name.
    with np.errstate(over="ignore"):
        accuracy = _count_ratio("accuracy", tp + tn, tp + tn + fp + fn)
        precision = _count_ratio("precision", tp, tp + fp)
        recall = _count_ratio("recall", tp, tp + fn)
        specificity = _count_ratio("specificity", tn, tn + fp)
        f1_score = _count_ratio("f1_score", 2 * tp, 2 * tp + fp + fn)
        false_positive_rate = _count_ratio("false_positive_rate", fp, fp + tn)
        false_negative_rate = _count_ratio("false_negative_rate", fn, fn + tp)
    # NaN recall or specificity propagates, so an undefined class gives NaN.
    balanced_accuracy = (recall + specificity) / 2
    # The accuracy check above keeps the total finite, so every marginal sum is finite too.
    matthews_correlation = _matthews_correlation(tp, tn, fp, fn)
    if all(scalar):
        return (
            float(accuracy),
            float(precision),
            float(recall),
            float(specificity),
            float(f1_score),
            float(balanced_accuracy),
            float(false_positive_rate),
            float(false_negative_rate),
            float(matthews_correlation),
        )
    return (
        np.asarray(accuracy, dtype=np.float64),
        np.asarray(precision, dtype=np.float64),
        np.asarray(recall, dtype=np.float64),
        np.asarray(specificity, dtype=np.float64),
        np.asarray(f1_score, dtype=np.float64),
        np.asarray(balanced_accuracy, dtype=np.float64),
        np.asarray(false_positive_rate, dtype=np.float64),
        np.asarray(false_negative_rate, dtype=np.float64),
        np.asarray(matthews_correlation, dtype=np.float64),
    )
