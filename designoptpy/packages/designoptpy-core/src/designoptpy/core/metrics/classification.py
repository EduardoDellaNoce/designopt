# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Calculate binary classification diagnostics without a machine-learning dependency.

The module compares expected and predicted labels to form four confusion-matrix categories:
true/false positive and true/false negative. True means the prediction matches the expected
class. Positive is the class labeled one or true. Metrics combine their counts into ratios.

Supported numeric domain: ordinary nonnegative counts in double precision, such as sample counts.
The ratios use their plain form. For example, precision is the true-positive count divided by the
sum of true-positive and false-positive counts. A count sum that is not finite raises ValueError
that names the metric. The Matthews correlation coefficient of
``classification_evaluation_metrics`` is a difference of two products of four square-root
ratios. Each ratio lies in ``[0, 1]``, so weighted counts cannot overflow, and a tiny count
beside a huge count does not underflow to zero.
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
        Argument name used in errors.

    Returns
    -------
    numpy.ndarray
        Boolean array with the input shape; numeric one becomes True.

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
    """Store the four binary classification masks and calculate their counts.

    :func:`confusion_matrix` creates this record. The masks are mutually exclusive and
    together cover every label entry.

    Parameters
    ----------
    true_positive, true_negative, false_positive, false_negative : numpy.ndarray of bool
        Membership masks with the original label shape. ``true_positive`` marks entries with
        expected and predicted positive labels, and so on.
    """

    true_positive: BoolArray
    true_negative: BoolArray
    false_positive: BoolArray
    false_negative: BoolArray

    @property
    def true_positive_count(self) -> int:
        """Count entries with both expected and predicted positive labels.

        No input arguments.

        Returns
        -------
        int
            Count of true entries in :attr:`true_positive`.
        """
        return int(np.count_nonzero(self.true_positive))

    @property
    def true_negative_count(self) -> int:
        """Count entries with both expected and predicted negative labels.

        No input arguments.

        Returns
        -------
        int
            Count of true entries in :attr:`true_negative`.
        """
        return int(np.count_nonzero(self.true_negative))

    @property
    def false_positive_count(self) -> int:
        """Count entries with expected negative and predicted positive labels.

        No input arguments.

        Returns
        -------
        int
            Count of true entries in :attr:`false_positive`.
        """
        return int(np.count_nonzero(self.false_positive))

    @property
    def false_negative_count(self) -> int:
        """Count entries with expected positive and predicted negative labels.

        No input arguments.

        Returns
        -------
        int
            Count of true entries in :attr:`false_negative`.
        """
        return int(np.count_nonzero(self.false_negative))

    @property
    def sample_count(self) -> int:
        """Count all label entries across every array dimension.

        No input arguments.

        Returns
        -------
        int
            Size of each mutually exclusive confusion-matrix mask.
        """
        return int(self.true_positive.size)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Store binary classification ratios and correlation measures.

    Precision is the fraction of predicted positives that are correct. Recall, also called
    sensitivity, is the fraction of expected positives detected; specificity is the fraction of
    expected negatives rejected. F1 is the harmonic mean of precision and recall. Balanced
    accuracy averages recall and specificity. Matthews correlation compares both binary label
    vectors.

    Parameters
    ----------
    accuracy, precision, recall, specificity, f1_score, balanced_accuracy : float
        Ratios in ``[0, 1]``, or NaN when undefined.
    false_positive_rate, false_negative_rate : float
        Error rates in ``[0, 1]``, or NaN when undefined.
    matthews_correlation : float
        Matthews correlation coefficient in ``[-1, 1]``, or NaN when undefined.

    Notes
    -----
    A ratio with a zero denominator has no participating samples, so it is NaN instead of a
    numeric score. Balanced accuracy is NaN when recall or specificity is NaN.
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
    """Compare expected and predicted binary labels and return the four classification masks.

    Parameters
    ----------
    expected, predicted : array_like
        Equally shaped Boolean or finite numeric 0/1 arrays.

    Returns
    -------
    ConfusionMatrix
        Four membership masks with the original shape.

    Raises
    ------
    ValueError
        If an input contains a value other than a Boolean or a finite numeric zero or one,
        or the shapes differ.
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
    """Divide the counts. If the denominator is zero, return NaN.

    Parameters
    ----------
    numerator : float
        Count expression of one metric. It is nonnegative, except for the Matthews
        correlation numerator, which can be negative.
    denominator : float
        Nonnegative count expression of the same metric.

    Returns
    -------
    float
        ``numerator / denominator``, or NaN for a zero denominator. NaN marks a metric with no
        participating samples: it is undefined, not zero.
    """
    return numerator / denominator if denominator else np.nan


def _count_ratio(name: str, numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    """Divide two count sums of one metric. A zero denominator gives NaN.

    Parameters
    ----------
    name : str
        Metric name for the error message.
    numerator, denominator : numpy.ndarray
        Count sums with equal shapes. Each numerator is at most its denominator.

    Returns
    -------
    numpy.ndarray
        Count ratios with the common count shape. Zero divided by zero is NaN.

    Raises
    ------
    ValueError
        If a count sum is not finite. The counts are then outside the supported numeric domain.

    Notes
    -----
    A zero denominator means that the metric has no participating samples, so the ratio is
    undefined. An infinite sum would give a wrong ratio, such as 0 or NaN, instead of a signal.
    """
    if not (np.all(np.isfinite(numerator)) and np.all(np.isfinite(denominator))):
        raise ValueError(f"{name} count sums are not finite; the counts are outside the domain")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(numerator / denominator, dtype=np.float64)


def _matthews_correlation(
    tp: FloatArray, tn: FloatArray, fp: FloatArray, fn: FloatArray
) -> FloatArray:
    """Calculate the Matthews correlation coefficient from bounded square-root ratios.

    Parameters
    ----------
    tp, tn, fp, fn : numpy.ndarray
        True-positive, true-negative, false-positive, and false-negative count sums with
        equal shapes. Each entry is finite and nonnegative, and each marginal sum, such as
        ``tp + fp``, is finite. Counts can be fractional.

    Returns
    -------
    numpy.ndarray
        Matthews correlation coefficient (MCC) with the common count shape, in ``[-1, 1]``
        up to rounding. NaN where one of the four marginal sums is zero.

    Notes
    -----
    The marginal roots are ``pp = sqrt(tp + fp)``, ``ap = sqrt(tp + fn)``,
    ``an = sqrt(tn + fp)``, and ``pn = sqrt(tn + fn)``. The MCC is the difference of two
    products:

    ``positive = (sqrt(tp)/pp)*(sqrt(tp)/ap)*(sqrt(tn)/an)*(sqrt(tn)/pn)`` and
    ``negative = (sqrt(fp)/pp)*(sqrt(fn)/ap)*(sqrt(fp)/an)*(sqrt(fn)/pn)``.

    In exact arithmetic ``positive - negative`` equals
    ``(tp*tn - fp*fn)/sqrt((tp + fp)*(tp + fn)*(tn + fp)*(tn + fn))``. Each factor lies in
    ``[0, 1]`` because each numerator count is part of its marginal sum. A product of such
    factors cannot overflow, and no partial product is smaller than its final term. So a
    tiny count beside a huge count is not lost, as it is when each count is first divided by
    the total. A zero marginal sum gives ``0/0 = NaN`` in each term. A term below the
    smallest subnormal number rounds to zero. Nearly equal terms lose relative accuracy when
    they are subtracted.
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
    """Calculate binary classification metrics from expected and predicted label arrays.

    Parameters
    ----------
    expected, predicted : array_like
        Equally shaped Boolean or finite numeric 0/1 label arrays.

    Returns
    -------
    ClassificationMetrics
        Metrics calculated from the counts of all array entries together. Undefined metrics
        are NaN.

    Raises
    ------
    ValueError
        As for :func:`confusion_matrix`.

    Notes
    -----
    Let ``tp``, ``tn``, ``fp``, and ``fn`` be the true/false positive and negative counts. The
    Matthews correlation coefficient is then:

    ``(tp*tn - fp*fn) / sqrt((tp+fp) * (tp+fn) * (tn+fp) * (tn+fn))``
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
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
    FloatArray | float,
]:
    """Calculate nine metrics from four counts or four classification membership arrays.

    Membership arrays reduce along the sample axis. Each ratio metric divides two count sums.
    The function returns the nine outputs listed under Returns, in that order.

    Parameters
    ----------
    false_positive, false_negative, true_positive, true_negative : object
        Either four finite nonnegative scalar counts or four identically shaped binary
        membership arrays. Scalar counts can be fractional, for example weighted counts.

    Returns
    -------
    accuracy, precision, recall, specificity, f1_score : float or numpy.ndarray
        Scalars for scalar-count input. Array inputs are summed over axis zero, preserving
        their remaining test dimensions.
    balanced_accuracy : float or numpy.ndarray
        ``(recall + specificity)/2``; NaN when recall or specificity is undefined.
    false_positive_rate, false_negative_rate : float or numpy.ndarray
        ``fp/(fp + tn)`` and ``fn/(fn + tp)``, equal to ``1 - specificity`` and
        ``1 - recall``.
    matthews_correlation : float or numpy.ndarray
        Matthews correlation coefficient (MCC) in ``[-1, 1]``; NaN when one of its four
        marginal sums is zero.

    Raises
    ------
    ValueError
        If the inputs are invalid, or if a count sum is not finite. The message names the
        metric. Such counts are outside the supported numeric domain of this module.

    Notes
    -----
    Four scalar nonnegative counts produce scalar metrics. Four identically shaped binary arrays
    are reduced along their first axis, preserving one metric value per remaining test column.
    With tp, tn, fp, and fn the true/false positive and negative counts:

    - accuracy is (tp + tn)/(tp + tn + fp + fn);
    - precision is tp/(tp + fp);
    - recall is tp/(tp + fn);
    - specificity is tn/(tn + fp);
    - the F1 score is 2*tp/(2*tp + fp + fn).

    Scaling all counts by the same positive factor leaves these ratios unchanged. A zero
    denominator returns NaN, because the metric then has no participating samples.

    The MCC is ``(tp*tn - fp*fn)/sqrt((tp + fp)*(tp + fn)*(tn + fp)*(tn + fn))``. It is the
    correlation coefficient of the actual and the predicted labels: +1 for a perfect
    prediction, 0 for a prediction no better than chance, and -1 for a reversed one.
    Balanced accuracy and the MCC summarize imbalanced labels: a classifier that predicts only
    the majority class can have a high accuracy, but its balanced accuracy is 0.5.

    The function evaluates the MCC in a factored form. With the marginal roots
    ``pp = sqrt(tp + fp)``, ``ap = sqrt(tp + fn)``, ``an = sqrt(tn + fp)``, and
    ``pn = sqrt(tn + fn)``, it divides each numerator root by one marginal root before it
    multiplies:

    ``MCC = (sqrt(tp)/pp)*(sqrt(tp)/ap)*(sqrt(tn)/an)*(sqrt(tn)/pn)
    - (sqrt(fp)/pp)*(sqrt(fn)/ap)*(sqrt(fp)/an)*(sqrt(fn)/pn)``.

    In exact arithmetic this equals the formula above. Each factor lies in ``[0, 1]``, so no
    product can overflow for large weighted counts. No partial product is smaller than its
    final term, so a tiny count beside a huge count keeps its value: ``tp = 1e-308``,
    ``tn = 4.49e307``, and ``fp = fn = 0`` give MCC 1. A zero marginal sum gives ``0/0``, so
    the MCC is NaN when one marginal sum is zero. Limits: a term below the smallest subnormal
    number rounds to zero, and two nearly equal terms lose relative accuracy when they are
    subtracted, as in the plain formula. The result lies in ``[-1, 1]`` up to rounding and is
    not clamped.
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
