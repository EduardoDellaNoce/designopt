# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select Gaussian process families with explicit validation partitions and scoring.

The module fits on training partitions and predicts held-out rows in their original order.
It minimizes the configured loss in original response units.
Default partitions and scores are deterministic (reproducible for the same inputs) and
unweighted.

A validation fold is a group of observations withheld from fitting and then used to
assess the model. Repeating this with different withheld folds is cross-validation.
A loss is a scalar measure of prediction error; smaller values receive priority during
selection.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.surrogate.model_protocols import _real_numeric_array

type SelectionScorer = Callable[..., float]
type SelectionSplitter = Callable[[FloatArray, FloatArray], Sequence[tuple[np.ndarray, np.ndarray]]]


@dataclass(frozen=True, slots=True, eq=False)
class ModelSelectionPolicy(ImmutableArrayRecord):
    """Choose built-in Gaussian process (GP) validation partitions and an original-unit loss.

    Parameters
    ----------
    partition : array_like, optional
        One group/fold label per accepted finite observation. Each label is held
        out as a whole, retaining related observations together.
    splitter : callable, optional
        Alternative returning disjoint nonempty (training_indices,
        validation_indices) pairs for accepted designs and measures. Validation
        rows must cover every observation exactly once.
    scorer : callable, optional
        Receives complete original-order true and out-of-fold predicted measures of
        the selected output, each of shape ``(n_samples, 1)``, and score_options.
        Returns one finite scalar loss, minimized by search.
    score_options : mapping, optional
        Keyword options for the scorer.
    sample_weight : ndarray, optional
        Nonnegative observation weights for the default mean squared error (MSE).
        Explicit scorer owns its own weighting through score_options.

    Raises
    ------
    ValueError
        If both ``partition`` and ``splitter`` are supplied, or ``score_options`` is
        supplied without a ``scorer``.

    Notes
    -----
    Without a partition, splitter, or scorer, the policy uses deterministic
    (reproducible for the same inputs) modulo folds and the uniformly weighted raw MSE.
    Partition/splitter and custom scoring are validated before candidate fitting;
    callback errors propagate as configuration or data errors.

    The Gaussian process selects the families of each output separately, so the policy
    scores one output at a time. A weight across outputs would not change any
    selection, so the policy has none.

    The policy keeps grouped observations in the same held-out fold. It reconstructs
    predictions in original row order before scoring, so observation weights remain
    aligned.

    A fold is a group of observations withheld from fitting and then used to assess the
    model. Comparing results across these fits is cross-validation.
    An out-of-fold prediction comes from a model trained without that observation's
    fold.
    Modulo folds assign rows cyclically by their indices. A scorer is a function that
    calculates a scalar prediction-error loss.
    Option mappings store names as keys and their values as settings.
    """

    partition: ArrayLike | None = None
    splitter: SelectionSplitter | None = None
    scorer: SelectionScorer | None = None
    score_options: Mapping[str, object] = field(default_factory=dict)
    sample_weight: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate model-selection routing and freeze its metadata.

        No call-time inputs.

        The method reads the optional ``partition``, ``splitter``, ``scorer``, and
        ``score_options``. A fixed partition and a splitter are mutually exclusive.
        Scoring options require a scorer. The method copies retained data into read-only
        storage. This check prevents ambiguous validation routing; it does not execute a
        split or estimate generalization error.

        Returns
        -------
        None
            No return value.
        """
        if self.partition is not None and self.splitter is not None:
            raise ValueError("model_selection partition and splitter are mutually exclusive")
        if self.scorer is None and self.score_options:
            raise ValueError("score_options require a model_selection scorer")
        ImmutableArrayRecord.__post_init__(self)

    def splits(
        self, x: FloatArray, y: FloatArray, folds: int
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Return validated row partitions with complete out-of-fold coverage.

        Parameters
        ----------
        x, y : ndarray
            Accepted finite sample-major (one row per sample) training data. A splitter
            receives copies.
        folds : int
            Fold count of the default modulo partition, used when neither a partition nor
            a splitter is supplied. Row ``i`` joins fold ``i % folds``, so the default is
            deterministic (reproducible for the same inputs). At least 2.

        Returns
        -------
        tuple
            At least two (training, validation) pairs of int64 index vectors in accepted
            observation order. Every row appears in exactly one validation vector.

        Raises
        ------
        ValueError
            If groups, row indices, separation, or validation coverage is invalid.

        Notes
        -----
        Each validation fold is withheld from its corresponding training fit.
        Out-of-fold coverage means every observation receives a prediction from a fit
        that excluded that observation.
        """
        rows = x.shape[0]
        if self.splitter is not None:
            raw = self.splitter(x.copy(), y.copy())
        else:
            groups = (
                np.arange(rows) % folds if self.partition is None else np.asarray(self.partition)
            )
            if groups.ndim != 1 or groups.shape[0] != rows:
                raise ValueError("model_selection partition must match accepted rows")
            labels = np.unique(groups)
            if labels.size < 2:
                raise ValueError("model_selection partition must contain at least two groups")
            raw = [
                (np.flatnonzero(groups != label), np.flatnonzero(groups == label))
                for label in labels
            ]
        result = []
        coverage = np.zeros(rows, dtype=np.int64)
        for training, validation in raw:
            parts = []
            for indices in (training, validation):
                values = np.asarray(indices)
                if (
                    values.ndim != 1
                    or values.size == 0
                    or not np.issubdtype(values.dtype, np.integer)
                    or np.any(values < 0)
                    or np.any(values >= rows)
                    or np.unique(values).size != values.size
                ):
                    raise ValueError(
                        "model_selection indices must be unique nonempty in-range integers"
                    )
                parts.append(values.astype(np.int64))
            if np.intersect1d(parts[0], parts[1]).size:
                raise ValueError("model_selection training and validation rows must be disjoint")
            coverage[parts[1]] += 1
            result.append((parts[0], parts[1]))
        if len(result) < 2 or np.any(coverage != 1):
            raise ValueError("model_selection validation must cover every row exactly once")
        return tuple(result)

    def score(self, true: FloatArray, predicted: FloatArray) -> float:
        """Score complete out-of-fold predictions with the selected loss policy.

        Parameters
        ----------
        true, predicted : ndarray of shape (n_samples, n_outputs)
            Original-order observed measures and their out-of-fold predictions.

        Returns
        -------
        float
            Finite loss; smaller is better. The default MSE is nonnegative.

        Raises
        ------
        ValueError
            If the matrices are not finite and aligned. If the weight vector is
            misaligned, negative, non-finite, or all zero. If the loss is not a finite
            scalar.

        Notes
        -----
        A loss is a scalar measure of prediction error. An out-of-fold prediction
        excludes its observation from training.
        The default loss is ``sum_i sum_j a_i * (true_ij - predicted_ij)**2 / n_outputs``.
        The row weights ``a`` are normalized to sum to one, so the loss is a weighted mean
        of squared errors in original response units. Rows with zero weight do not enter
        the sum. The Gaussian process passes one output column, so ``n_outputs`` is 1.
        """
        true = _real_numeric_array(true, "model_selection true")
        predicted = _real_numeric_array(predicted, "model_selection predicted")
        if (
            true.ndim != 2
            or true.shape != predicted.shape
            or np.any(~np.isfinite(true))
            or np.any(~np.isfinite(predicted))
        ):
            raise ValueError("model_selection scoring requires finite aligned measure matrices")
        if self.scorer is not None:
            value = _real_numeric_array(
                self.scorer(true, predicted, **dict(self.score_options)), "model_selection score"
            )
            if value.ndim != 0 or not np.isfinite(value):
                raise ValueError("model_selection scorer must return a finite scalar")
            return float(value)
        rows = true.shape[0]
        values = (
            np.ones(rows)
            if self.sample_weight is None
            else _real_numeric_array(self.sample_weight, "sample_weight")
        )
        if (
            values.shape != (rows,)
            or np.any(~np.isfinite(values))
            or np.any(values < 0)
            or not np.any(values > 0)
        ):
            raise ValueError(
                "model_selection sample_weight must be aligned nonnegative finite weights"
            )
        scaled = values / np.max(values)
        weights = scaled / np.sum(scaled)
        with np.errstate(over="ignore", invalid="ignore"):
            effective = weights > 0
            residual = true[effective] - predicted[effective]
            loss = float(weights[effective] @ np.mean(residual**2, axis=1))
        if not np.isfinite(loss):
            raise ValueError("model_selection loss must be finite")
        return loss
