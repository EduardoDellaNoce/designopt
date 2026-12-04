# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validation partitions and losses for the family selection of the Gaussian process.

:class:`~designoptpy.surrogate.GaussianProcessSurrogate` selects its kernel and basis
families by cross-validation. :class:`ModelSelectionPolicy` decides how the rows are split
and how the predictions are scored.

Cross-validation splits the training rows into validation folds. A validation fold is a
group of rows withheld from one fit. The model fitted on the other rows predicts them: these
are out-of-fold predictions. Every row receives exactly one out-of-fold prediction. A loss is
a scalar measure of the prediction error of all out-of-fold predictions, in original response
units. The search selects the smallest loss.

Modulo folds assign the rows cyclically by index: row ``i`` joins fold ``i % k``. They are
deterministic: the same inputs give the same folds.

A partition gives each row a group label, and each group forms one fold. Related rows that
share a label are withheld together, so a fit does not predict a row from related rows that it
saw.

The policy reassembles the out-of-fold predictions in original row order before scoring, so
observation weights stay aligned with their rows. The Gaussian process selects the families of
each output separately and scores one output at a time. A weight across outputs would not
change any selection, so the policy has none.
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
    """Validation partitions and loss of the Gaussian-process family selection.

    The default policy uses modulo folds and the unweighted mean squared error (MSE). The
    record stores snapshots of its fields (see
    :class:`~designoptpy.core.arrays.ImmutableArrayRecord`); the callables stay shared.

    Parameters
    ----------
    partition : array_like of shape (n_samples,) or None, default=None
        Group label of each accepted row, with at least two distinct labels. Each group forms
        one fold. None with no ``splitter`` selects modulo folds.
    splitter : callable or None, default=None
        Called as ``splitter(x, y)`` with copies of the accepted designs and responses. Returns
        a sequence of ``(training_indices, validation_indices)`` pairs; :meth:`splits` states
        the rules. None selects ``partition`` or modulo folds.
    scorer : callable or None, default=None
        Called as ``scorer(true, predicted, **score_options)`` with the observed responses
        and the out-of-fold predictions of one output, each of shape ``(n_samples, 1)`` in
        original row order. Returns a finite real scalar
        loss; smaller is better. None selects the weighted MSE of :meth:`score`.
    score_options : mapping, default={}
        Keyword options of ``scorer``.
    sample_weight : ndarray of shape (n_samples,) or None, default=None
        Nonnegative finite weights of the accepted rows for the default MSE, with a positive
        entry. None gives equal weights. A ``scorer`` ignores it; pass its weights through
        ``score_options``.

    Raises
    ------
    ValueError
        If both ``partition`` and ``splitter`` are given, or ``score_options`` is given
        without a ``scorer``.

    Notes
    -----
    ``partition`` and ``sample_weight`` align with the accepted rows of one fit. Configure a
    new policy when the rows change.
    """

    partition: ArrayLike | None = None
    splitter: SelectionSplitter | None = None
    scorer: SelectionScorer | None = None
    score_options: Mapping[str, object] = field(default_factory=dict)
    sample_weight: FloatArray | None = None

    def __post_init__(self) -> None:
        """Check that the split and score options are not ambiguous, then store snapshots."""
        if self.partition is not None and self.splitter is not None:
            raise ValueError("model_selection partition and splitter are mutually exclusive")
        if self.scorer is None and self.score_options:
            raise ValueError("score_options require a model_selection scorer")
        ImmutableArrayRecord.__post_init__(self)

    def splits(
        self, x: FloatArray, y: FloatArray, folds: int
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Return the validated (training, validation) index pairs.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_dimensions)
            Accepted finite training designs.
        y : ndarray of shape (n_samples, n_outputs)
            Accepted finite training responses.
        folds : int
            Number of modulo folds, at least 2. Used only without ``partition`` and
            ``splitter``.

        Returns
        -------
        tuple of (ndarray, ndarray)
            At least two pairs of int64 index vectors. Every row appears in exactly one
            validation vector. Without ``splitter``, the indices ascend and the pairs follow
            the sorted labels.

        Raises
        ------
        ValueError
            If ``partition`` does not have one label per row or has fewer than two labels.
            If an index vector is not one-dimensional, empty, not of integer type (a Boolean
            mask is rejected), out of range, or holds a repeated index. If a training and a
            validation vector share a row. If there are fewer than two pairs or a row is not
            validated exactly once. Errors of ``splitter`` propagate unchanged.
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
        """Return the loss of complete out-of-fold predictions.

        Parameters
        ----------
        true, predicted : ndarray of shape (n_samples, n_outputs)
            Observed responses and their out-of-fold predictions, finite, in original row
            order. The Gaussian process passes one output column.

        Returns
        -------
        float
            Finite loss; smaller is better. The default MSE is nonnegative.

        Raises
        ------
        ValueError
            If the matrices are not real, two-dimensional, finite, and of equal shape. If
            ``scorer`` does not return a finite real scalar. If ``sample_weight`` is not
            aligned, finite, and nonnegative with a positive entry. If the default loss
            overflows. Errors of ``scorer`` propagate unchanged.

        Notes
        -----
        The default loss is ``sum_i a_i * sum_j (true_ij - predicted_ij)**2 / n_outputs``.
        The row weights ``a`` are ``sample_weight`` normalized to sum to one, so the loss is
        a weighted mean of squared errors. Rows with zero weight do not enter the sum.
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
