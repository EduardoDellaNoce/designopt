"""Select Gaussian process families with explicit validation partitions and scoring.

Fit on training partitions and predict held-out rows in their original order.
Minimize the configured loss in original response units.
Default partitions and scores remain deterministic and unweighted.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.surrogate.model_protocols import _real_numeric_array

type SelectionScorer = Callable[..., float]
type SelectionSplitter = Callable[[FloatArray, FloatArray], Sequence[tuple[np.ndarray, np.ndarray]]]


@dataclass(frozen=True, slots=True, eq=False)
class ModelSelectionPolicy(ImmutableArrayRecord):
    """Choose native Gaussian process (GP) validation partitions and an original-unit loss.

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
        Receives complete original-order true and out-of-fold predicted measures
        and scoring_options. Returns one finite scalar loss, minimized by search.
    scoring_options : mapping, optional
        Keyword options for the scorer.
    sample_weights, output_weights : ndarray, optional
        Nonnegative weights for default mean squared error (MSE) across observations and outputs.
        Explicit scorer owns its own weighting through scoring_options.

    Notes
    -----
    Omission preserves deterministic modulo folds and uniformly weighted raw
    MSE. Partition/splitter and custom scoring are validated before candidate
    fitting; callback errors propagate as configuration or data errors.

    Keep grouped observations in the same held-out fold. Reconstruct predictions in
    original row order before scoring, so observation and output weights remain aligned.
    """

    partition: object | None = None
    splitter: SelectionSplitter | None = None
    scorer: SelectionScorer | None = None
    scoring_options: Mapping[str, object] = field(default_factory=dict)
    sample_weights: FloatArray | None = None
    output_weights: FloatArray | None = None

    def __post_init__(self) -> None:
        if self.partition is not None and self.splitter is not None:
            raise ValueError("model_selection partition and splitter are mutually exclusive")
        if self.scorer is None and self.scoring_options:
            raise ValueError("scoring_options require a model_selection scorer")
        ImmutableArrayRecord.__post_init__(self)

    def splits(
        self, x: FloatArray, y: FloatArray, folds: int
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Return validated row partitions with complete out-of-fold coverage.

        Parameters
        ----------
        x, y : ndarray
            Accepted finite sample-major training data.
        folds : int
            Default deterministic fold count when no partition is supplied.

        Returns
        -------
        tuple
            Training/validation integer indices in accepted observation order.

        Raises
        ------
        ValueError
            If groups, row indices, separation, or validation coverage is invalid.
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
            Finite minimized loss.

        Raises
        ------
        ValueError
            If weights or callback loss violate the declared scoring contract.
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
                self.scorer(true, predicted, **dict(self.scoring_options)), "model_selection score"
            )
            if value.ndim != 0 or not np.isfinite(value):
                raise ValueError("model_selection scorer must return a finite scalar")
            return float(value)
        weights = []
        for source, length, name in (
            (self.sample_weights, true.shape[0], "sample_weights"),
            (self.output_weights, true.shape[1], "output_weights"),
        ):
            values = np.ones(length) if source is None else _real_numeric_array(source, name)
            if (
                values.shape != (length,)
                or np.any(~np.isfinite(values))
                or np.any(values < 0)
                or not np.any(values > 0)
            ):
                raise ValueError(
                    f"model_selection {name} must be aligned nonnegative finite weights"
                )
            scaled = values / np.max(values)
            weights.append(scaled / np.sum(scaled))
        with np.errstate(over="ignore", invalid="ignore"):
            rows, outputs = weights[0] > 0, weights[1] > 0
            residual = true[np.ix_(rows, outputs)] - predicted[np.ix_(rows, outputs)]
            loss = float(weights[0][rows] @ (residual**2) @ weights[1][outputs])
        if not np.isfinite(loss):
            raise ValueError("model_selection loss must be finite")
        return loss
