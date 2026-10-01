"""QOI activation for evaluators that already return normalized deficits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord

from .evaluation import DesignEvaluator, evaluate
from .models import DesignEvaluation


@dataclass(frozen=True, slots=True)
class QoiMaskEvaluator(ImmutableArrayRecord):
    """Apply positional QOI activation without inferring new measure limits.

    An empty mask permits unnamed deficit columns. A nonempty QOI schema must
    match the evaluator width. The underlying evaluator remains caller-owned.
    """

    evaluator: DesignEvaluator
    active: np.ndarray

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return aligned deficits with inactive performance columns disabled."""
        result = evaluate(self.evaluator, samples)
        if self.active.size == 0:
            return result
        raw_deficit = (
            result.metadata.get("raw_performance_deficit")
            if isinstance(result.metadata, Mapping)
            else getattr(result.metadata, "raw_performance_deficit", None)
        )
        raw_width = None if raw_deficit is None else np.asarray(raw_deficit).shape[1]
        if (
            result.performance_deficit.shape[1] != self.active.size
            and raw_width != self.active.size
        ):
            raise ValueError("QOI schema must match evaluator performance deficit columns")
        performance = result.performance_deficit.copy()
        performance[:, np.flatnonzero(~self.active)] = -np.inf
        return DesignEvaluation(performance, result.physical_feasibility_deficit, result.metadata)


def evaluate_projection_batches(
    evaluator: DesignEvaluator | Callable[..., object],
    samples: np.ndarray,
    *,
    batch_size: int,
) -> DesignEvaluation:
    """Evaluate row-wise projection channels in bounded, validated chunks.

    Each chunk is checked before concatenation. Named raw numeric channels
    retain row association; arbitrary callback output remains an ordered tuple
    associated with chunk lengths. Batch-dependent collaborator arithmetic is
    outside the row-wise projection contract.
    """
    pieces: list[DesignEvaluation] = []
    raw: dict[str, list[np.ndarray | None]] = {
        name: []
        for name in (
            "performance_measure",
            "physical_feasibility_measure",
            "raw_performance_deficit",
            "raw_physical_feasibility_deficit",
            "performance_prediction_range_valid",
            "physical_prediction_range_valid",
            "performance_normalization_factor",
            "physical_feasibility_normalization_factor",
        )
    }
    expected_widths: tuple[int, int] | None = None
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        result = evaluate(evaluator, chunk)
        widths = (result.performance_deficit.shape[1], result.physical_feasibility_deficit.shape[1])
        if expected_widths is not None and widths != expected_widths:
            raise ValueError("projection batch deficit schema must remain consistent")
        expected_widths = widths
        metadata = result.metadata
        for name, values in raw.items():
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is None:
                values.append(None)
                continue
            array = np.asarray(value)
            if array.dtype.kind not in "biuf":
                raise ValueError(f"projection batch {name} must contain real numeric values")
            if "normalization_factor" in name:
                width = (
                    array.shape[-1]
                    if array.ndim
                    else (widths[1] if name.startswith("physical") else widths[0])
                )
                array = np.broadcast_to(array, (len(chunk), width))
            if array.ndim == 1 and name.endswith("range_valid"):
                array = array[:, None]
            if array.ndim != 2 or array.shape[0] != len(chunk):
                raise ValueError(f"projection batch {name} must align with sample rows")
            values.append(array)
        pieces.append(result)
    if len(pieces) == 1:
        return pieces[0]
    metadata_result: dict[str, object] = {}
    for name, values in raw.items():
        if all(value is None for value in values):
            continue
        if any(value is None for value in values):
            raise ValueError(f"projection batch {name} availability must remain consistent")
        channel_widths = {value.shape[1] for value in values if value is not None}
        if len(channel_widths) != 1:
            raise ValueError(f"projection batch {name} schema must remain consistent")
        metadata_result[name] = np.concatenate([value for value in values if value is not None])
    metadata_result["chunk_lengths"] = tuple(piece.performance_deficit.shape[0] for piece in pieces)
    metadata_result["bottom_up_mapping_output"] = tuple(
        piece.metadata.get("bottom_up_mapping_output")
        if isinstance(piece.metadata, Mapping)
        else getattr(piece.metadata, "bottom_up_mapping_output", None)
        for piece in pieces
    )
    return DesignEvaluation(
        np.concatenate([piece.performance_deficit for piece in pieces]),
        np.concatenate([piece.physical_feasibility_deficit for piece in pieces]),
        metadata_result,
    )
