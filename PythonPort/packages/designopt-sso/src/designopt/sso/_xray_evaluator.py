"""QOI activation for evaluators that already return normalized deficits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord, read_only_array

from .evaluation import DesignEvaluator, evaluate
from .models import DesignEvaluation

KNOWN_NUMERIC_CHANNELS = (
    "performance_measure",
    "physical_feasibility_measure",
    "raw_performance_deficit",
    "raw_physical_feasibility_deficit",
    "performance_prediction_range_valid",
    "physical_prediction_range_valid",
    "performance_normalization_factor",
    "physical_feasibility_normalization_factor",
)


@dataclass(frozen=True, slots=True, eq=False)
class QoiMaskEvaluator(ImmutableArrayRecord):
    """Apply positional QOI activation without inferring new measure limits.

    An empty mask permits unnamed deficit columns. A nonempty QOI schema must
    match the evaluator width. The underlying evaluator remains caller-owned.
    """

    evaluator: DesignEvaluator = field(metadata={"immutable": "opaque"})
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
    admit_channels: Callable[[Mapping[str, tuple[int, int]]], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> DesignEvaluation:
    """Evaluate row-wise projection channels in bounded, validated chunks.

    Each chunk is checked before concatenation. Named raw numeric channels
    retain row association; arbitrary callback output remains an ordered tuple
    associated with chunk lengths. Batch-dependent collaborator arithmetic is
    outside the row-wise projection contract.
    """
    pieces: list[DesignEvaluation] = []
    raw: dict[str, list[np.ndarray | None]] = {name: [] for name in KNOWN_NUMERIC_CHANNELS}
    expected_widths: tuple[int, int] | None = None
    for start in range(0, len(samples), batch_size):
        if cancel_requested is not None and cancel_requested():
            from ._xray_types import XRayEvaluationCancelledError

            raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")
        chunk = samples[start : start + batch_size]
        result = evaluate(evaluator, chunk)
        widths = (result.performance_deficit.shape[1], result.physical_feasibility_deficit.shape[1])
        if expected_widths is not None and widths != expected_widths:
            raise ValueError("projection batch deficit schema must remain consistent")
        expected_widths = widths
        metadata = result.metadata
        schema = {
            "performance_deficit": (widths[0], result.performance_deficit.dtype.itemsize),
            "physical_feasibility_deficit": (
                widths[1],
                result.physical_feasibility_deficit.dtype.itemsize,
            ),
        }
        chunk_raw: dict[str, np.ndarray | None] = {}
        for name in raw:
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is None:
                chunk_raw[name] = None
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
            chunk_raw[name] = array
            schema[name] = (array.shape[1], array.dtype.itemsize)
        if admit_channels is not None:
            admit_channels(schema)
        owned_raw = {
            name: None if value is None else read_only_array(value)
            for name, value in chunk_raw.items()
        }
        for name, value in owned_raw.items():
            raw[name].append(value)
        if isinstance(metadata, Mapping):
            normalized_metadata: object = {
                **metadata,
                **{name: value for name, value in owned_raw.items() if value is not None},
            }
        elif is_dataclass(metadata) and not isinstance(metadata, type):
            declared = {item.name for item in fields(metadata)}
            normalized_metadata = replace(
                metadata,
                **{
                    name: value
                    for name, value in owned_raw.items()
                    if name in declared and value is not None
                },
            )
        else:
            normalized_metadata = metadata
        pieces.append(
            DesignEvaluation(
                result.performance_deficit,
                result.physical_feasibility_deficit,
                normalized_metadata,
            )
        )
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
