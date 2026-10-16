"""Apply quantity activation and evaluate projection samples in batches.

Preserve sample alignment for normalized deficits and supported numeric metadata.

Notes
-----
Active masks disable selected performance columns. Bounded batches limit library-owned
temporary arrays while preserving sample order.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

import numpy as np

from designopt.core import DesignEvaluator
from designopt.core.arrays import ImmutableArrayRecord, read_only_array

from .evaluation import evaluate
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
    """Disable inactive quantity of interest deficit columns.

    An empty active mask leaves the evaluation unchanged. A declared mask must match the
    performance or raw performance width.

    This wrapper changes how an existing evaluator supplies performance deficits. A wrapper that
    adapts an existing interface is an adapter.

    Notes
    -----
    Columns correspond to declared quantities by position. Setting inactive deficits to
    negative infinity removes their ordinary requirement violations. Preserve positive
    infinity because it rejects an invalid model row independently of activation.
    The underlying evaluator remains caller owned. This adapter does not infer or change
    measure limits.
    """

    evaluator: DesignEvaluator = field(metadata={"immutable": "opaque"})
    active: np.ndarray

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return evaluation data with inactive performance columns disabled.

        Evaluate the sample rows first. Preserve physical feasibility deficits and metadata.
        Reject a mask that does not match the declared width.

        Notes
        -----
        Copy performance deficits and set inactive finite positions to negative infinity.
        Preserve positive-infinity rejection signals. Appended model validity columns remain
        outside the declared activation mask.
        """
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
        rejected_entries = np.isposinf(performance)
        performance[:, np.flatnonzero(~self.active)] = -np.inf
        performance[rejected_entries] = np.inf
        return DesignEvaluation(performance, result.physical_feasibility_deficit, result.metadata)


def evaluate_projection_batches(
    evaluator: DesignEvaluator | Callable[..., object],
    samples: np.ndarray,
    *,
    batch_size: int,
    admit_channels: Callable[[Mapping[str, tuple[int, np.dtype[Any]]]], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> DesignEvaluation:
    """Evaluate sample rows in bounded batches and combine aligned results.

    Require consistent deficit widths and supported numeric metadata across batches. Check
    cancellation before each batch.
    Call admit_channels with each validated numeric schema before retaining its arrays.
    Return one aligned DesignEvaluation.
    A channel is a named output array, such as raw performance, physical measures, or normalization
    factors.
    Its schema specifies column count and element data type. Every channel must align with sample
    rows.

    A normalization row can apply to every sample row. Repeating compatible length-one axes during
    array operations is broadcasting.

    Notes
    -----
    Copy supported numeric channels into read-only arrays. Broadcast normalization factors
    to sample rows and normalize validity columns.
    Concatenate numeric channels in sample order. Preserve arbitrary mapping outputs as a
    tuple associated with chunk lengths.
    If only one batch is evaluated, retain its metadata representation. Batch-dependent
    evaluator arithmetic is outside the input and result rules for one design per row.
    """
    pieces: list[DesignEvaluation] = []
    raw: dict[str, list[np.ndarray | None]] = {name: [] for name in KNOWN_NUMERIC_CHANNELS}
    expected_widths: tuple[int, int] | None = None
    expected_schema: dict[str, tuple[int, np.dtype[Any]]] | None = None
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
            "performance_deficit": (widths[0], result.performance_deficit.dtype),
            "physical_feasibility_deficit": (
                widths[1],
                result.physical_feasibility_deficit.dtype,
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
            schema[name] = (array.shape[1], array.dtype)
        if expected_schema is not None and schema != expected_schema:
            raise ValueError("projection batch numeric channel schema must remain consistent")
        expected_schema = schema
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
