"""Sample, evaluate, and classify two-variable projections for plots and X-Ray sessions.

Apply quantity activation and evaluate projection samples in batches.
Preserve sample alignment for normalized deficits and supported numeric metadata.

Notes
-----
Active masks disable selected performance columns. Bounded batches limit library-owned
temporary arrays while preserving sample order.
``evaluate_projection_pair`` holds the one projection contract that
:func:`designopt.sso.plotting.evaluate_selective_projection` and the X-Ray session use.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal, NamedTuple

import numpy as np

from designopt.core import DeficitScoringPolicy, DesignEvaluator
from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    read_only_array,
)

from ._xray_types import XRayEvaluationCancelledError
from .evaluation import evaluate, label_evaluation
from .models import Box, DesignEvaluation, RequirementSpace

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
        _raise_if_cancelled(cancel_requested)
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


class ProjectionPairEvaluation(NamedTuple):
    """Hold the samples, evaluation, and row diagnostics of one projection pair.

    Every array has one entry or one row per sample. ``requirement_violated`` is a one-based
    performance column index; zero means no ordinary violation. The two masks have one entry
    per effective deficit column, including model-validity columns.
    """

    samples: FloatArray
    evaluation: DesignEvaluation
    score: FloatArray
    is_good: BoolArray
    is_feasible: BoolArray
    requirement_violated: IntArray
    model_rejected: BoolArray
    performance_active: BoolArray
    physical_feasibility_active: BoolArray


def evaluate_projection_pair(
    evaluator: DesignEvaluator | Callable[..., object],
    solution_box: Box,
    design_space: Box,
    pair: tuple[int, int],
    number_samples: int,
    rng: np.random.Generator,
    *,
    batch_size: int,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    performance_active: object | None = None,
    physical_feasibility_active: object | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    physical_scoring: DeficitScoringPolicy | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    admit_channels: Callable[[Mapping[str, tuple[int, np.dtype[Any]]]], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> ProjectionPairEvaluation:
    """Sample, evaluate, and classify one two-variable projection.

    Sample the two ``pair`` coordinates over the design space and every other coordinate
    inside the solution box. Evaluate the rows in batches of at most ``batch_size``.
    Then label performance, physical feasibility, model rejection, and the performance
    requirement that colors each bad row.

    The default sampler draws uniform rows from ``rng``. A custom sampler is called as
    ``sampling_method(projection_box, number_samples, rng, **sampling_options)``. It must
    return a finite real ``(number_samples, n_variables)`` array inside the projection box.

    Notes
    -----
    A row is model rejected when a deficit is positive infinity, or when a model-validity
    requirement is positive. Model-validity requirements are the deficit columns after the
    ordinary requirement columns that the metadata entries ``raw_performance_deficit`` and
    ``raw_physical_feasibility_deficit`` declare. ``FastForwardEvaluator`` and
    ``MultiFidelityEvaluator`` append such a column for a surrogate prediction outside its
    trusted range. A rejected row has no ordinary violation index, because its model result
    is unavailable rather than a finite requirement violation.

    Active masks replace inactive finite deficits with negative infinity, the neutral value.
    A mask that matches only the ordinary columns keeps every validity column active.
    Positive infinity stays, so a mask cannot hide a rejection.
    The worst criterion selects the largest active performance deficit. The random criterion
    draws one violated active column from ``rng`` for each bad row, so it advances ``rng``.
    """
    lower = solution_box.lower.copy()
    upper = solution_box.upper.copy()
    lower[list(pair)] = design_space.lower[list(pair)]
    upper[list(pair)] = design_space.upper[list(pair)]
    if sampling_method is None:
        samples = rng.uniform(lower, upper, (number_samples, design_space.dimension))
    else:
        projection_box = Box(lower, upper)
        samples = as_float_array(
            sampling_method(projection_box, number_samples, rng, **dict(sampling_options or {})),
            name="sampling_method samples",
            ndim=2,
        )
        if samples.shape != (number_samples, design_space.dimension) or np.any(
            ~np.isfinite(samples)
        ):
            raise ValueError("sampling_method must return the requested finite sample-major array")
        if np.any(samples < projection_box.lower) or np.any(samples > projection_box.upper):
            raise ValueError("sampling_method samples must lie within projection bounds")
    evaluation = evaluate_projection_batches(
        evaluator,
        samples,
        batch_size=batch_size,
        admit_channels=admit_channels,
        cancel_requested=cancel_requested,
    )

    performance = np.asarray(evaluation.performance_deficit, dtype=np.float64)
    physical = np.asarray(evaluation.physical_feasibility_deficit, dtype=np.float64)
    model_rejected = evaluation.model_rejected.copy()
    masks: list[BoolArray] = []
    for deficits, raw_name, active, mask_name in (
        (performance, "raw_performance_deficit", performance_active, "performance_active"),
        (
            physical,
            "raw_physical_feasibility_deficit",
            physical_feasibility_active,
            "physical_feasibility_active",
        ),
    ):
        metadata = evaluation.metadata
        raw = (
            metadata.get(raw_name)
            if isinstance(metadata, Mapping)
            else getattr(metadata, raw_name, None)
        )
        ordinary_width = deficits.shape[1] if raw is None else np.asarray(raw).shape[1]
        model_rejected |= np.any(deficits[:, ordinary_width:] > 0.0, axis=1)
        if active is not None and np.asarray(active).size == ordinary_width < deficits.shape[1]:
            active = np.r_[
                _active_requirement_mask(active, ordinary_width, mask_name),
                np.ones(deficits.shape[1] - ordinary_width, dtype=bool),
            ]
        masks.append(_active_requirement_mask(active, deficits.shape[1], mask_name))
    performance_mask, physical_mask = masks
    active_performance = performance.copy()
    active_performance[(~performance_mask) & (performance != np.inf)] = -np.inf
    active_physical = physical.copy()
    active_physical[(~physical_mask) & (physical != np.inf)] = -np.inf
    labels = label_evaluation(
        DesignEvaluation(active_performance, active_physical),
        requirement_space,
        performance_scoring=performance_scoring,
        physical_scoring=physical_scoring,
    )

    requirement_violated = np.zeros(samples.shape[0], dtype=np.int64)
    bad_indices = np.flatnonzero(~labels.is_good_performance)
    if bad_indices.size:
        if marker_colors_criterion == "worst":
            requirement_violated[bad_indices] = (
                np.argmax(active_performance[bad_indices], axis=1) + 1
            )
        else:
            for index in bad_indices:
                violated = np.flatnonzero(active_performance[index] > 0.0)
                requirement_violated[index] = int(rng.choice(violated)) + 1
    requirement_violated[model_rejected] = 0
    return ProjectionPairEvaluation(
        samples,
        evaluation,
        labels.score,
        labels.is_good_performance,
        labels.is_physically_feasible,
        requirement_violated,
        model_rejected,
        performance_mask,
        physical_mask,
    )


def _raise_if_cancelled(cancel_requested: Callable[[], bool] | None) -> None:
    """Raise XRayEvaluationCancelledError when the cancellation function returns True."""
    if cancel_requested is not None and cancel_requested():
        raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")


def _active_requirement_mask(value: object | None, size: int, name: str) -> BoolArray:
    """Validate one optional active-requirement mask.

    ``None`` activates all ``size`` columns. Otherwise require a Boolean vector of length
    ``size``; raise ``ValueError`` for another type or length.
    """

    if value is None:
        return np.ones(size, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != (size,):
        raise ValueError(f"{name} must be a boolean vector matching the deficit columns")
    return np.asarray(mask, dtype=bool)
