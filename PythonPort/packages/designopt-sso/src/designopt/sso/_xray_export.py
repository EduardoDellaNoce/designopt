"""Export and serialization capabilities for Box X-Ray sessions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import json
import uuid
from collections.abc import Iterable, Iterator, Mapping
from io import StringIO
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from ._xray_domain import XRayDomain
from ._xray_types import XRayOptimizationWorkPlan, XRayWorkPlan, _spreadsheet_safe_text
from .models import BoxOptimizationResult, BoxSsoOptions, DesignEvaluation, ProjectionEvaluation


class _ExportSession(Protocol):
    """Structural session view needed by serialization capabilities."""

    domain: XRayDomain
    projections: tuple[ProjectionEvaluation, ...]
    evaluation_data: tuple[object, ...]
    optimization: BoxOptimizationResult | None
    projection_revision: int | None
    optimization_revision: int | None
    projection_domain_identity: str | None
    optimization_domain_identity: str | None
    last_work_plan: XRayWorkPlan | None
    last_optimization_work_plan: XRayOptimizationWorkPlan | None
    projection_rng_state: Mapping[str, object] | None
    projection_evaluation_options: Mapping[str, object] | None

    def session_record(self) -> dict[str, object]:
        """Return portable JSON-compatible evidence metadata."""
        ...


def _session_record(session: _ExportSession) -> dict[str, object]:
    """Describe configuration and retained completion using tagged JSON values."""
    from dataclasses import asdict, fields

    domain = session.domain
    projection_current = (
        session.projection_domain_identity == domain.identity
        and session.projection_revision == domain.revision
    )
    return {
        "schema": "designopt.xray.session.v1",
        "domain_identity": domain.identity,
        "domain_revision": domain.revision,
        "variables": _portable_value([asdict(item) for item in domain.variables]),
        "quantities_of_interest": _portable_value(
            [asdict(item) for item in domain.quantities_of_interest]
        ),
        "parameters": _portable_value([asdict(item) for item in domain.parameters]),
        "sampling_method": _callback_record(domain.sampling_method),
        "sampling_options": _portable_value(domain.sampling_options),
        "number_samples_per_plot": _portable_value(domain.number_samples_per_plot),
        "optimization_options": _portable_value(
            {
                item.name: getattr(domain.optimization_options, item.name)
                for item in fields(domain.optimization_options)
            }
            if isinstance(domain.optimization_options, BoxSsoOptions)
            else domain.optimization_options
        ),
        "optimization_effective_options": _portable_value(
            None if session.optimization is None else session.optimization.options
        ),
        "optimization_completion": _optimization_completion(session),
        "optimization_initial_rng_state": _portable_value(
            None if session.optimization is None else session.optimization.initial_rng_state
        ),
        "projection_initial_rng_state": _portable_value(session.projection_rng_state),
        "projection_effective_options": _portable_value(session.projection_evaluation_options),
        "projection_work_plan": _portable_value(session.last_work_plan),
        "optimization_work_plan": _portable_value(session.last_optimization_work_plan),
        "performance_deficit_options": _portable_value(domain.performance_deficit_options),
        "physical_deficit_options": _portable_value(domain.physical_deficit_options),
        "physical_limits": _portable_value((domain.physical_lower, domain.physical_upper)),
        "requirement_limits_owner": "caller" if hasattr(domain.evaluator, "evaluate") else "domain",
        "model_reference": _callback_record(domain.evaluator),
        "mapping_auxiliary_output": _portable_value(
            [
                _metadata_channel(item, "bottom_up_mapping_output")
                for item in session.evaluation_data
            ]
        ),
        "selected_pairs": _portable_value(domain.desired_pairs),
        "completed_pairs": _portable_value([item.dimensions for item in session.projections]),
        "projection_rows": _projection_row_count(session),
        "projection_status": (
            "unavailable"
            if not session.projections
            else "current"
            if projection_current
            else "stale"
        ),
        "optimization_status": "unavailable"
        if session.optimization is None
        else (
            "current"
            if session.optimization_domain_identity == domain.identity
            and session.optimization_revision == domain.revision
            else "stale"
        ),
        "callback_provenance": "unverifiable_hidden_state",
        "hard_deadline_enforced": False,
        "raw_measures_available": [
            _metadata_channel(item, "performance_measure") is not None
            for item in session.evaluation_data
        ],
        "resource_limits": _portable_value(asdict(domain.resource_limits)),
        "marker_colors_criterion": domain.marker_colors_criterion,
    }


def _portable_value(
    value: object, _budget: dict[str, int] | None = None, _depth: int = 0
) -> object:
    """Tag unavailable and nonfinite numbers independently in portable records."""
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass

    budget = {"remaining": 4096} if _budget is None else _budget
    budget["remaining"] -= 1
    if _depth > 16 or budget["remaining"] < 0:
        return {"state": "omitted_resource_limit"}
    if value is None:
        return {"state": "unavailable"}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _portable_value(getattr(value, item.name), budget, _depth + 1)
            for item in fields(value)
            if not item.name.startswith("_")
        }
    if isinstance(value, Mapping):
        if len(value) > 1024:
            return {"state": "omitted_resource_limit", "element_count": len(value)}
        if any(len(str(key)) > 4096 for key in value):
            return {"state": "omitted_resource_limit", "reason": "mapping_key_length"}
        return {str(key): _portable_value(item, budget, _depth + 1) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        if len(value) > 1024:
            return {"state": "omitted_resource_limit", "element_count": len(value)}
        return [_portable_value(item, budget, _depth + 1) for item in value]
    if isinstance(value, np.ndarray):
        if value.size > 1024:
            return {"state": "omitted_resource_limit", "shape": list(value.shape)}
        return _portable_value(value.tolist(), budget, _depth + 1)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return {
            "state": "nonfinite",
            "value": "nan"
            if np.isnan(value)
            else ("positive_infinity" if value > 0 else "negative_infinity"),
        }
    if isinstance(value, str) and len(value) > 4096:
        return {"state": "omitted_resource_limit", "character_count": len(value)}
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return _portable_value(value.item(), budget, _depth + 1)
    return {"state": "unverifiable", "type": type(value).__name__}


def _callback_record(callback: object | None) -> dict[str, object]:
    """Identify a callback for inspection without claiming portable replay."""
    if callback is None:
        return {"state": "unavailable"}
    return {
        "module": getattr(callback, "__module__", type(callback).__module__),
        "name": getattr(callback, "__qualname__", type(callback).__qualname__),
        "hidden_state": "unverifiable",
    }


def _export_npz(session: _ExportSession, filename: str | Path) -> Path:
    """Serialize one evaluated session to a compressed NumPy archive."""
    path = session.domain.resource_limits.validate_output_destination(filename)
    _validate_export_rows(session, "NPZ export")
    data: dict[str, object] = {
        "design_space": session.domain.design_space.as_array(),
        "solution_box": session.domain.solution_box.as_array(),
        "qoi_limits": session.domain.get_quantities_of_interest_limits(),
        "qoi_active": session.domain.get_quantities_of_interest_active_status(),
        "design_variable_names": np.asarray(session.domain.get_design_variable_names()),
        "qoi_names": np.asarray(session.domain.get_quantities_of_interest_names()),
        "session_record_json": json.dumps(session.session_record(), allow_nan=False),
    }
    for index, projection in enumerate(session.projections):
        data[f"projection_{index}_dimensions"] = np.asarray(projection.dimensions)
        data[f"projection_{index}_samples"] = projection.samples
        data[f"projection_{index}_score"] = projection.score
        data[f"projection_{index}_is_good"] = projection.is_good
        data[f"projection_{index}_is_feasible"] = projection.is_feasible
        data[f"projection_{index}_requirement_violated"] = projection.requirement_violated
        if index < len(session.evaluation_data):
            evaluation = session.evaluation_data[index]
            performance = getattr(evaluation, "performance_deficit", None)
            physical = getattr(evaluation, "physical_feasibility_deficit", None)
            if performance is not None:
                data[f"projection_{index}_performance_deficit"] = np.asarray(performance)
            if physical is not None:
                data[f"projection_{index}_physical_feasibility_deficit"] = np.asarray(physical)
            for channel in (
                "performance_measure",
                "physical_feasibility_measure",
                "performance_normalization_factor",
                "physical_feasibility_normalization_factor",
                "raw_performance_deficit",
                "raw_physical_feasibility_deficit",
                "performance_prediction_range_valid",
                "physical_prediction_range_valid",
            ):
                value = _metadata_channel(evaluation, channel)
                if value is not None:
                    data[f"projection_{index}_{channel}"] = np.asarray(value)
    if session.optimization is not None:
        data.update(_optimization_arrays(session))
    estimated_bytes = _npz_export_size(data)
    _require_output_bytes(session, estimated_bytes, "NPZ export")
    save_archive = cast("Any", np.savez_compressed)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npz")
    try:
        save_archive(staged, **data)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _optimization_arrays(session: _ExportSession) -> dict[str, object]:
    """Flatten the retained optimization result into archive arrays."""
    optimization = session.optimization
    if optimization is None:
        return {}
    iterations = optimization.iterations
    arrays: dict[str, object] = {
        "optimization_candidate_box": optimization.candidate_box.as_array(),
        "optimization_number_iterations": len(iterations),
        "optimization_effective_options_json": json.dumps(
            _portable_value(optimization.options), allow_nan=False
        ),
        "optimization_completion_json": json.dumps(
            _optimization_completion(session), allow_nan=False
        ),
        "optimization_work_plan_json": json.dumps(
            _portable_value(session.last_optimization_work_plan), allow_nan=False
        ),
        "optimization_initial_rng_state_json": json.dumps(
            _portable_value(optimization.initial_rng_state), allow_nan=False
        ),
    }
    if not iterations:
        return arrays
    arrays["optimization_phase"] = np.asarray([str(item.phase) for item in iterations])
    arrays["optimization_growth_rate"] = np.asarray([item.growth_rate for item in iterations])
    arrays["optimization_measure_before_trim"] = np.asarray(
        [item.measure_before_trim for item in iterations]
    )
    arrays["optimization_measure_after_trim"] = np.asarray(
        [item.measure_after_trim for item in iterations]
    )
    arrays["optimization_purity"] = np.asarray([item.purity for item in iterations])
    arrays["optimization_number_evaluated_samples"] = np.asarray(
        [item.number_evaluated_samples for item in iterations]
    )
    arrays["optimization_number_good_designs"] = np.asarray(
        [item.number_good_designs for item in iterations]
    )
    arrays["optimization_number_physically_feasible_designs"] = np.asarray(
        [item.number_physically_feasible_designs for item in iterations]
    )
    arrays["optimization_number_acceptable_and_useful_designs"] = np.asarray(
        [item.number_acceptable_and_useful_designs for item in iterations]
    )
    for index, item in enumerate(iterations):
        if item.box_before_trim is not None:
            arrays[f"optimization_iteration_{index}_box_before_trim"] = (
                item.box_before_trim.as_array()
            )
        if item.box_after_trim is not None:
            arrays[f"optimization_iteration_{index}_box_after_trim"] = (
                item.box_after_trim.as_array()
            )
    for name, value in tuple(arrays.items()):
        array = np.asarray(value)
        if array.dtype.hasobject:
            # Retain unavailable numeric iteration diagnostics with a separate
            # validity mask; NaN alone cannot distinguish unavailable evidence.
            available = np.asarray([item is not None for item in array.flat]).reshape(array.shape)
            arrays[name] = np.asarray(value, dtype=float)
            arrays[f"{name}_available"] = available
    return arrays


def _optimization_completion(session: _ExportSession) -> object:
    """Retain native termination/outcome fields separately from inputs and trace."""
    from dataclasses import fields

    result = session.optimization
    if result is None:
        return {"state": "unavailable"}
    inputs = {
        "options",
        "iterations",
        "initial_design",
        "design_space",
        "candidate_box",
        "initial_rng_state",
    }
    return _portable_value(
        {
            item.name: getattr(result, item.name)
            for item in fields(result)
            if item.name not in inputs
        }
    )


def _export_results_table(session: _ExportSession, filename: str | Path) -> Path:
    """Write all evaluated samples and classifications to a safe CSV file."""
    if not session.projections:
        raise RuntimeError(
            "export_results_table requires evaluated projections; call evaluate_projections first"
        )
    _validate_export_rows(session, "CSV export", include_optimization=False)
    header = _csv_header(session)
    estimated_bytes = _csv_export_size(header, _iter_csv_rows(session))
    _require_output_bytes(session, estimated_bytes, "CSV export")
    path = session.domain.resource_limits.validate_output_destination(filename)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([_spreadsheet_safe_text(item) for item in header])
            writer.writerows(_iter_csv_rows(session))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _projection_row_count(session: _ExportSession) -> int:
    """Return exact retained projection rows without constructing output data."""
    return sum(int(projection.samples.shape[0]) for projection in session.projections)


def _validate_export_rows(
    session: _ExportSession, operation: str, *, include_optimization: bool = True
) -> int:
    """Reject oversized exports before opening a destination file."""
    if session.projections and (
        session.projection_revision != session.domain.revision
        or session.projection_domain_identity != session.domain.identity
    ):
        raise ValueError("stale projection results: refresh before export")
    if (
        include_optimization
        and session.optimization is not None
        and (
            session.optimization_revision != session.domain.revision
            or session.optimization_domain_identity != session.domain.identity
        )
    ):
        raise ValueError("stale optimization results: optimize again before export")
    rows = _projection_row_count(session)
    maximum = session.domain.resource_limits.maximum_output_rows
    if rows > maximum:
        raise ValueError(
            f"Box X-Ray {operation} requires {rows:,} rows; the configured "
            f"maximum_output_rows is {maximum:,}"
        )
    return rows


def _require_output_bytes(session: _ExportSession, estimate: int, operation: str) -> None:
    """Reject a conservative serialization estimate above the output budget."""
    maximum = session.domain.resource_limits.maximum_output_bytes
    if estimate > maximum:
        raise ValueError(
            f"Box X-Ray {operation} requires an estimated {estimate:,} bytes; the "
            f"configured maximum_output_bytes is {maximum:,}"
        )


def _csv_header(session: _ExportSession) -> list[str]:
    """Build safe CSV headings after row-count preflight."""
    variable_names = session.domain.get_design_variable_names()
    quantity_names = session.domain.get_quantities_of_interest_names()
    widths = {
        np.asarray(cast(DesignEvaluation, item).performance_deficit).shape[1]
        for item in session.evaluation_data
    }
    if len(widths) > 1:
        raise ValueError("retained evaluator schema must remain consistent across projections")
    width = next(iter(widths), len(quantity_names))
    if not quantity_names:
        quantity_names = tuple(f"performance_{index}" for index in range(width))
    elif len(quantity_names) > width:
        raise ValueError("QOI schema must match retained performance deficits")
    elif len(quantity_names) < width:
        quantity_names = (
            *quantity_names,
            *(f"model_validity_{index}" for index in range(width - len(quantity_names))),
        )
    raw_widths = {
        _channel_matrix(item, "performance_measure", projection.samples.shape[0]).shape[1]
        for item, projection in zip(session.evaluation_data, session.projections, strict=True)
    }
    if len(raw_widths) > 1:
        raise ValueError("retained raw measure schema must remain consistent")
    raw_width = next(iter(raw_widths), 0)
    raw_names = [
        quantity_names[index] if index < len(quantity_names) else f"performance_{index}"
        for index in range(raw_width)
    ]
    names = [
        *variable_names,
        *(f"measure_{name}" for name in raw_names),
        *(f"deficit_{name}" for name in quantity_names),
        "classification",
        "is_good_performance",
        "is_physically_feasible",
        "is_good_and_feasible",
    ]
    # Reserve all semantic headings and disambiguate user names case-insensitively.
    used: set[str] = set()
    output: list[str] = []
    for name in names:
        candidate = name
        counter = 1
        while candidate.casefold() in used:
            candidate = f"{name}_{counter}"
            counter += 1
        used.add(candidate.casefold())
        output.append(candidate)
    return output


def _iter_csv_rows(session: _ExportSession) -> Iterator[list[object]]:
    """Yield projection CSV rows without retaining an output-sized list."""
    for index, projection in enumerate(session.projections):
        deficit = None
        if index < len(session.evaluation_data):
            deficit = getattr(session.evaluation_data[index], "performance_deficit", None)
        deficit_array = (
            np.zeros((projection.samples.shape[0], 0)) if deficit is None else np.asarray(deficit)
        )
        if deficit_array.ndim != 2 or deficit_array.shape[0] != projection.samples.shape[0]:
            raise ValueError("retained performance deficits do not align with projection rows")
        raw_measures = _channel_matrix(
            session.evaluation_data[index], "performance_measure", projection.samples.shape[0]
        )
        for row_index in range(projection.samples.shape[0]):
            classification = "Good" if bool(projection.is_good[row_index]) else "Bad"
            yield [
                *projection.samples[row_index].tolist(),
                *raw_measures[row_index].tolist(),
                *deficit_array[row_index].tolist(),
                classification,
                bool(projection.is_good[row_index]),
                bool(projection.is_feasible[row_index]),
                bool(projection.is_good[row_index] and projection.is_feasible[row_index]),
            ]


def _metadata_channel(evaluation: object, name: str) -> object | None:
    """Read an optional named channel without inventing unavailable quantities."""
    from collections.abc import Mapping

    metadata = getattr(evaluation, "metadata", None)
    if isinstance(metadata, Mapping):
        return metadata.get(name)
    return getattr(metadata, name, None)


def _channel_matrix(evaluation: object, name: str, rows: int) -> np.ndarray:
    """Validate row association of a retained optional raw channel."""
    value = _metadata_channel(evaluation, name)
    if value is None:
        return np.empty((rows, 0))
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[0] != rows:
        raise ValueError(f"retained {name} must align with projection rows")
    return array


def _csv_export_size(header: list[str], rows: Iterable[list[object]]) -> int:
    """Return exact UTF-8 CSV bytes using only one temporary row buffer."""
    total = 0
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    safe_header = [_spreadsheet_safe_text(item) for item in header]
    writer.writerow(safe_header)
    total += len(stream.getvalue().encode("utf-8"))
    for row in rows:
        stream.seek(0)
        stream.truncate(0)
        writer.writerow(row)
        total += len(stream.getvalue().encode("utf-8"))
    return total


def _npz_export_size(data: dict[str, object]) -> int:
    """Conservatively bound NPZ bytes without serializing an in-memory archive."""
    total = 22  # empty ZIP end record
    for name, value in data.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"NPZ export field {name!r} has unsupported object dtype")
        raw = int(array.nbytes) + 512  # NPY header and shape/dtype text
        # zlib's documented worst-case expansion plus local/central ZIP records.
        compressed_bound = raw + (raw >> 12) + (raw >> 14) + (raw >> 25) + 13
        filename_bytes = len(f"{name}.npy".encode())
        total += compressed_bound + 76 + 2 * filename_bytes
    return total
