"""Export and serialization capabilities for Box X-Ray sessions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import uuid
from collections.abc import Iterable, Iterator
from io import StringIO
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from ._xray_domain import XRayDomain
from ._xray_types import _spreadsheet_safe_text
from .models import BoxOptimizationResult, DesignEvaluation
from .plotting import ProjectionEvaluation


class _ExportSession(Protocol):
    """Structural session view needed by serialization capabilities."""

    domain: XRayDomain
    projections: tuple[ProjectionEvaluation, ...]
    evaluation_data: tuple[object, ...]
    optimization: BoxOptimizationResult | None
    projection_revision: int | None
    optimization_revision: int | None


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
    return arrays


def _export_results_table(session: _ExportSession, filename: str | Path) -> Path:
    """Write all evaluated samples and classifications to a safe CSV file."""
    if not session.projections:
        raise RuntimeError(
            "export_results_table requires evaluated projections; call evaluate_projections first"
        )
    _validate_export_rows(session, "CSV export")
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


def _validate_export_rows(session: _ExportSession, operation: str) -> int:
    """Reject oversized exports before opening a destination file."""
    if session.projections and session.projection_revision != session.domain.revision:
        raise ValueError("stale projection results: refresh before export")
    if (
        session.optimization is not None
        and session.optimization_revision != session.domain.revision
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
    elif len(quantity_names) != width:
        raise ValueError("QOI schema must match retained performance deficits")
    return [
        *variable_names,
        *(f"deficit_{name}" for name in quantity_names),
        "classification",
        "is_good_performance",
        "is_physically_feasible",
        "is_good_and_feasible",
    ]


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
        for row_index in range(projection.samples.shape[0]):
            classification = "Good" if bool(projection.is_good[row_index]) else "Bad"
            yield [
                *projection.samples[row_index].tolist(),
                *deficit_array[row_index].tolist(),
                classification,
                bool(projection.is_good[row_index]),
                bool(projection.is_feasible[row_index]),
                bool(projection.is_good[row_index] and projection.is_feasible[row_index]),
            ]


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
