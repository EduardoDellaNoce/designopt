"""Write Box X-Ray session results to files and to a portable session record.

The ``XRaySession`` export methods call these functions. A projection table is a
comma-separated values (CSV) file with one row per sample. An archive is a compressed NumPy
(NPZ) file with the bounds, the projection arrays, the optimization diagnostics, and the
session record. Converting values to such a file representation is serialization.

Notes
-----
Every export first rejects stale results and output above the row limit. The archive
checks its byte bound before it writes; the table counts its bytes while it writes. An
export never replaces an existing file: an existing destination raises ``FileExistsError``
before anything is written. The export then writes a temporary file beside the destination
and renames it, so a failure leaves the destination absent. The existence check and the
rename are separate steps; a file that another program creates between them is replaced.
The session record tags unavailable values separately from NaN and infinity, because strict
JavaScript Object Notation (JSON) has neither.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import asdict, fields, is_dataclass
from io import StringIO
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .models import BoxSsoOptions, ProjectionEvaluation

if TYPE_CHECKING:
    from ._xray_runtime import XRaySession

_SPREADSHEET_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")

# Archive member order of the evaluator metadata channels.
_ARCHIVED_CHANNELS = (
    "performance_measure",
    "physical_feasibility_measure",
    "performance_normalization_factor",
    "physical_feasibility_normalization_factor",
    "raw_performance_deficit",
    "raw_physical_feasibility_deficit",
    "performance_prediction_range_valid",
    "physical_prediction_range_valid",
)


def _session_record(session: XRaySession) -> dict[str, object]:
    """Return the inputs, results, and freshness of a session as portable values.

    Parameters
    ----------
    session : XRaySession
        Session to describe.

    Returns
    -------
    dict[str, object]
        Strict-JSON record with schema ``"designopt.xray.session.v2"``. Status fields are
        ``"current"``, ``"stale"``, or ``"unavailable"``.

    Notes
    -----
    A result is current when ``session.is_current`` accepts it, stale otherwise, and
    unavailable when absent. The producing configuration records how the results arose
    (provenance). Callable references record names only and cannot reproduce hidden state.
    The application worker cannot stop evaluator code, so no hard deadline is enforced.
    """
    domain = session.domain
    projection = session.projection_result
    optimization = session.optimization_result
    projection_freshness = session.result_configuration_status("projection")
    optimization_freshness = session.result_configuration_status("optimization")
    return {
        "schema": "designopt.xray.session.v2",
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
        "projection_initial_rng_state": _portable_value(
            None if projection is None else projection.initial_rng_state
        ),
        "projection_effective_options": _portable_value(
            None if projection is None else projection.evaluation_options
        ),
        "projection_work_plan": _portable_value(
            None if projection is None else projection.work_plan
        ),
        "optimization_work_plan": _portable_value(
            None if optimization is None else optimization.work_plan
        ),
        "performance_deficit_options": _portable_value(domain.performance_deficit_options),
        "physical_deficit_options": _portable_value(domain.physical_deficit_options),
        "physical_limits": _portable_value((domain.physical_lower, domain.physical_upper)),
        "requirement_limits_owner": "caller" if hasattr(domain.evaluator, "evaluate") else "domain",
        "model_reference": _callback_record(domain.evaluator),
        "mapping_auxiliary_output": _portable_value(
            [_metadata_channel(item, "bottom_up_mapping_output") for item in session.projections]
        ),
        "selected_pairs": _portable_value(domain.desired_pairs),
        "completed_pairs": _portable_value([item.dimensions for item in session.projections]),
        "projection_rows": _projection_row_count(session),
        "projection_status": (
            "unavailable"
            if not session.projections
            else "current"
            if session.is_current("projection")
            else "stale"
        ),
        "optimization_status": "unavailable"
        if session.optimization is None
        else ("current" if session.is_current("optimization") else "stale"),
        "projection_freshness": projection_freshness,
        "optimization_freshness": optimization_freshness,
        "projection_configuration": _portable_value(
            None if projection is None else projection.producing_configuration
        ),
        "optimization_input_configuration": _portable_value(
            None if optimization is None else optimization.producing_configuration
        ),
        "optimization_result_configuration": _portable_value(session.optimization_configuration),
        "callback_provenance": (
            "declared_configuration"
            if projection_freshness["provenance_verifiable"]
            else "unverifiable_hidden_state"
        ),
        "hard_deadline_enforced": False,
        "raw_measures_available": [
            _metadata_channel(item, "performance_measure") is not None
            for item in session.projections
        ],
        "resource_limits": _portable_value(asdict(domain.resource_limits)),
        "marker_colors_criterion": domain.marker_colors_criterion,
    }


def _portable_value(
    value: object, _budget: dict[str, int] | None = None, _depth: int = 0
) -> object:
    """Convert a value to bounded strict-JSON data with tagged special values.

    Mappings become objects, sequences and arrays become lists, and dataclass records
    become objects of their public fields. ``None`` becomes ``{"state": "unavailable"}``,
    NaN and infinity become ``{"state": "nonfinite", ...}``, and other objects become
    ``{"state": "unverifiable", ...}``; nothing is reconstructed.

    Parameters
    ----------
    value : object
        Value to convert.
    _budget : dict[str, int] | None, optional
        Shared remaining-visit counter of one conversion; ``None`` starts a new budget.
    _depth : int, optional
        Nesting depth of ``value``.

    Returns
    -------
    object
        Strict-JSON value: a mapping, list, text, Boolean, integer, finite float, or a tagged
        ``{"state": ...}`` object.

    Notes
    -----
    A shared budget of 4,096 visited values and a depth limit of 16 bound the traversal.
    Containers above 1,024 entries and text above 4,096 characters become
    ``{"state": "omitted_resource_limit", ...}``.
    """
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
    """Return the module and qualified name of a callable, marking its state unverifiable.

    Parameters
    ----------
    callback : object | None
        Configured function or object, or ``None``.

    Returns
    -------
    dict[str, object]
        ``{"module", "name", "hidden_state": "unverifiable"}``, or
        ``{"state": "unavailable"}`` for ``None``.
    """
    if callback is None:
        return {"state": "unavailable"}
    return {
        "module": getattr(callback, "__module__", type(callback).__module__),
        "name": getattr(callback, "__qualname__", type(callback).__qualname__),
        "hidden_state": "unverifiable",
    }


def _export_npz(session: XRaySession, filename: str | Path) -> Path:
    """Write the bounds, current results, and session record to a compressed NumPy archive.

    Parameters
    ----------
    session : XRaySession
        Session whose current results the archive stores.
    filename : str | Path
        Destination of the new archive. It must not exist.

    Returns
    -------
    Path
        Path of the written archive.

    Raises
    ------
    FileExistsError
        If the destination exists.
    ValueError
        If a retained result is stale or the output exceeds a resource limit.

    Notes
    -----
    Check the destination, freshness, and rows; collect the arrays; check the conservative
    archive size; then write a temporary sibling file and rename it. The temporary file is
    always removed. An existing destination raises ``FileExistsError`` before writing.
    """
    path = Path(filename)
    _require_new_destination(path)
    _validate_export_rows(session, "NPZ export")
    domain = session.domain
    quantities = domain.quantities_of_interest
    data: dict[str, object] = {
        "design_space": domain.design_space.as_array(),
        "solution_box": domain.solution_box.as_array(),
        "qoi_limits": np.asarray(
            [[item.lower for item in quantities], [item.upper for item in quantities]],
            dtype=float,
        ).reshape(2, -1),
        "qoi_active": np.asarray([item.active for item in quantities], dtype=bool),
        "design_variable_names": np.asarray(tuple(item.name for item in domain.variables)),
        "qoi_names": np.asarray(tuple(item.name for item in quantities)),
        "session_record_json": json.dumps(session.session_record(), allow_nan=False),
    }
    for index, projection in enumerate(session.projections):
        data[f"projection_{index}_dimensions"] = np.asarray(projection.dimensions)
        data[f"projection_{index}_samples"] = projection.samples
        data[f"projection_{index}_score"] = projection.score
        data[f"projection_{index}_is_good"] = projection.is_good
        data[f"projection_{index}_is_feasible"] = projection.is_feasible
        data[f"projection_{index}_requirement_violated"] = projection.requirement_violated
        for name in ("model_rejected", "performance_deficit", "physical_feasibility_deficit"):
            value = getattr(projection, name)
            if value is not None:
                data[f"projection_{index}_{name}"] = np.asarray(value)
        for channel in _ARCHIVED_CHANNELS:
            value = _metadata_channel(projection, channel)
            if value is not None:
                data[f"projection_{index}_{channel}"] = np.asarray(value)
    if session.optimization is not None:
        data.update(_optimization_arrays(session))
    _require_output_bytes(session, _npz_export_size(data), "NPZ export")
    save_archive = cast("Any", np.savez_compressed)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npz")
    try:
        save_archive(staged, **data)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _optimization_arrays(session: XRaySession) -> dict[str, object]:
    """Return the archive arrays of the accepted optimization.

    Include the candidate box, the iteration count, the options, the completion, the work
    plan, the generator state, and the per-iteration diagnostics.

    Parameters
    ----------
    session : XRaySession
        Session with an optional accepted optimization.

    Returns
    -------
    dict[str, object]
        Archive member names and values; empty without an accepted optimization.

    Notes
    -----
    A diagnostic that is unavailable in some iterations is stored as floats with NaN plus
    a separate ``*_available`` mask, because NaN alone cannot distinguish absence from a
    computed NaN.
    """
    optimization = session.optimization
    if optimization is None:
        return {}
    iterations = optimization.iterations
    work_plan = (
        None if session.optimization_result is None else session.optimization_result.work_plan
    )
    arrays: dict[str, object] = {
        "optimization_candidate_box": optimization.candidate_box.as_array(),
        "optimization_number_iterations": len(iterations),
        "optimization_effective_options_json": json.dumps(
            _portable_value(optimization.options), allow_nan=False
        ),
        "optimization_completion_json": json.dumps(
            _optimization_completion(session), allow_nan=False
        ),
        "optimization_work_plan_json": json.dumps(_portable_value(work_plan), allow_nan=False),
        "optimization_initial_rng_state_json": json.dumps(
            _portable_value(optimization.initial_rng_state), allow_nan=False
        ),
    }
    if not iterations:
        return arrays
    arrays["optimization_phase"] = np.asarray([str(item.phase) for item in iterations])
    for name in (
        "growth_rate",
        "measure_before_trim",
        "measure_after_trim",
        "purity",
        "number_evaluated_samples",
        "number_good_designs",
        "number_physically_feasible_designs",
        "number_acceptable_and_useful_designs",
    ):
        arrays[f"optimization_{name}"] = np.asarray([getattr(item, name) for item in iterations])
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
            available = np.asarray([item is not None for item in array.flat]).reshape(array.shape)
            arrays[name] = np.asarray(value, dtype=float)
            arrays[f"{name}_available"] = available
    return arrays


def _optimization_completion(session: XRaySession) -> object:
    """Return the optimization outcome fields: everything except inputs, box, and trace.

    Parameters
    ----------
    session : XRaySession
        Session with an optional accepted optimization.

    Returns
    -------
    object
        Portable mapping of the outcome fields, such as the stopping reason and the work
        counts, or ``{"state": "unavailable"}`` without an optimization.
    """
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


def _export_results_table(session: XRaySession, filename: str | Path) -> Path:
    """Write the current projections as a comma-separated values (CSV) table.

    Parameters
    ----------
    session : XRaySession
        Session whose current projections the table stores.
    filename : str | Path
        Destination of the new table. It must not exist.

    Returns
    -------
    Path
        Path of the written table.

    Raises
    ------
    RuntimeError
        If no projections were evaluated.
    FileExistsError
        If the destination exists.
    ValueError
        If the projections are stale, the rows exceed ``maximum_output_rows``, or the
        encoded table exceeds ``maximum_output_bytes``.

    Notes
    -----
    Check freshness, rows, and the destination. Then format one row at a time, encode it
    as UTF-8 (Unicode Transformation Format, 8-bit), add its length to a running byte count,
    and append it to a temporary sibling file. When the count passes
    ``maximum_output_bytes``, stop and remove the temporary file, so no partial table is
    published. Otherwise rename the complete file to the destination.

    Each row is formatted once, so the byte check costs no second pass over the samples,
    and its count is exact. Rows stream from the retained arrays, so no output-sized copy
    exists in memory.
    """
    if not session.projections:
        raise RuntimeError(
            "export_results_table requires evaluated projections; call evaluate_projections first"
        )
    _validate_export_rows(session, "CSV export", include_optimization=False)
    header: list[object] = [_spreadsheet_safe_text(item) for item in _csv_header(session)]
    path = Path(filename)
    _require_new_destination(path)
    maximum = session.domain.resource_limits.maximum_output_bytes
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # One small text buffer formats each row; the file receives its encoded bytes.
        row_buffer = StringIO(newline="")
        writer = csv.writer(row_buffer)
        written = 0
        with staged.open("wb") as stream:
            for row in chain((header,), _iter_csv_rows(session)):
                row_buffer.seek(0)
                row_buffer.truncate(0)
                writer.writerow(row)
                encoded = row_buffer.getvalue().encode("utf-8")
                written += len(encoded)
                if written > maximum:
                    raise ValueError(
                        f"Box X-Ray CSV export exceeds the configured maximum_output_bytes of "
                        f"{maximum:,} after {written:,} bytes; no table was written"
                    )
                stream.write(encoded)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _require_new_destination(path: Path) -> None:
    """Raise FileExistsError when the export destination exists.

    Parameters
    ----------
    path : Path
        Validated export destination.

    Raises
    ------
    FileExistsError
        If ``path`` exists.

    Notes
    -----
    An export file is one result unit. Replacing an existing file would discard earlier
    evidence without notice, so the caller must choose a new name or remove the old file.
    """
    if path.exists():
        raise FileExistsError(f"Box X-Ray export destination already exists: {path}")


def _projection_row_count(session: XRaySession) -> int:
    """Return the number of retained projection sample rows."""
    return sum(int(projection.samples.shape[0]) for projection in session.projections)


def _validate_export_rows(
    session: XRaySession, operation: str, *, include_optimization: bool = True
) -> int:
    """Reject stale results or more rows than ``maximum_output_rows``; return the row count.

    A projection table ignores the optimization; a combined archive also needs a current
    optimization when one is retained.

    Parameters
    ----------
    session : XRaySession
        Session to export.
    operation : str
        Export name used in the error message.
    include_optimization : bool, default=True
        True for a combined archive.

    Returns
    -------
    int
        Number of projection rows, at most ``maximum_output_rows``.

    Raises
    ------
    ValueError
        If a retained result is stale or the row count exceeds the limit.
    """
    if session.projections and not session.is_current("projection"):
        raise ValueError("stale projection results: refresh before export")
    if (
        include_optimization
        and session.optimization is not None
        and not session.is_current("optimization")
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


def _require_output_bytes(session: XRaySession, estimate: int, operation: str) -> None:
    """Reject an estimated output size above ``maximum_output_bytes`` before writing.

    Parameters
    ----------
    session : XRaySession
        Session whose domain holds the limit.
    estimate : int
        Upper bound of the output size in bytes.
    operation : str
        Export name used in the error message.

    Raises
    ------
    ValueError
        If ``estimate`` exceeds the limit.
    """
    maximum = session.domain.resource_limits.maximum_output_bytes
    if estimate > maximum:
        raise ValueError(
            f"Box X-Ray {operation} requires an estimated {estimate:,} bytes; the "
            f"configured maximum_output_bytes is {maximum:,}"
        )


def _csv_header(session: XRaySession) -> list[str]:
    """Return unique table headings aligned with the retained channel widths.

    Parameters
    ----------
    session : XRaySession
        Session with the retained projections.

    Returns
    -------
    list[str]
        Variable, measure, deficit, and label headings in column order.

    Raises
    ------
    ValueError
        If the deficit or raw-measure widths differ between projections, or there are more
        quantity names than deficit columns.

    Notes
    -----
    Deficit columns use the quantity names. Without quantity names, and for deficit columns
    beyond the named quantities, the columns are ``performance_<index>``. A heading that
    repeats another, compared without letter case, gets a numeric suffix.
    """
    variable_names = tuple(item.name for item in session.domain.variables)
    quantity_names = tuple(item.name for item in session.domain.quantities_of_interest)
    widths = {np.asarray(item.performance_deficit).shape[1] for item in session.projections}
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
            *(f"performance_{index}" for index in range(len(quantity_names), width)),
        )
    raw_widths = {
        _channel_matrix(item, "performance_measure").shape[1] for item in session.projections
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
        "model_rejected",
    ]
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


def _iter_csv_rows(session: XRaySession) -> Iterator[list[object]]:
    """Yield one table row per retained sample: design, measures, deficits, and labels.

    Parameters
    ----------
    session : XRaySession
        Session with the retained projections.

    Yields
    ------
    list[object]
        Values aligned with :func:`_csv_header`. ``model_rejected`` is ``None`` when the
        projection has no rejection mask.

    Raises
    ------
    ValueError
        If deficits or raw measures do not align with the projection rows.
    """
    for projection in session.projections:
        rows = projection.samples.shape[0]
        deficit = (
            np.zeros((rows, 0))
            if projection.performance_deficit is None
            else np.asarray(projection.performance_deficit)
        )
        if deficit.ndim != 2 or deficit.shape[0] != rows:
            raise ValueError("retained performance deficits do not align with projection rows")
        raw_measures = _channel_matrix(projection, "performance_measure")
        for row in range(rows):
            good = bool(projection.is_good[row])
            feasible = bool(projection.is_feasible[row])
            yield [
                *projection.samples[row].tolist(),
                *raw_measures[row].tolist(),
                *deficit[row].tolist(),
                "Good" if good else "Bad",
                good,
                feasible,
                good and feasible,
                None if projection.model_rejected is None else bool(projection.model_rejected[row]),
            ]


def _metadata_channel(projection: ProjectionEvaluation, name: str) -> object | None:
    """Return one named entry of the evaluator metadata, or None when it is absent.

    The metadata can be a mapping or an object with attributes. None keeps an absent
    channel distinct from a numeric value such as zero.

    Parameters
    ----------
    projection : ProjectionEvaluation
        Projection whose evaluator metadata is read.
    name : str
        Channel name.

    Returns
    -------
    object | None
        The channel value, or ``None`` when it is absent.
    """
    metadata = projection.evaluator_output
    if isinstance(metadata, Mapping):
        return metadata.get(name)
    return getattr(metadata, name, None)


def _channel_matrix(projection: ProjectionEvaluation, name: str) -> np.ndarray:
    """Return a numeric metadata channel as a row-aligned float matrix.

    An absent channel gives shape ``(rows, 0)``: no columns, and no invented values.

    Parameters
    ----------
    projection : ProjectionEvaluation
        Projection whose evaluator metadata is read.
    name : str
        Channel name.

    Returns
    -------
    numpy.ndarray, shape (rows, n_columns)
        The channel as floats, or an empty-column matrix.

    Raises
    ------
    ValueError
        If the channel is not a matrix with one row per projection sample.
    """
    rows = projection.samples.shape[0]
    value = _metadata_channel(projection, name)
    if value is None:
        return np.empty((rows, 0))
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[0] != rows:
        raise ValueError(f"retained {name} must align with projection rows")
    return array


def _spreadsheet_safe_text(value: str) -> str:
    """Prefix an apostrophe when the text, after leading spaces, starts a spreadsheet formula.

    Spreadsheet programs then show the heading as text and do not evaluate it.

    Parameters
    ----------
    value : str
        Heading text.

    Returns
    -------
    str
        ``value``, prefixed with ``'`` when it starts with ``=``, ``+``, ``-``, ``@``, a
        tab, or a line break after leading spaces.
    """
    candidate = value.lstrip(" ")
    return f"'{value}" if candidate.startswith(_SPREADSHEET_FORMULA_PREFIXES) else value


def _npz_export_size(data: dict[str, object]) -> int:
    """Return an upper bound of the compressed NumPy archive size.

    Parameters
    ----------
    data : dict[str, object]
        Archive member names and array values.

    Returns
    -------
    int
        Upper bound of the archive size in bytes.

    Raises
    ------
    TypeError
        If a member has an object data type.

    Notes
    -----
    Each member counts its array bytes, a 512-byte array header, the worst-case zlib
    expansion, and its archive records. Compression can enlarge an input slightly, so the
    bound never assumes a size reduction. Object-dtype arrays are rejected.
    """
    total = 22  # The end record of an empty archive.
    for name, value in data.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"NPZ export field {name!r} has unsupported object dtype")
        raw = int(array.nbytes) + 512
        compressed_bound = raw + (raw >> 12) + (raw >> 14) + (raw >> 25) + 13
        filename_bytes = len(f"{name}.npy".encode())
        total += compressed_bound + 76 + 2 * filename_bytes
    return total
