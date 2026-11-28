# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Write Box X-Ray session results to files and to a portable session record.

The ``XRaySession`` export methods call these functions. A projection table is a
comma-separated values (CSV) file with one row per sample. A results workbook is an Excel
workbook (XLSX) with the same rows and a sheet that describes each column. An archive is a
compressed NumPy (NPZ) file with the bounds, the projection arrays, the optimization
diagnostics, and the session record. Converting values to such a file representation is
serialization.

Notes
-----
Every export first rejects stale results. No row or byte limit rejects an export; a request
larger than the available memory or disk raises ``MemoryError`` or ``OSError``. An
export never replaces an existing file: an existing destination raises ``FileExistsError``
before anything is written. The export then writes a temporary file beside the destination
and renames it, so a failure leaves the destination absent. The existence check and the
rename are separate steps; a file that another program creates between them is replaced.
The session record tags unavailable values separately from NaN and infinity, because strict
JavaScript Object Notation (JSON) has neither.
"""

from __future__ import annotations

import csv
import json
import math
import re
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from designoptpy.core.configuration import ConfigurationCapture, capture_configuration
from designoptpy.core.io.outputs import rename_staged

from ._projection import SharedEvaluationMetadata
from .models import (
    BoxOptimizationResult,
    BoxSsoOptions,
    ProjectionEvaluation,
    ProjectionPanel,
    StoredProjectionEvaluation,
    StoredRowsEvaluation,
)

if TYPE_CHECKING:
    from ._xray_runtime import XRaySession

_SPREADSHEET_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
# Data rows of one results sheet. The Excel grid holds 1,048,576 rows, and the first row of
# every results sheet repeats the header.
_WORKSHEET_DATA_ROWS = 1_048_575
# Columns of the Excel grid.
_WORKSHEET_COLUMNS = 16_384
# Characters of one XLSX text cell. OpenPyXL silently cuts a longer text to this length.
_TEXT_CELL_CHARACTERS = 32_767
# Control characters that an XLSX text cell cannot store: C0 controls except tab, line feed,
# and carriage return.
_XLSX_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Archive member order of the evaluator metadata arrays.
_ARCHIVED_ARRAYS = (
    "performance_measure",
    "physical_feasibility_measure",
    "performance_normalization_factor",
    "physical_feasibility_normalization_factor",
    "performance_prediction_range_valid",
    "physical_prediction_range_valid",
)


def _session_record(
    session: XRaySession, *, current: ConfigurationCapture | None = None
) -> dict[str, object]:
    """Return the inputs, results, and freshness of a session as portable values.

    Parameters
    ----------
    session : XRaySession
        Session to describe.
    current : ConfigurationCapture or None, default=None
        Capture of ``session.domain`` that the freshness entries compare, as in
        :meth:`XRaySession.result_configuration_status`. None captures the inputs now.

    Returns
    -------
    dict[str, object]
        Strict-JSON record with schema ``"designoptpy.xray.session.v3"``. Status fields are
        ``"current"``, ``"stale"``, or ``"unavailable"``. Version 3 archives write the
        evaluation of stored observations once and each stored panel as its source row
        indices; see :func:`_export_npz`.

    Notes
    -----
    A result is current when ``session.is_current`` accepts it, stale otherwise, and
    unavailable when absent. ``projection_reused`` lists the pairs that the retained
    projections copy from earlier model runs, with the generator state and the producing
    inputs of each such run; it is empty when the computation drew every pair.
    ``projection_relabel`` is unavailable for a computation that drew or selected its rows. For
    a relabeled result it holds the scope, the relabel generator state, and the inputs of the
    model run; ``projection_initial_rng_state``, ``projection_work_plan``, and the sample count,
    the batch size, and ``batch_across_pairs`` of ``projection_effective_options`` then
    describe that model run.
    ``source_workbook`` holds the path, size, modification time, and digest of the workbook
    that the domain was read from, or ``{"state": "unavailable"}``.
    The producing configuration records how the results arose
    (provenance). Callable references record names only and cannot reproduce hidden state.
    The application worker cannot stop evaluator code, so no hard deadline is enforced.
    All four freshness entries compare one capture of the current inputs, because the record
    changes no input while it is built.
    """
    domain = session.domain
    projection = session.projection_result
    optimization = session.optimization_result
    if current is None:
        current = capture_configuration(domain)
    projection_freshness = session.result_configuration_status("projection", current=current)
    optimization_freshness = session.result_configuration_status("optimization", current=current)
    return {
        "schema": "designoptpy.xray.session.v3",
        "domain_identity": domain.identity,
        "domain_revision": domain.revision,
        "source_mode": "stored" if domain.sample_data is not None else "model",
        "source_workbook": _portable_value(domain.source_workbook),
        "stored_sample_data": (
            {"state": "unavailable"}
            if domain.sample_data is None
            else {
                "number_rows": domain.sample_data.number_rows,
                "variable_names": list(domain.sample_data.variable_names),
                "quantity_names": list(domain.sample_data.quantity_names),
            }
        ),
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
        # A box run keeps the options that it executed apart from the request. A stored-data
        # result keeps only its effective options, in ``options``.
        "optimization_effective_options": _portable_value(
            None
            if session.optimization is None
            else (
                session.optimization.effective_options
                if isinstance(session.optimization, BoxOptimizationResult)
                else session.optimization.options
            )
        ),
        "optimization_completion": _optimization_completion(session),
        "optimization_initial_rng_state": _portable_value(
            session.optimization.initial_rng_state
            if isinstance(session.optimization, BoxOptimizationResult)
            else None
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
        "projection_reused": _portable_value(() if projection is None else projection.reused),
        "projection_relabel": _portable_value(None if projection is None else projection.relabel),
        "optimization_work_plan": _portable_value(
            None if optimization is None else optimization.work_plan
        ),
        "performance_deficit_options": _portable_value(domain.performance_deficit_options),
        "physical_deficit_options": _portable_value(domain.physical_deficit_options),
        "physical_limits": _portable_value((domain.physical_lower, domain.physical_upper)),
        "requirement_limits_owner": "caller" if hasattr(domain.evaluator, "evaluate") else "domain",
        "model_reference": _callback_record(domain.evaluator),
        "mapping_auxiliary_output": _portable_value(
            [_mapping_auxiliary_output(item) for item in session.projections]
        ),
        "selected_pairs": _portable_value(domain.desired_pairs),
        "completed_pairs": _portable_value([item.dimensions for item in session.projections]),
        "projection_rows": _projection_row_count(session),
        "projection_status": (
            "unavailable"
            if not session.projections
            else "current"
            if session.is_current("projection", current=current)
            else "stale"
        ),
        "optimization_status": "unavailable"
        if session.optimization is None
        else ("current" if session.is_current("optimization", current=current) else "stale"),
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
        "raw_measures_available": [
            _metadata_value(item, "performance_measure") is not None for item in session.projections
        ],
        "resource_limits": _portable_value(asdict(domain.resource_limits)),
        "marker_colors_criterion": domain.marker_colors_criterion,
    }


def _mapping_auxiliary_output(projection: ProjectionPanel) -> object | None:
    """Return the bottom-up mapping output of one projection, per batch when it has several.

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Projection whose evaluator metadata is read.

    Returns
    -------
    object | None
        The ``response_metadata`` entry of a one-batch projection, or ``None`` when it
        is absent. A projection evaluated in several batches stores the metadata of each
        batch in ``batch_metadata``; it returns a tuple with the entry of each batch, in
        batch order. A projection of batches that span pairs (``batch_across_pairs``) reads
        the read-only snapshot of the combined metadata in its ``source_evaluation_metadata``
        record, so it returns the entries of every batch of that evaluation.
    """

    def entry(metadata: object, name: str) -> object | None:
        """Return one named entry of a metadata mapping or object, or None."""
        return (
            metadata.get(name) if isinstance(metadata, Mapping) else getattr(metadata, name, None)
        )

    source = _metadata_value(projection, "source_evaluation_metadata")
    metadata = (
        source.metadata
        if isinstance(source, SharedEvaluationMetadata)
        else projection.evaluation_metadata
        if isinstance(projection, ProjectionEvaluation)
        else None
    )
    batches = entry(metadata, "batch_metadata")
    if isinstance(batches, tuple):
        return tuple(entry(item, "response_metadata") for item in batches)
    return entry(metadata, "response_metadata")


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


def _export_npz(
    session: XRaySession,
    filename: str | Path,
    *,
    compressed: bool = True,
    current: ConfigurationCapture | None = None,
) -> Path:
    """Write the bounds, current results, and session record to a NumPy archive.

    Parameters
    ----------
    session : XRaySession
        Session whose current results the archive stores.
    filename : str | Path
        Destination of the new archive. It must not exist.
    compressed : bool, default=True
        True compresses every member with deflate (``numpy.savez_compressed``). False stores
        the members without compression (``numpy.savez``); see
        :meth:`XRaySession.export_npz`.
    current : ConfigurationCapture or None, default=None
        Capture of ``session.domain`` for the freshness check and the session record; see
        :meth:`XRaySession.export_npz`. None captures the inputs now.

    Returns
    -------
    Path
        Path of the written archive.

    Raises
    ------
    FileExistsError
        If the destination exists.
    TypeError
        If an archive member has an object data type.
    ValueError
        If a retained result is stale.

    Notes
    -----
    Check the destination and freshness; collect the arrays; reject object-dtype members,
    which NumPy would store with pickle; then write a temporary sibling file and rename it.
    The temporary file is always removed. An existing destination raises ``FileExistsError``
    before writing. A reader can therefore load the archive with ``allow_pickle=False``.

    A model panel writes its arrays as ``projection_<index>_<name>`` members. A stored source
    writes its observations once: ``stored_design_samples`` and the raw measures, and, with
    retained projections, the shared labels, scores, markers, rejections, deficits, and
    normalization factors as ``stored_<name>`` members. Each stored panel writes only
    ``projection_<index>_dimensions`` and ``projection_<index>_source_row_indices``; its rows
    are these rows of the ``stored_<name>`` members. This layout is session schema version 3.
    """
    path = Path(filename)
    _require_new_destination(path)
    _validate_export_freshness(session, current=current)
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
        "session_record_json": json.dumps(session.session_record(current=current), allow_nan=False),
    }
    if domain.sample_data is not None:
        stored = domain.sample_data.aligned(
            tuple(item.name for item in domain.variables),
            tuple(item.name for item in quantities),
        )
        data["stored_design_samples"] = stored.design_samples
        data["stored_performance_measures"] = stored.performance_measures
        data["stored_physical_measures"] = (
            np.empty((stored.number_rows, 0))
            if stored.physical_measures is None
            else stored.physical_measures
        )
    stored_rows = _shared_stored_rows(session.projections)
    if stored_rows is not None:
        data.update(_stored_rows_arrays(stored_rows))
    for index, projection in enumerate(session.projections):
        data[f"projection_{index}_dimensions"] = np.asarray(projection.dimensions)
        if isinstance(projection, StoredProjectionEvaluation):
            data[f"projection_{index}_source_row_indices"] = projection.source_row_indices
            continue
        data[f"projection_{index}_samples"] = projection.samples
        data[f"projection_{index}_score"] = projection.score
        data[f"projection_{index}_is_good"] = projection.is_good
        data[f"projection_{index}_is_feasible"] = projection.is_feasible
        data[f"projection_{index}_requirement_violated"] = projection.requirement_violated
        for name in ("model_rejected", "performance_deficit", "physical_feasibility_deficit"):
            value = getattr(projection, name)
            if value is not None:
                data[f"projection_{index}_{name}"] = np.asarray(value)
        for array_name in _ARCHIVED_ARRAYS:
            value = _metadata_value(projection, array_name)
            if value is not None:
                data[f"projection_{index}_{array_name}"] = np.asarray(value)
        row_indices = _metadata_value(projection, "source_row_indices")
        if row_indices is not None:
            data[f"projection_{index}_source_row_indices"] = np.asarray(row_indices)
    if session.optimization is not None:
        data.update(_optimization_arrays(session))
    for name, value in data.items():
        if np.asarray(value).dtype.hasobject:
            raise TypeError(f"NPZ export field {name!r} has unsupported object dtype")
    save_archive = cast("Any", np.savez_compressed if compressed else np.savez)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npz")
    try:
        save_archive(staged, **data)
        rename_staged(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _shared_stored_rows(projections: tuple[ProjectionPanel, ...]) -> StoredRowsEvaluation | None:
    """Return the one shared evaluation of the stored panels, or None without stored panels.

    Parameters
    ----------
    projections : tuple of ProjectionEvaluation or StoredProjectionEvaluation
        Retained projections of one result.

    Returns
    -------
    StoredRowsEvaluation or None
        The ``rows`` record that every stored panel holds, or None when no panel is stored.

    Raises
    ------
    ValueError
        If two stored panels hold different ``rows`` records. One result labels its
        observations once, so its panels share one record.
    """
    shared = {
        id(item.rows): item.rows
        for item in projections
        if isinstance(item, StoredProjectionEvaluation)
    }
    if len(shared) > 1:
        raise ValueError("stored panels of one result must share one evaluation")
    return next(iter(shared.values()), None)


def _stored_rows_arrays(rows: StoredRowsEvaluation) -> dict[str, object]:
    """Return the archive members of the shared evaluation of stored observations.

    Parameters
    ----------
    rows : StoredRowsEvaluation
        Shared evaluation of a current stored-data projection result.

    Returns
    -------
    dict[str, object]
        ``stored_<name>`` members with one row per observation: the score, the labels, the
        marker requirement, the rejection flags, the deficits, and the normalization factors.

    Notes
    -----
    The raw measures are not written again. The result is current, so its measures equal the
    ``stored_performance_measures`` and ``stored_physical_measures`` members of the domain.
    """
    arrays: dict[str, object] = {
        "stored_score": rows.score,
        "stored_is_good": rows.is_good,
        "stored_is_feasible": rows.is_feasible,
        "stored_requirement_violated": rows.requirement_violated,
        "stored_model_rejected": rows.model_rejected,
        "stored_performance_deficit": rows.performance_deficit,
        "stored_physical_feasibility_deficit": rows.physical_feasibility_deficit,
    }
    for name in _ARCHIVED_ARRAYS:
        value = rows.row_metadata.get(name)
        if value is not None and not name.endswith("_measure"):
            arrays[f"stored_{name}"] = value
    return arrays


def _optimization_arrays(session: XRaySession) -> dict[str, object]:
    """Return the archive arrays of the accepted optimization.

    The arrays include the candidate box, the iteration count, the effective options (what the
    run executed, not the request), the completion, the work plan, the generator state, and the
    per-iteration diagnostics.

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
    a separate ``*_available`` mask. NaN alone cannot distinguish absence from a computed
    NaN.
    """
    optimization = session.optimization
    if optimization is None:
        return {}
    if not isinstance(optimization, BoxOptimizationResult):
        return {
            "optimization_candidate_box": optimization.candidate_box.as_array(),
            "optimization_completion_json": json.dumps(
                _optimization_completion(session), allow_nan=False
            ),
        }
    iterations = optimization.iterations
    work_plan = (
        None if session.optimization_result is None else session.optimization_result.work_plan
    )
    arrays: dict[str, object] = {
        "optimization_candidate_box": optimization.candidate_box.as_array(),
        "optimization_number_iterations": len(iterations),
        "optimization_effective_options_json": json.dumps(
            _portable_value(optimization.effective_options), allow_nan=False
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


def _export_results_table(
    session: XRaySession, filename: str | Path, *, current: ConfigurationCapture | None = None
) -> Path:
    """Write the current projections as a comma-separated values (CSV) table.

    Parameters
    ----------
    session : XRaySession
        Session whose current projections the table stores.
    filename : str | Path
        Destination of the new table. It must not exist.
    current : ConfigurationCapture or None, default=None
        Capture of ``session.domain`` for the freshness check; see
        :meth:`XRaySession.export_results_table`. None captures the inputs now.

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
        If the projections are stale.

    Notes
    -----
    Check freshness and the destination. Then format one block of rows at a time, encode it
    as UTF-8 (Unicode Transformation Format, 8-bit), and append it to a temporary sibling file.
    A failure removes the temporary file, so no partial table is published. Otherwise rename
    the complete file to the destination.

    Blocks of at most 8,192 rows stream from the retained arrays, so no output-sized copy
    exists in memory.
    """
    if not session.projections:
        raise RuntimeError(
            "export_results_table requires evaluated projections; call evaluate_projections first"
        )
    _validate_export_freshness(session, include_optimization=False, current=current)
    header: list[object] = [_spreadsheet_safe_text(item) for item in _csv_header(session)]
    path = Path(filename)
    _require_new_destination(path)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # newline="" keeps the "\r\n" row terminator of the csv writer unchanged.
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for _, block in _iter_csv_blocks(session):
                writer.writerows(block)
        rename_staged(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _export_results_workbook(
    session: XRaySession, filename: str | Path, *, current: ConfigurationCapture | None = None
) -> Path:
    """Write the current projections as an Excel results workbook (XLSX).

    Parameters
    ----------
    session : XRaySession
        Session whose current projections the workbook stores.
    filename : str | Path
        Destination of the new workbook. It must not exist.
    current : ConfigurationCapture or None, default=None
        Capture of ``session.domain`` for the freshness check; see
        :meth:`XRaySession.export_results_workbook`. None captures the inputs now.

    Returns
    -------
    Path
        Path of the written workbook.

    Raises
    ------
    ImportError
        If OpenPyXL is not installed.
    RuntimeError
        If no projections were evaluated.
    FileExistsError
        If the destination exists.
    ValueError
        If the projections are stale, the table is wider than 16,384 columns, or a name or
        unit holds a control character or has more than 32,767 characters in its cell.

    Notes
    -----
    The checks run before anything is written. The rows stream from the retained arrays
    into a write-only OpenPyXL workbook, which is saved to a temporary sibling file and then
    renamed to the destination, so a failure publishes no partial workbook. Every name and
    unit is an explicit text cell: OpenPyXL infers the cell type of a plain string and would
    write a name such as ``#N/A`` as an error value.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell
    except ImportError as error:
        raise ImportError(
            "Excel results workbooks require the optional dependency: "
            "pip install 'designoptpy-core[io]'"
        ) from error
    if not session.projections:
        raise RuntimeError(
            "export_results_workbook requires evaluated projections; "
            "call evaluate_projections first"
        )
    _validate_export_freshness(session, include_optimization=False, current=current)
    columns = [
        _TableColumn("projection", "projection", "projection"),
        _TableColumn("x_variable", "axis", "x_variable"),
        _TableColumn("y_variable", "axis", "y_variable"),
        *_table_columns(session),
    ]
    if len(columns) > _WORKSHEET_COLUMNS:
        raise ValueError(
            f"the results workbook holds at most 16,384 columns; this table has {len(columns):,}"
        )
    headers = _unique_headers([column.name for column in columns])
    variable_names = [item.name for item in session.domain.variables]
    for text in (
        *headers,
        *(column.source for column in columns),
        *(column.unit or "" for column in columns),
        *variable_names,
    ):
        if _XLSX_CONTROL_CHARACTERS.search(text):
            raise ValueError(f"the results workbook cannot store control characters; rename {text}")
    header_row = [_spreadsheet_safe_text(item) for item in headers]
    axis_names = [_spreadsheet_safe_text(name) for name in variable_names]
    sources = [_spreadsheet_safe_text(column.source) for column in columns]
    units = [_spreadsheet_safe_text(column.unit) if column.unit else None for column in columns]
    for text in (*header_row, *axis_names, *sources, *(unit for unit in units if unit)):
        if len(text) > _TEXT_CELL_CHARACTERS:
            raise ValueError(
                "the results workbook holds at most 32,767 characters in a text cell; "
                f"rename '{text[:40]}...', which has {len(text):,} characters"
            )

    def text_cell(sheet: object, text: str) -> object:
        """Return a new write-only cell that holds ``text`` as text.

        Parameters
        ----------
        sheet : object
            Write-only OpenPyXL worksheet that receives the cell.
        text : str
            Name or unit after the apostrophe rule.

        Returns
        -------
        object
            OpenPyXL cell of type ``s`` (text), never a formula or an error value.

        Notes
        -----
        OpenPyXL writes an appended cell and then reuses it for the next value of the row,
        so each row needs new cells.
        """
        cell = WriteOnlyCell(sheet, value=text)
        cell.data_type = "s"
        return cell

    path = Path(filename)
    _require_new_destination(path)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.xlsx")
    workbook = Workbook(write_only=True)
    try:
        sheets = 1
        sheet = workbook.create_sheet("Results")
        sheet.append([text_cell(sheet, item) for item in header_row])
        written = 0
        for panel_index, block in _iter_csv_blocks(session):
            first, second = session.projections[panel_index].dimensions
            for row in block:
                if written == _WORKSHEET_DATA_ROWS:
                    sheets += 1
                    sheet = workbook.create_sheet(f"Results {sheets}")
                    sheet.append([text_cell(sheet, item) for item in header_row])
                    written = 0
                sheet.append(
                    [
                        panel_index,
                        text_cell(sheet, axis_names[first]),
                        text_cell(sheet, axis_names[second]),
                        *(_workbook_cell(value) for value in row),
                    ]
                )
                written += 1
        description = workbook.create_sheet("Columns")
        description.append(["column", "kind", "source", "index", "unit"])
        for header, column, source, unit in zip(header_row, columns, sources, units, strict=True):
            description.append(
                [
                    text_cell(description, header),
                    column.kind,
                    text_cell(description, source),
                    column.index,
                    None if unit is None else text_cell(description, unit),
                ]
            )
        workbook.save(staged)
        rename_staged(staged, path)
    finally:
        workbook.close()
        staged.unlink(missing_ok=True)
    return path


def _workbook_cell(value: object) -> object:
    """Return one table value in its results-workbook cell form.

    Parameters
    ----------
    value : object
        A value of :func:`_iter_csv_blocks`: a float, a Boolean, a fixed text, or ``None``.

    Returns
    -------
    object
        A finite float unchanged, a nonfinite float as the text ``inf``, ``-inf``, or
        ``nan``, and every other value unchanged; ``None`` is a blank cell.

    Notes
    -----
    An XLSX numeric cell cannot hold infinity or NaN, so these values become fixed texts that
    a reader can tell apart from a blank cell.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def _require_new_destination(path: Path) -> None:
    """Raise FileExistsError when the export destination exists.

    Parameters
    ----------
    path : Path
        Validated export destination.

    Returns
    -------
    None
        No return value.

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
    """Return the number of retained projection sample rows.

    Parameters
    ----------
    session : XRaySession
        Session with zero or more retained pair projections.

    Returns
    -------
    int
        Sum of projection sample-row counts. Rows repeated across pairs count once
        for each retained projection; an empty session contributes zero.
    """
    return sum(
        int(projection.source_row_indices.size)
        if isinstance(projection, StoredProjectionEvaluation)
        else int(projection.samples.shape[0])
        for projection in session.projections
    )


def _validate_export_freshness(
    session: XRaySession,
    *,
    include_optimization: bool = True,
    current: ConfigurationCapture | None = None,
) -> None:
    """Reject an export whose retained results no longer describe the current inputs.

    A projection table ignores the optimization; a combined archive also needs a current
    optimization when one is retained.

    Parameters
    ----------
    session : XRaySession
        Session to export.
    include_optimization : bool, default=True
        True for a combined archive.
    current : ConfigurationCapture or None, default=None
        Capture of ``session.domain`` that both checks compare, as in
        :meth:`XRaySession.is_current`. None lets each check capture the inputs.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If a retained result that the export includes is stale.
    """
    if session.projections and not session.is_current("projection", current=current):
        raise ValueError("stale projection results: refresh before export")
    if (
        include_optimization
        and session.optimization is not None
        and not session.is_current("optimization", current=current)
    ):
        raise ValueError("stale optimization results: optimize again before export")


@dataclass(frozen=True, slots=True)
class _TableColumn:
    """Describe one column of a results table before the uniqueness suffix.

    Attributes
    ----------
    name : str
        Heading before the uniqueness suffix, such as ``deficit_q``.
    kind : str
        ``projection``, ``axis``, ``design``, ``measure``, ``deficit``, or ``label``.
    source : str
        The variable name, the quantity name or ``performance_<index>``, or the reserved
        heading of a projection, axis, or label column.
    index : int | None, default=None
        Zero-based variable or quantity index of a design, measure, or deficit column.
    unit : str | None, default=None
        Variable unit of a design column, or quantity unit of a measure column.
    """

    name: str
    kind: str
    source: str
    index: int | None = None
    unit: str | None = None


def _csv_header(session: XRaySession) -> list[str]:
    """Return unique table headings aligned with the retained array widths.

    Parameters
    ----------
    session : XRaySession
        Session with the retained projections.

    Returns
    -------
    list[str]
        Variable, measure, deficit, and label headings in column order, after the suffix
        rule of :func:`_unique_headers`.

    Raises
    ------
    ValueError
        As :func:`_table_columns`.
    """
    return _unique_headers([column.name for column in _table_columns(session)])


def _unique_headers(names: Sequence[str]) -> list[str]:
    """Return the headings with a numeric suffix on every repeat.

    Parameters
    ----------
    names : Sequence[str]
        Headings in column order.

    Returns
    -------
    list[str]
        The headings in order. A heading equal to an earlier output heading after Unicode
        case folding gets the first free suffix ``_1``, ``_2``, and so on.
    """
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


def _table_columns(session: XRaySession) -> list[_TableColumn]:
    """Return the variable, measure, deficit, and label columns of the results table.

    Parameters
    ----------
    session : XRaySession
        Session with the retained projections.

    Returns
    -------
    list[_TableColumn]
        Columns in table order, aligned with the retained array widths.

    Raises
    ------
    ValueError
        If the deficit or raw-measure widths differ between projections, or there are more
        quantity names than deficit columns.

    Notes
    -----
    Deficit columns use the quantity names. Without quantity names, and for deficit columns
    beyond the named quantities, the columns are ``performance_<index>``. Measure columns
    exist only when the projections retain raw performance measures.
    """
    variables = session.domain.variables
    quantities = session.domain.quantities_of_interest
    variable_names = tuple(item.name for item in variables)
    quantity_names = tuple(item.name for item in quantities)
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
        _metadata_matrix(item, "performance_measure").shape[1] for item in session.projections
    }
    if len(raw_widths) > 1:
        raise ValueError("retained raw measure schema must remain consistent")
    raw_width = next(iter(raw_widths), 0)
    raw_names = [
        quantity_names[index] if index < len(quantity_names) else f"performance_{index}"
        for index in range(raw_width)
    ]
    return [
        *(
            _TableColumn(name, "design", name, index, variables[index].unit)
            for index, name in enumerate(variable_names)
        ),
        *(
            _TableColumn(
                f"measure_{name}",
                "measure",
                name,
                index,
                quantities[index].unit if index < len(quantities) else None,
            )
            for index, name in enumerate(raw_names)
        ),
        *(
            _TableColumn(f"deficit_{name}", "deficit", name, index)
            for index, name in enumerate(quantity_names)
        ),
        *(
            _TableColumn(name, "label", name)
            for name in (
                "classification",
                "is_good_performance",
                "is_physically_feasible",
                "is_valid",
                "model_rejected",
            )
        ),
    ]


def _iter_csv_blocks(
    session: XRaySession, block_rows: int = 8192
) -> Iterator[tuple[int, list[list[object]]]]:
    """Yield the table rows of the retained samples in blocks: design, measures, deficits, labels.

    Parameters
    ----------
    session : XRaySession
        Session with the retained projections.
    block_rows : int, default=8192
        Positive largest number of rows of one block.

    Yields
    ------
    tuple[int, list[list[object]]]
        The zero-based index of the retained projection and the rows of one block, each
        aligned with :func:`_csv_header`. Values are Python floats, Booleans, and texts.
        ``model_rejected`` is ``None`` when the projection has no rejection mask.

    Raises
    ------
    ValueError
        If deficits or raw measures do not align with the projection rows.

    Notes
    -----
    Each block converts its slice of every array with one ``tolist`` call, so the cost per
    row is the text formatting, not one NumPy call per value. The class follows this
    precedence: ``Rejected``, then ``PhysicallyInfeasible``, then ``Valid`` for a good row,
    and ``Bad`` otherwise. A stored panel is read once with
    :meth:`StoredProjectionEvaluation.as_projection_evaluation`, because each of its
    properties selects a new copy of its rows.
    """
    for panel_index, panel in enumerate(session.projections):
        projection = (
            panel.as_projection_evaluation()
            if isinstance(panel, StoredProjectionEvaluation)
            else panel
        )
        rows = projection.samples.shape[0]
        deficit = (
            np.zeros((rows, 0))
            if projection.performance_deficit is None
            else np.asarray(projection.performance_deficit)
        )
        if deficit.ndim != 2 or deficit.shape[0] != rows:
            raise ValueError("retained performance deficits do not align with projection rows")
        raw_measures = _metadata_matrix(projection, "performance_measure")
        for start in range(0, rows, block_rows):
            block = slice(start, min(start + block_rows, rows))
            good = np.asarray(projection.is_good[block], dtype=bool)
            feasible = np.asarray(projection.is_feasible[block], dtype=bool)
            rejected_mask = (
                np.zeros(good.shape, dtype=bool)
                if projection.model_rejected is None
                else np.asarray(projection.model_rejected[block], dtype=bool)
            )
            classification = np.select(
                [rejected_mask, ~feasible, good],
                ["Rejected", "PhysicallyInfeasible", "Valid"],
                "Bad",
            ).tolist()
            valid = (good & feasible & ~rejected_mask).tolist()
            rejected: list[bool] | list[None] = (
                [None] * good.size if projection.model_rejected is None else rejected_mask.tolist()
            )
            labels = zip(
                classification, good.tolist(), feasible.tolist(), valid, rejected, strict=True
            )
            yield (
                panel_index,
                [
                    [*design, *measures, *deficits, *label]
                    for design, measures, deficits, label in zip(
                        projection.samples[block].tolist(),
                        raw_measures[block].tolist(),
                        deficit[block].tolist(),
                        labels,
                        strict=True,
                    )
                ],
            )


def _metadata_value(projection: ProjectionPanel, name: str) -> object | None:
    """Return one named entry of the evaluator metadata, or None when it is absent.

    The metadata can be a mapping or an object with attributes. None keeps an absent
    value distinct from a numeric value such as zero.

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Projection whose evaluator metadata is read.
    name : str
        Channel name.

    Returns
    -------
    object | None
        The named value, or ``None`` when it is absent. A stored panel selects only the
        requested array, not every metadata array.
    """
    if isinstance(projection, StoredProjectionEvaluation):
        if name == "source_row_indices":
            return projection.source_row_indices
        value = projection.rows.row_metadata.get(name)
        return None if value is None else value[projection.source_row_indices]
    metadata = projection.evaluation_metadata
    if isinstance(metadata, Mapping):
        return metadata.get(name)
    return getattr(metadata, name, None)


def _metadata_matrix(projection: ProjectionPanel, name: str) -> np.ndarray:
    """Return a numeric metadata array as a row-aligned float matrix.

    An absent array gives shape ``(rows, 0)``: no columns, and no invented values.

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Projection whose evaluator metadata is read.
    name : str
        Channel name.

    Returns
    -------
    numpy.ndarray, shape (rows, n_columns)
        The array as floats, or an empty-column matrix.

    Raises
    ------
    ValueError
        If the array is not a matrix with one row per projection sample.
    """
    rows = (
        projection.source_row_indices.size
        if isinstance(projection, StoredProjectionEvaluation)
        else projection.samples.shape[0]
    )
    value = _metadata_value(projection, name)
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
