# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Save the numerical evidence of a multidisciplinary design optimization (MDO) run.

A replay contains the retained model evaluations, feedback sweeps and the final check.
An evaluation can be a whole batch of probes. Its number never implies acceptance by
an optimizer. The archive keeps the Point solver's summary and iteration endpoints.
Keep the live result for method-specific fields, backend data, callbacks and options.
The file uses the Core run-results format, including its tags for unavailable values.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import overload

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io import RunResultsValue, read_run_results, write_run_results
from designoptpy.mdo.analysis import AnalysisResult, Sweep, _discrepancies
from designoptpy.mdo.coordination import (
    CoordinationResult,
    CoordinationStep,
    Decision,
    Metric,
    _setting,
    _solver_settings,
)
from designoptpy.mdo.formulation import MDF, MdoResult, Observation

from ._archive_fields import (
    _count,
    _Data,
    _fields,
    _flag,
    _indices,
    _items,
    _matrix,
    _names,
    _nonnegative,
    _number,
    _text,
    _vector,
)
from .attempts import AnalysisAttempt, decode_attempts, encode_attempts
from .incumbent import FeasibleDesign

_FORMAT = "designopt.mdo/3"
_COORDINATION_FORMAT = "designopt.mdo.coordination/2"


@dataclass(frozen=True, slots=True, eq=False)
class TrialRecord(ImmutableArrayRecord):
    """Retained rows of one evaluation, in the order sent to the model.

    Attributes
    ----------
    number : int
        Original evaluation number, starting at one.
    packed, values : FloatArray
        Optimizer rows and corresponding rows of designs followed by computed outputs.
    objectives : FloatArray
        One cost per row, empty when only the analysis ran.
    inequalities, equalities, consistency : FloatArray
        Design residuals and target minus response. Absent groups have zero columns.
    scaled_consistency : FloatArray
        Signed target discrepancies in solver units.
    governing, scaled_governing : FloatArray
        Governing equations before and after scaling for a full-state formulation.
    sweeps : tuple[Sweep, ...]
        Recorded feedback updates with their original batch row numbers.
    converged, scaled_error : BoolArray, FloatArray
        Per-row agreement and largest scaled equation or target error.
    sweep_counts : IntArray
        Total sweeps per row, including those omitted from the history.
    discipline_rows : int
        Cumulative discipline rows through this evaluation.
    elapsed_seconds : float
        Time spent in this evaluation.
    fallback : bool
        True if this batch records the retry analysis.
    local_error : FloatArray
        Largest scaled local governing residual per row.
    """

    number: int
    packed: FloatArray
    values: FloatArray
    objectives: FloatArray
    inequalities: FloatArray
    equalities: FloatArray
    consistency: FloatArray
    scaled_consistency: FloatArray
    governing: FloatArray
    scaled_governing: FloatArray
    sweeps: tuple[Sweep, ...]
    converged: BoolArray
    scaled_error: FloatArray
    sweep_counts: IntArray
    discipline_rows: int
    elapsed_seconds: float
    fallback: bool
    local_error: FloatArray

    @property
    def agreement_error(self) -> FloatArray:
        """Include the terminal local equations in the design verification."""
        return np.maximum(self.scaled_error, self.local_error)


@dataclass(frozen=True, slots=True, eq=False)
class RunRecord(ImmutableArrayRecord):
    """Replay data independent of the original model and its callbacks.

    Attributes
    ----------
    architecture : str
        Analysis or monolithic formulation name in lower case.
    design_names, output_names, coupling_names : tuple[str, ...]
        Scalar column labels in declaration order. Targets occupy the last packed columns.
    state_names, governing_names : tuple[str, ...]
        Local state and governing equation labels in discipline order.
    governing_scales : FloatArray
        Positive scales in governing equation order.
    groups : tuple[tuple[str, ...], ...]
        Feedback columns in each analysis group. Acyclic groups have empty tuples.
    coupling_scales : FloatArray
        Positive scales in coupling order.
    tolerance, constraint_tolerance : float
        Agreement threshold and optimizer constraint tolerance. For analysis alone
        both fields hold the analysis threshold.
    settings : Mapping[str, RunResultsValue]
        Layout, bounds, initial values and numerical options.
    history : tuple[TrialRecord, ...]
        Retained evaluations, or one batch for a standalone analysis.
    final, failed_analysis : TrialRecord or None
        Returned candidate and failed feedback solve, when available.
    status, success : str, bool
        Original run stop and verdict. Analysis succeeds when all rows converge.
    feasible, consistent, constraints_satisfied : bool or None
        Original checks. A standalone analysis tests only agreement.
    n_evaluations, cache_hits : int
        Complete evaluation and reuse counts.
    calls, rows : Mapping[str, int]
        Work by discipline, including final checks.
    elapsed_seconds : float
        Total duration of the numerical run.
    point : Mapping[str, RunResultsValue] or None
        Point summary and iteration endpoints in solver coordinates.
        Multiply design coordinates by design_scales for physical values.
    local_failure : Mapping[str, RunResultsValue] or None
        Failed local equation solve with its discipline, batch row and residual evidence.
    attempts : tuple[AnalysisAttempt, ...]
        Retained feedback attempts, including interrupted retries.
    first_feasible, best_feasible : FeasibleDesign or None
        First and least costly feasible probes, independent of history retention.
    """

    architecture: str
    design_names: tuple[str, ...]
    output_names: tuple[str, ...]
    coupling_names: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    coupling_scales: FloatArray
    tolerance: float
    constraint_tolerance: float
    settings: Mapping[str, RunResultsValue]
    history: tuple[TrialRecord, ...]
    final: TrialRecord | None
    failed_analysis: TrialRecord | None
    status: str
    success: bool
    feasible: bool | None
    consistent: bool | None
    constraints_satisfied: bool | None
    n_evaluations: int
    cache_hits: int
    calls: Mapping[str, int]
    rows: Mapping[str, int]
    elapsed_seconds: float
    point: Mapping[str, RunResultsValue] | None
    state_names: tuple[str, ...]
    governing_names: tuple[str, ...]
    governing_scales: FloatArray
    local_failure: Mapping[str, RunResultsValue] | None
    attempts: tuple[AnalysisAttempt, ...]
    first_feasible: FeasibleDesign | None
    best_feasible: FeasibleDesign | None


@dataclass(frozen=True, slots=True, eq=False)
class CoordinationRecord(ImmutableArrayRecord):
    """Replay the decisions of a distributed optimization without the model.

    Attributes
    ----------
    architecture : str
        Coordination method identifier.
    design_names, output_names, coupling_names : tuple[str, ...]
        Scalar labels in declaration order.
    groups : tuple[tuple[str, ...], ...]
        Feedback labels for each analysis group.
    coupling_scales : FloatArray
        Positive scales in coupling order.
    tolerance : float
        Nonnegative tolerance for constraints and consistency.
    settings : Mapping[str, RunResultsValue]
        Model layout, bounds, initial values and method options.
    history, final : tuple[CoordinationStep, ...], CoordinationStep or None
        Retained coordination steps and last complete step, if any.
    pending : tuple[Decision, ...]
        Decisions after the last complete step.
    status, success : str, bool
        Original method stop and verdict.
    feasible, consistent, constraints_satisfied : bool or None
        Checks at the last submitted design. None when unavailable.
    calls, rows : Mapping[str, int]
        Actual work per discipline, including failed attempts.
    elapsed_seconds : float
        Duration of the numerical run.
    first_feasible, best_feasible : FeasibleDesign or None
        First and least costly feasible submissions, independent of history retention.
    """

    architecture: str
    design_names: tuple[str, ...]
    output_names: tuple[str, ...]
    coupling_names: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    coupling_scales: FloatArray
    tolerance: float
    settings: Mapping[str, RunResultsValue]
    history: tuple[CoordinationStep, ...]
    final: CoordinationStep | None
    pending: tuple[Decision, ...]
    status: str
    success: bool
    feasible: bool | None
    consistent: bool | None
    constraints_satisfied: bool | None
    calls: Mapping[str, int]
    rows: Mapping[str, int]
    elapsed_seconds: float
    first_feasible: FeasibleDesign | None
    best_feasible: FeasibleDesign | None

    @property
    def design(self) -> FloatArray | None:
        """Return the last submitted design, when available."""
        return None if self.final is None else self.final.design

    @property
    def objective_value(self) -> float | None:
        """Return the original cost of the last submitted design, when available."""
        return None if self.final is None else self.final.objective_value


def _analysis_trial(
    result: AnalysisResult, number: int, rows: int, *, fallback: bool = False
) -> TrialRecord:
    """Preserve the last attempted values, even for rows that did not converge."""
    designs = result.values[:, : result.problem.design_width]
    empty = np.empty((len(designs), 0))
    return TrialRecord(
        number,
        designs,
        result.values,
        np.empty(0),
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        result.history,
        result.converged,
        result.scaled_error,
        result.sweeps,
        rows,
        result.elapsed_seconds,
        fallback,
        result.local_error,
    )


def _trial(item: Observation, tolerance: float, method: MDF | None) -> TrialRecord:
    """Keep feedback evidence or derive target agreement from the observed differences."""
    if item.analysis is None:
        error = np.maximum(
            np.max(np.abs(item.scaled_consistency), axis=1, initial=0.0),
            np.max(np.abs(item.scaled_governing), axis=1, initial=0.0),
        )
        agreed = error <= tolerance
        counts = np.zeros(len(item.packed), dtype=np.int64)
        sweeps: tuple[Sweep, ...] = ()
    else:
        error = item.analysis.scaled_error
        agreed = item.analysis.converged
        counts = item.analysis.sweeps
        sweeps = item.analysis.history
    return TrialRecord(
        item.number,
        item.packed,
        item.values,
        item.objectives,
        item.inequalities,
        item.equalities,
        item.consistency,
        item.scaled_consistency,
        item.governing,
        item.scaled_governing,
        sweeps,
        agreed,
        error,
        counts,
        item.discipline_rows,
        item.elapsed_seconds,
        method is not None
        and item.analysis is not None
        and item.analysis.options is method.fallback,
        item.local_error,
    )


@overload
def record_run(result: MdoResult | AnalysisResult) -> RunRecord: ...


@overload
def record_run(result: CoordinationResult) -> CoordinationRecord: ...


def record_run(
    result: MdoResult | AnalysisResult | CoordinationResult,
) -> RunRecord | CoordinationRecord:
    """Extract a callback-free replay from a live analysis or optimization result."""
    problem = result.problem
    designs = tuple(d[i].name for d in problem.designs for i in range(d.width))
    outputs = tuple(y[i].name for y in problem.outputs for i in range(y.width))
    couplings = tuple(c.name for c in problem.couplings)
    groups = tuple(tuple(c.name for c in g.feedback) for g in problem.groups)
    scales = np.array([s for y in problem.outputs for s in y.scale])
    scales = scales[[c - problem.design_width for c in problem.coupling_columns]]
    settings: _Data = {
        "initial_design": problem.initial_design.tolist(),
        "design_scales": problem.design_scales.tolist(),
        "lower": problem.lower.tolist(),
        "upper": problem.upper.tolist(),
        "owner": [d.owner for d in problem.designs for _ in range(d.width)],
        "output_lower": [float(x) for y in problem.outputs for x in y.lower],
        "output_upper": [float(x) for y in problem.outputs for x in y.upper],
        "output_scales": [float(x) for y in problem.outputs for x in y.scale],
        "initial_states": [float(x) for s in problem.states for x in s.initial],
        "state_lower": [float(x) for s in problem.states for x in s.lower],
        "state_upper": [float(x) for s in problem.states for x in s.upper],
        "history_options": asdict(result.history_options),
        "disciplines": [
            {
                "name": d.name,
                "inputs": list(problem.input_columns(d)),
                "outputs": list(problem.output_columns(d)),
                "states": [s.name for s in d.states],
                "algebraic": d.algebraic,
                "has_residual": d.residual is not None,
                "has_jacobian": d.jacobian is not None,
                "local_solve": None
                if d.local_solve is None
                else {
                    "initial_outputs": d.local_solve.initial_outputs.tolist(),
                    "tolerance": d.local_solve.options.residual_tolerance,
                    "max_iterations": d.local_solve.options.max_iterations,
                },
            }
            for d in problem.disciplines
        ],
        "group_order": [[d.name for d in g.disciplines] for g in problem.groups],
    }
    for kind, terms in (
        ("objectives", problem.objectives),
        ("inequalities", problem.inequalities),
        ("equalities", problem.equalities),
    ):
        settings[kind] = [
            {
                "inputs": list(problem.input_columns(t)),
                "width": t.width,
                "owner": t.owner,
                "has_jacobian": t.jacobian is not None,
            }
            for t in terms
        ]
    if isinstance(result, CoordinationResult):
        settings["coordination_options"] = _setting(result.options)
        settings["method"] = dict(result.settings)
        settings["initial_outputs"] = result.initial_outputs.tolist()
        settings["max_discipline_rows"] = result.max_discipline_rows
        return CoordinationRecord(
            result.architecture,
            designs,
            outputs,
            couplings,
            groups,
            scales,
            result.tolerance,
            settings,
            result.history,
            result.final,
            result.pending,
            result.status,
            result.success,
            result.feasible,
            result.consistent,
            result.constraints_satisfied,
            result.calls,
            result.rows,
            result.elapsed_seconds,
            result.first_feasible,
            result.best_feasible,
        )
    if isinstance(result, AnalysisResult):
        settings["analysis"] = asdict(result.options)
        settings["initial_feedback"] = result.initial_couplings.tolist()
        analysis = _analysis_trial(result, 1, sum(result.rows.values()))
        ok = bool(np.all(result.converged))
        return RunRecord(
            "analysis",
            designs,
            outputs,
            couplings,
            groups,
            scales,
            result.options.tolerance,
            result.options.tolerance,
            settings,
            (analysis,),
            analysis,
            None,
            "converged" if ok else "analysis_failed",
            ok,
            None,
            ok,
            None,
            1,
            0,
            result.calls,
            result.rows,
            result.elapsed_seconds,
            None,
            problem.state_names,
            problem.governing_names,
            problem.governing_scales,
            None,
            (),
            None,
            None,
        )
    tolerance = result.tolerance
    method = result.architecture if isinstance(result.architecture, MDF) else None
    settings["gradient"] = result.architecture.gradient
    settings["method"] = _setting(result.architecture)
    settings["solver_options"] = _solver_settings(result.solver, result.solver_options)
    settings["packed_lower"] = result.packed_bounds.lower.tolist()
    settings["packed_upper"] = result.packed_bounds.upper.tolist()
    if isinstance(result.architecture, MDF):
        settings["analysis"] = asdict(result.architecture.analysis)
        tolerance = result.architecture.analysis.tolerance
    settings.update(
        {
            "solver": result.solver,
            "max_discipline_rows": result.max_discipline_rows,
            "initial_couplings": list(result.initial_couplings),
            "initial_outputs": list(result.initial_outputs),
        }
    )
    point: _Data | None = None
    if (run := result.point_result) is not None:
        point = {
            "status": run.status.value,
            "solver_status": None if run.solver_status is None else run.solver_status.value,
            "success": run.success,
            "feasible": run.feasible,
            "message": run.message,
            "counts": asdict(run.counts),
            "n_iterations": run.n_iterations,
            "initial_point": run.initial_point.tolist(),
            "initial_objective_value": run.initial_objective_value,
            "elapsed_seconds": run.elapsed_seconds,
            "constraint_violation": run.constraint_violation,
            "history": [
                {
                    "iteration": step.iteration,
                    "point": step.point.tolist(),
                    "objective_value": step.objective_value,
                }
                for step in run.history
            ],
            "point": run.point.tolist(),
            "objective_value": run.objective_value,
        }
    history = tuple(_trial(t, tolerance, method) for t in result.history)
    final = None if result.final is None else _trial(result.final, tolerance, method)
    failed = (
        None
        if result.failed_analysis is None
        else _analysis_trial(
            result.failed_analysis,
            result.n_evaluations + 1,
            sum(result.rows.values()),
            fallback=method is not None and result.failed_analysis.options is method.fallback,
        )
    )
    local_failure: _Data | None = None
    if (failure := result.local_failure) is not None:
        local = failure.result
        local_failure = {
            "discipline": failure.name,
            "row": failure.row,
            "status": local.status.value,
            "message": local.message,
            "point": local.point.tolist(),
            "residuals": None if local.final_residuals is None else local.final_residuals.tolist(),
            "residual_norm": local.residual_norm,
            "counts": asdict(local.counts),
            "n_iterations": local.n_iterations,
        }
    return RunRecord(
        type(result.architecture).__name__.lower(),
        designs,
        outputs,
        couplings,
        groups,
        scales,
        tolerance,
        result.tolerance,
        settings,
        history,
        final,
        failed,
        result.status,
        result.success,
        result.feasible,
        result.consistent,
        result.constraints_satisfied,
        result.n_evaluations,
        result.cache_hits,
        result.calls,
        result.rows,
        result.elapsed_seconds,
        point,
        problem.state_names,
        problem.governing_names,
        problem.governing_scales,
        local_failure,
        result.attempts,
        result.first_feasible,
        result.best_feasible,
    )


def _metric_data(metrics: Mapping[str, Metric]) -> list[RunResultsValue]:
    """Keep array shapes, even when a subproblem has no active constraints."""
    data: list[RunResultsValue] = []
    for name, value in metrics.items():
        if isinstance(value, np.ndarray):
            data.append(
                {"name": name, "shape": list(value.shape), "data": [float(x) for x in value.flat]}
            )
        else:
            data.append({"name": name, "data": value})
    return data


def _decision_data(decision: Decision) -> _Data:
    return {
        "label": decision.label,
        "status": decision.status,
        "metrics": _metric_data(decision.metrics),
        "solver": decision.solver,
        "solver_options": decision.solver_options,
    }


def _step_data(step: CoordinationStep) -> _Data:
    data: _Data = {
        f.name: getattr(step, f.name)
        for f in fields(step)
        if f.name not in ("metrics", "decisions")
    }
    data["decisions"] = [_decision_data(d) for d in step.decisions]
    data["metrics"] = _metric_data(step.metrics)
    return data


def write_results(
    folder: str | Path,
    result: MdoResult | AnalysisResult | CoordinationResult | RunRecord | CoordinationRecord,
) -> Path:
    """Write a numerical replay to Results.json in an existing run folder.

    Parameters
    ----------
    folder : str or Path
        Directory that will hold the file.
    result : MdoResult, AnalysisResult, CoordinationResult, RunRecord or CoordinationRecord
        Numerical run. Retention options apply before this export.

    Returns
    -------
    Path
        Path to the saved file.

    Raises
    ------
    OSError, ValueError
        The run folder or recorded values cannot be written. See
        :func:`designoptpy.core.io.write_run_results`.
    """
    r = result if isinstance(result, (RunRecord, CoordinationRecord)) else record_run(result)
    settings = {
        "format": _COORDINATION_FORMAT if isinstance(r, CoordinationRecord) else _FORMAT,
        "architecture": r.architecture,
        "design_names": r.design_names,
        "output_names": r.output_names,
        "coupling_names": r.coupling_names,
        "groups": r.groups,
        "coupling_scales": r.coupling_scales,
        "tolerance": r.tolerance,
        "model": r.settings,
    }
    results: dict[str, object] = {
        "first_feasible": None if r.first_feasible is None else asdict(r.first_feasible),
        "best_feasible": None if r.best_feasible is None else asdict(r.best_feasible),
        "status": r.status,
        "success": r.success,
        "feasible": r.feasible,
        "consistent": r.consistent,
        "constraints_satisfied": r.constraints_satisfied,
        # User names may include Core's reserved JSON key "state".
        "work": [{"name": k, "calls": v, "rows": r.rows[k]} for k, v in r.calls.items()],
    }
    if isinstance(r, CoordinationRecord):
        results.update(
            {
                "history": [_step_data(step) for step in r.history],
                "final": None if r.final is None else _step_data(r.final),
                "pending": [_decision_data(d) for d in r.pending],
            }
        )
    else:
        settings.update(
            {
                "constraint_tolerance": r.constraint_tolerance,
                "state_names": r.state_names,
                "governing_names": r.governing_names,
                "governing_scales": r.governing_scales,
            }
        )
        results.update(
            {
                "attempts": encode_attempts(r.attempts),
                "n_evaluations": r.n_evaluations,
                "cache_hits": r.cache_hits,
                "history": [asdict(t) for t in r.history],
                "final": None if r.final is None else asdict(r.final),
                "failed_analysis": None if r.failed_analysis is None else asdict(r.failed_analysis),
                "point": r.point,
                "local_failure": r.local_failure,
            }
        )
    return write_run_results(
        folder,
        run_name="mdo",
        elapsed_seconds=r.elapsed_seconds,
        settings=settings,
        results=results,
    )


def _read_trial(
    data: _Data,
    groups: tuple[tuple[str, ...], ...],
    designs: int,
    outputs: int,
    targets: int,
    equations: int,
    model: _Data,
    *,
    analysis: bool,
    tolerance: float,
) -> TrialRecord:
    """Rebuild a retained batch and validate its layout before indexing the data."""
    fallback = _flag(data["fallback"])
    if fallback:
        retry = _fields(_fields(model["method"])["fallback"])
        tolerance = _nonnegative(retry["tolerance"])
    n = len(_items(data["packed"]))

    def constraints(kind: str) -> FloatArray:
        width = (
            0 if analysis else sum(_count(_fields(term)["width"]) for term in _items(model[kind]))
        )
        return _matrix(data[kind], n, width)

    sweeps: list[Sweep] = []
    for value in _items(data["sweeps"]):
        raw = _fields(value)
        group, number = _count(raw["group"]), _count(raw["number"])
        rows = _indices(raw["rows"])
        if (
            group >= len(groups)
            or not groups[group]
            or targets
            or equations
            or number == 0
            or not len(rows)
            or np.any(rows >= n)
            or np.unique(rows).size != rows.size
        ):
            raise ValueError("Invalid group, sweep number or row indices.")
        width = len(groups[group])
        error = _vector(raw["scaled_error"])
        if len(error) != len(rows) or np.any(~(error >= 0)):
            raise ValueError("Invalid sweep error.")
        sweeps.append(
            Sweep(
                group,
                number,
                rows,
                _matrix(raw["incoming"], len(rows), width),
                _matrix(raw["outgoing"], len(rows), width),
                _matrix(raw["residuals"], len(rows), width),
                error,
            )
        )
    converged = np.asarray([_flag(v) for v in _items(data["converged"])], dtype=bool)
    error = _vector(data["scaled_error"])
    local_error = _vector(data["local_error"])
    if len(local_error) != n or not np.all(local_error >= 0):
        raise ValueError("Invalid local governing error.")
    counts = _indices(data["sweep_counts"])
    objectives = _vector(data["objectives"])
    packed = _matrix(data["packed"], n, designs + equations + targets)
    values = _matrix(data["values"], n, designs + outputs)
    scaled_consistency = _matrix(data["scaled_consistency"], n, targets)
    scaled_governing = _matrix(data["scaled_governing"], n, equations)
    if targets or equations:
        checked = np.maximum(
            np.max(np.abs(scaled_consistency), axis=1, initial=0.0),
            np.max(np.abs(scaled_governing), axis=1, initial=0.0),
        )
        if not np.array_equal(checked, error):
            raise ValueError("Scaled MDO errors disagree with the recorded equations.")
    if equations and not np.array_equal(packed[:, : designs + outputs], values):
        raise ValueError("Full-state output columns disagree with the solver variables.")
    number = _count(data["number"])
    if (
        number == 0
        or not np.isfinite(packed).all()
        or not np.array_equal(packed[:, :designs], values[:, :designs])
        or not np.array_equal(converged, error <= tolerance)
        or len(error) != n
        or np.any(~(error >= 0))
        or len(counts) != n
        or len(objectives) != (0 if analysis else n)
    ):
        raise ValueError("Invalid MDO evaluation evidence.")
    return TrialRecord(
        number,
        packed,
        values,
        objectives,
        constraints("inequalities"),
        constraints("equalities"),
        _matrix(data["consistency"], n, targets),
        scaled_consistency,
        _matrix(data["governing"], n, equations),
        scaled_governing,
        tuple(sweeps),
        converged,
        error,
        counts,
        _count(data["discipline_rows"]),
        _nonnegative(data["elapsed_seconds"]),
        fallback,
        local_error,
    )


def _read_metrics(value: RunResultsValue) -> dict[str, Metric]:
    result: dict[str, Metric] = {}
    for item in _items(value):
        data = _fields(item)
        name = _text(data["name"])
        if name in result:
            raise ValueError("Repeated coordination metric.")
        if "shape" in data:
            shape = tuple(_count(v) for v in _items(data["shape"]))
            result[name] = _vector(data["data"]).reshape(shape)
        else:
            result[name] = _number(data["data"])
    return result


def _read_decisions(value: RunResultsValue) -> tuple[Decision, ...]:
    decisions: list[Decision] = []
    for item in _items(value):
        data = _fields(item)
        decisions.append(
            Decision(
                _text(data["label"]),
                _text(data["status"]),
                _read_metrics(data["metrics"]),
                None if data["solver"] is None else _text(data["solver"]),
                data["solver_options"],
            )
        )
    return tuple(decisions)


def _read_step(
    value: RunResultsValue,
    model: _Data,
    designs: int,
    outputs: int,
    tolerance: float,
) -> CoordinationStep:
    """Validate the submitted proposal against the recorded verification pass."""
    data = _fields(value)
    step = CoordinationStep(
        _count(data["number"]),
        _vector(data["design"]),
        _vector(data["outputs"]),
        _vector(data["responses"]),
        _vector(data["consistency"]),
        _vector(data["mismatch"]),
        _number(data["objective_value"]),
        _vector(data["inequalities"]),
        _vector(data["equalities"]),
        _number(data["scaled_error"]),
        _number(data["violation"]),
        _flag(data["feasible"]),
        _count(data["discipline_rows"]),
        _nonnegative(data["elapsed_seconds"]),
        _read_decisions(data["decisions"]),
        _read_metrics(data["metrics"]),
        _nonnegative(data["local_error"]),
        None if data["response_check"] is None else _vector(data["response_check"]),
    )
    scales = _vector(model["output_scales"])
    lower, upper = _vector(model["lower"]), _vector(model["upper"])
    if (
        step.number == 0
        or len(step.design) != designs
        or len(lower) != designs
        or len(upper) != designs
        or len(step.outputs) != outputs
        or len(step.responses) != outputs
        or len(scales) != outputs
        or not np.all(np.isfinite(scales) & (scales > 0))
        or not np.isfinite(step.design).all()
        or not np.isfinite(step.outputs).all()
        or not np.isfinite(step.responses).all()
    ):
        raise ValueError("Invalid MDO coordination proposal.")
    raw, scaled = _discrepancies(step.outputs[None, :], step.responses[None, :], scales)
    error = max(np.max(np.abs(scaled)), np.max(np.abs(step.mismatch), initial=0.0))
    if not np.isfinite(step.mismatch).all():
        error = np.inf
    error = max(error, step.local_error)
    if step.response_check is not None:
        if len(step.response_check) != outputs or not np.isfinite(step.response_check).all():
            raise ValueError("Invalid recomputed response check.")
        _, outgoing = _discrepancies(step.responses[None, :], step.response_check[None, :], scales)
        error = max(error, np.max(np.abs(outgoing)))
    elif error <= tolerance:
        linked = [
            i - designs
            for block in _items(model["disciplines"])
            for i in _indices(_fields(block)["inputs"])
            if i >= designs
        ]
        if not np.array_equal(step.outputs[linked], step.responses[linked]):
            raise ValueError("Missing verification of the recomputed responses.")
    violation = max(
        np.max(step.inequalities, initial=0.0), np.max(np.abs(step.equalities), initial=0.0)
    )
    feasible = bool(
        np.all((step.design >= lower) & (step.design <= upper))
        and error <= tolerance
        and violation <= tolerance
    )
    if (
        not np.array_equal(step.consistency, raw[0])
        or step.scaled_error != error
        or step.violation != violation
        or step.feasible != feasible
    ):
        raise ValueError("MDO coordination verdict disagrees with the verified proposal.")
    return step


def read_results(
    path: str | Path, *, input_limits: InputLimits | None = None
) -> RunRecord | CoordinationRecord:
    """Read the recorded data without loading or running the original model.

    Parameters
    ----------
    path : str or Path
        Results.json written by :func:`write_results`.
    input_limits : InputLimits or None
        Limits on the file size. None selects Core's defaults.

    Returns
    -------
    RunRecord or CoordinationRecord
        Numerical evidence for inspection and plotting. Distributed methods return
        a CoordinationRecord.

    Raises
    ------
    OSError
        The file cannot be read.
    ValueError
        Unknown format, inconsistent layout or invalid numerical record.
    """
    document = read_run_results(path, input_limits=input_limits)
    try:
        settings = _fields(document["settings"])
        results = _fields(document["results"])
        distributed = settings.get("format") == _COORDINATION_FORMAT
        if settings.get("format") != _FORMAT and not distributed:
            raise ValueError("Expected a DesignOpt MDO results file.")
        architecture = _text(settings["architecture"])
        if not distributed and architecture not in ("analysis", "mdf", "idf", "sand", "aao"):
            raise ValueError("Unknown MDO architecture.")
        designs = _names(settings["design_names"])
        outputs = _names(settings["output_names"])
        couplings = _names(settings["coupling_names"])
        groups = tuple(_names(group) for group in _items(settings["groups"]))
        scales = _vector(settings["coupling_scales"])
        tolerance = _nonnegative(settings["tolerance"])
        model = _fields(settings["model"])
        if (
            not designs
            or not outputs
            or not groups
            or len(set(designs + outputs)) != len(designs) + len(outputs)
            or len(set(couplings)) != len(couplings)
            or not set(couplings) <= set(outputs)
            or any(not set(g) <= set(couplings) for g in groups)
            or len(scales) != len(couplings)
            or not np.all(np.isfinite(scales) & (scales > 0))
        ):
            raise ValueError("Invalid MDO column layout or coupling scales.")
        calls: dict[str, int] = {}
        rows: dict[str, int] = {}
        for entry in _items(results["work"]):
            work = _fields(entry)
            name = _text(work["name"])
            if name in calls:
                raise ValueError("Repeated discipline work record.")
            calls[name] = _count(work["calls"])
            rows[name] = _count(work["rows"])

        def check(name: str) -> bool | None:
            return None if results[name] is None else _flag(results[name])

        limit = tolerance if distributed else _nonnegative(settings["constraint_tolerance"])

        def observation(name: str) -> FeasibleDesign | None:
            if results[name] is None:
                return None
            data = _fields(results[name])
            point_data = FeasibleDesign(
                _vector(data["design"]),
                _vector(data["outputs"]),
                _number(data["objective_value"]),
                _count(data["number"]),
                _count(data["row"]),
                _count(data["discipline_rows"]),
                _nonnegative(data["scaled_error"]),
                _nonnegative(data["violation"]),
            )
            if (
                architecture == "analysis"
                or not point_data.number
                or (distributed and point_data.row)
                or point_data.discipline_rows > sum(rows.values())
                or len(point_data.design) != len(designs)
                or len(point_data.outputs) != len(outputs)
                or not np.isfinite(point_data.objective_value)
                or not np.isfinite(point_data.outputs).all()
                or not np.isfinite(point_data.design).all()
                or not np.all(point_data.design >= _vector(model["lower"]))
                or not np.all(point_data.design <= _vector(model["upper"]))
                or max(point_data.scaled_error, point_data.violation) > limit
            ):
                raise ValueError("Invalid feasible observation.")
            return point_data

        first, best = observation("first_feasible"), observation("best_feasible")
        if (first is None) != (best is None) or (
            first is not None
            and best is not None
            and (
                (first.number, first.row) > (best.number, best.row)
                or first.discipline_rows > best.discipline_rows
                or first.objective_value < best.objective_value
            )
        ):
            raise ValueError("Inconsistent feasible observations.")
        if distributed:

            def step(value: RunResultsValue) -> CoordinationStep:
                return _read_step(value, model, len(designs), len(outputs), tolerance)

            last = None if results["final"] is None else step(results["final"])
            coordinated = CoordinationRecord(
                architecture,
                designs,
                outputs,
                couplings,
                groups,
                scales,
                tolerance,
                model,
                tuple(step(t) for t in _items(results["history"])),
                last,
                _read_decisions(results["pending"]),
                _text(results["status"]),
                _flag(results["success"]),
                check("feasible"),
                check("consistent"),
                check("constraints_satisfied"),
                calls,
                rows,
                _nonnegative(document["elapsed_seconds"]),
                first,
                best,
            )
            if (
                coordinated.feasible != (None if last is None else last.feasible)
                or coordinated.consistent
                != (None if last is None else last.scaled_error <= tolerance)
                or coordinated.constraints_satisfied
                != (None if last is None else last.violation <= tolerance)
                or coordinated.success
                != (coordinated.status == "converged" and coordinated.feasible is True)
                or (coordinated.history and coordinated.history[-1] != last)
            ):
                raise ValueError("MDO coordination status disagrees with the final step.")
            return coordinated

        states = _names(settings["state_names"])
        equations = _names(settings["governing_names"])
        equation_scales = _vector(settings["governing_scales"])
        if (
            len(equations) != len(states) + len(outputs)
            or len(equation_scales) != len(equations)
            or not np.all(np.isfinite(equation_scales) & (equation_scales > 0))
        ):
            raise ValueError("Invalid MDO governing equation layout.")

        def trial(value: RunResultsValue, *, failed: bool = False) -> TrialRecord:
            return _read_trial(
                _fields(value),
                groups,
                len(designs),
                len(outputs),
                len(couplings) if architecture in ("idf", "aao") and not failed else 0,
                len(equations) if architecture in ("sand", "aao") and not failed else 0,
                model,
                analysis=architecture == "analysis" or failed,
                tolerance=tolerance,
            )

        record = RunRecord(
            architecture,
            designs,
            outputs,
            couplings,
            groups,
            scales,
            tolerance,
            _nonnegative(settings["constraint_tolerance"]),
            model,
            tuple(trial(t) for t in _items(results["history"])),
            None if results["final"] is None else trial(results["final"]),
            None
            if results["failed_analysis"] is None
            else trial(results["failed_analysis"], failed=True),
            _text(results["status"]),
            _flag(results["success"]),
            check("feasible"),
            check("consistent"),
            check("constraints_satisfied"),
            _count(results["n_evaluations"]),
            _count(results["cache_hits"]),
            calls,
            rows,
            _nonnegative(document["elapsed_seconds"]),
            None if results["point"] is None else _fields(results["point"]),
            states,
            equations,
            equation_scales,
            None if results["local_failure"] is None else _fields(results["local_failure"]),
            decode_attempts(
                results["attempts"],
                designs=len(designs),
                feedback=sum(map(len, groups)),
                disciplines=tuple(calls),
            ),
            first,
            best,
        )
        if record.success and (
            record.final is None
            or record.consistent is not True
            or (architecture != "analysis" and record.feasible is not True)
        ):
            raise ValueError("MDO success disagrees with final checks.")
        if record.final is not None and record.consistent != bool(
            record.final.converged.all()
            and (architecture == "analysis" or np.all(record.final.agreement_error <= limit))
        ):
            raise ValueError("MDO consistency disagrees with the final evaluation.")
        return record
    except (KeyError, OverflowError) as error:
        raise ValueError(f"Invalid MDO results file: {error}") from error
