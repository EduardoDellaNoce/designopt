# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read typed decisions from live or saved coordination histories.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

An exchange records a proposal and the verification of that proposal. Its
method decides which observations to retain. The decision records below
name those observations without replacing the original numerical metrics.
A history limit can remove some or all nested observations. Their absence
does not establish that the corresponding work did not occur.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer

from .archive import CoordinationRecord
from .coordination import CoordinationResult, CoordinationStep, Decision, Metric


@dataclass(frozen=True, slots=True, eq=False)
class TargetLink(ImmutableArrayRecord):
    """Incoming targets and the copies returned by one child.

    Attributes
    ----------
    child : str
        Discipline or subsystem name.
    columns : IntArray
        Zero-based indices in design then output order. A column can occur twice.
    targets, copies : FloatArray
        Incoming and proposed values in the same column order.
    """

    child: str
    columns: IntArray
    targets: FloatArray
    copies: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class TargetEdge(ImmutableArrayRecord):
    """Check a child against the updated parent targets in a hierarchy.

    Attributes
    ----------
    child : str
        Name of the child on this tree edge.
    columns : IntArray
        Zero-based indices in design then output order.
    targets, copies : FloatArray
        Updated parent targets and child proposals.
    residuals, multipliers : FloatArray
        Scaled differences and updated multipliers for these columns.
    """

    child: str
    columns: IntArray
    targets: FloatArray
    copies: FloatArray
    residuals: FloatArray
    multipliers: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class ATCDecision(ImmutableArrayRecord):
    """Analytical target cascading (ATC) after the multiplier update.

    Attributes
    ----------
    number : int
        Original exchange number.
    penalty, next_penalty : float
        Coefficient used and coefficient selected for the next sweep.
    multipliers : FloatArray
        Updated prices of the copy and system constraints.
    primal_error, dual_error : float
        Largest scaled constraint error and penalty-weighted target change.
    step : float
        Maximum scaled change of submitted variables and parent targets.
    links : tuple of TargetLink
        Retained branch proposals at the incoming targets.
    edges : tuple of TargetEdge
        Retained edge checks when the caller supplied a hierarchy.
    """

    number: int
    penalty: float
    next_penalty: float
    multipliers: FloatArray
    primal_error: float
    dual_error: float
    step: float
    links: tuple[TargetLink, ...]
    edges: tuple[TargetEdge, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Projection(ImmutableArrayRecord):
    """One local projection onto the discipline's requirements.

    Attributes
    ----------
    discipline : str
        Name of the projecting discipline.
    columns : IntArray
        System columns in design then output order, starting at zero.
    system, projected : FloatArray
        Proposed and locally feasible values in original units.
    mismatch : FloatArray
        Signed scaled local values minus system values.
    optimum : FloatArray
        Optimized design of the local subproblem, including any private variables.
    """

    discipline: str
    columns: IntArray
    system: FloatArray
    projected: FloatArray
    mismatch: FloatArray
    optimum: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class CODecision(ImmutableArrayRecord):
    """Collaborative optimization (CO) projection residuals at one system trial.

    Attributes
    ----------
    number : int
        Original exchange number.
    system_cost : float
        Objective at the system proposal.
    agreement : FloatArray
        Signed scaled differences for CO1 or squared scaled distances for CO2.
    squared_distances : FloatArray
        Squared distance per discipline in declaration order.
    projections : tuple of Projection
        Retained local projections in solve order.
    """

    number: int
    system_cost: float
    agreement: FloatArray
    squared_distances: FloatArray
    projections: tuple[Projection, ...]


@dataclass(frozen=True, slots=True, eq=False)
class QSDDecision(ImmutableArrayRecord):
    """Quasiseparable decomposition (QSD) cost allocation and optimized margins.

    Attributes
    ----------
    number : int
        Original exchange number.
    system_cost : float
        System objective including proposed budgets.
    budgets, local_costs : FloatArray
        Allocations and actual local costs in discipline order.
    margins : FloatArray
        Optimized scaled slack across each budget and its local inequalities.
    minimum_margin : float
        Smallest local margin. A negative margin can have either cause.
    """

    number: int
    system_cost: float
    budgets: FloatArray
    local_costs: FloatArray
    margins: FloatArray
    minimum_margin: float


@dataclass(frozen=True, slots=True, eq=False)
class PenaltyDecision(ImmutableArrayRecord):
    """Exact or inexact penalty decomposition at the selected master point.

    Attributes
    ----------
    number : int
        Original exchange number.
    weight : float
        Penalty weight used in this sweep.
    barrier : float or None
        Barrier coefficient for exact decomposition. None for inexact decomposition.
    penalty, local_cost, master_value : float
        Penalty contribution, sum of local costs at local copies, and their sum.
    shared_copies : FloatArray
        Shared designs chosen locally, concatenated in discipline order.
    """

    number: int
    weight: float
    barrier: float | None
    penalty: float
    local_cost: float
    master_value: float
    shared_copies: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class MDOISDecision(ImmutableArrayRecord):
    """Multidisciplinary design optimization of independent subspaces (MDOIS) update.

    Attributes
    ----------
    number : int
        Original exchange number.
    incoming : FloatArray
        Responses held fixed in each local solve.
    proposal : FloatArray
        Concatenated design proposal before relaxation.
    design_step : float
        Largest absolute scaled design change before relaxation.
    local_costs : FloatArray
        Local costs after relaxation and reanalysis, in discipline order.
    """

    number: int
    incoming: FloatArray
    proposal: FloatArray
    design_step: float
    local_costs: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class ECODecision(ImmutableArrayRecord):
    """Enhanced collaborative optimization (ECO) disagreement and relaxation.

    Attributes
    ----------
    number : int
        Original exchange number.
    consistency_cost : float
        Sum of squared disagreements with the coordinated solution.
    elastic, peer_elastic : float
        Total relaxation of local feasibility constraints and of peer models.
    copy_step : float
        Largest scaled change of the coordinated variables.
    """

    number: int
    consistency_cost: float
    elastic: float
    peer_elastic: float
    copy_step: float


@dataclass(frozen=True, slots=True, eq=False)
class ASODecision(ImmutableArrayRecord):
    """Asymmetric subspace optimization (ASO) at an embedded optimum.

    Attributes
    ----------
    number : int
        Original exchange number.
    embedded_design, local_multipliers : FloatArray
        Local optimum and multipliers for differentiation. Bound multipliers use scaled bounds.
    gradient : FloatArray
        Total cost gradient with respect to the outer design.
    local_derivative, response_derivative : FloatArray
        Local design and output Jacobians with respect to the outer design.
    local_condition, sensitivity_condition : float
        Condition numbers of the local and coupled sensitivity systems.
    sweeps : int
        Feedback sweeps to obtain this equilibrium.
    """

    number: int
    embedded_design: FloatArray
    local_multipliers: FloatArray
    gradient: FloatArray
    local_derivative: FloatArray
    response_derivative: FloatArray
    local_condition: float
    sensitivity_condition: float
    sweeps: int


@dataclass(frozen=True, slots=True, eq=False)
class BLISSDecision(ImmutableArrayRecord):
    """Bilevel integrated system synthesis (BLISS) step and its linear prediction.

    Attributes
    ----------
    number : int
        Original exchange number.
    predicted_change, actual_change : float
        Predicted cost change and change after reanalysis.
    move_limit, step_norm : float
        Allowed and actual maximum absolute scaled design change.
    shared_gradient, optimized_gradient : FloatArray
        Cost gradients before and after accounting for the changing local optima.
    sensitivity : FloatArray
        Design step derivative with respect to the shared step.
    active_set_boundary : bool
        True if a previously inactive local constraint reached its boundary.
    """

    number: int
    predicted_change: float
    actual_change: float
    move_limit: float
    step_norm: float
    shared_gradient: FloatArray
    optimized_gradient: FloatArray
    sensitivity: FloatArray
    active_set_boundary: bool


@dataclass(frozen=True, slots=True, eq=False)
class FitValidation(ImmutableArrayRecord):
    """Compare candidate predictors on samples held out from training.

    Attributes
    ----------
    discipline : str
        Name of the discipline being approximated.
    version : int
        Fit identifier within the run.
    inputs, responses : FloatArray
        Validation points in predictor coordinates and exact responses by row.
    validation_errors : FloatArray
        Largest absolute scaled error per candidate.
    selected_fitter : int
        Zero-based candidate index.
    """

    discipline: str
    version: int
    inputs: FloatArray
    responses: FloatArray
    validation_errors: FloatArray
    selected_fitter: int


@dataclass(frozen=True, slots=True, eq=False)
class CSSODecision(ImmutableArrayRecord):
    """Concurrent subspace optimization (CSSO) prediction at a system proposal.

    Attributes
    ----------
    number : int
        Original exchange number.
    predicted_cost, predicted_outputs : float, FloatArray
        Cost and responses calculated with fitted disciplines.
    prediction_error, prediction_tolerance : float
        Largest scaled response error at the proposal and its threshold.
    design_step : float
        Largest absolute scaled design change.
    step, next_step : float
        Sample spacing in scaled coordinates for this sweep and the next.
    version : int
        Fit version used by the system search.
    sample_count, validation_count : int
        Training and validation sample counts for the system fit.
    selected_fitters : IntArray
        Zero-based candidate index per discipline.
    validations : tuple of FitValidation
        Retained comparisons for the local and system fits.
    """

    number: int
    predicted_cost: float
    predicted_outputs: FloatArray
    prediction_error: float
    prediction_tolerance: float
    design_step: float
    step: float
    next_step: float
    version: int
    sample_count: int
    validation_count: int
    selected_fitters: IntArray
    validations: tuple[FitValidation, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BLISS2000Decision(ImmutableArrayRecord):
    """Bilevel integrated system synthesis 2000 (BLISS-2000) local optimum predictions.

    Attributes
    ----------
    number : int
        Original exchange number.
    predicted_cost : float
        System cost predicted at the selected point.
    predicted_outputs, verified_outputs : FloatArray
        Fitted responses and exact responses after local optimization.
    model_error, prediction_tolerance : float
        Largest scaled response error at the proposal and its threshold.
    weights, targets : FloatArray
        Selected objective weights by output and targets by coupling.
    step : float
        Largest scaled step in the combined search.
    radius, next_radius : float
        Sampling radius used and selected for the next sweep.
    sample_count, validation_count : int
        Counts of training and validation samples.
    selected_fitters : IntArray
        Zero-based candidate index per discipline.
    validations : tuple of FitValidation
        Retained comparisons of the local fits.
    """

    number: int
    predicted_cost: float
    predicted_outputs: FloatArray
    verified_outputs: FloatArray
    model_error: float
    prediction_tolerance: float
    weights: FloatArray
    targets: FloatArray
    step: float
    radius: float
    next_radius: float
    sample_count: int
    validation_count: int
    selected_fitters: IntArray
    validations: tuple[FitValidation, ...]


type ArchitectureDecision = (
    ATCDecision
    | CODecision
    | QSDDecision
    | PenaltyDecision
    | MDOISDecision
    | ECODecision
    | ASODecision
    | BLISSDecision
    | CSSODecision
    | BLISS2000Decision
)


@dataclass(frozen=True, slots=True)
class _Metrics:
    """Check each metric before using it as a decision field."""

    values: Mapping[str, Metric]

    def scalar(self, name: str) -> float:
        value = self.values.get(name)
        if value is None or isinstance(value, np.ndarray):
            raise ValueError(f"Expected scalar metric {name!r}.")
        return float(value)

    def array(self, name: str) -> FloatArray:
        value = self.values.get(name)
        if not isinstance(value, np.ndarray):
            raise ValueError(f"Expected array metric {name!r}.")
        return value

    def count(self, name: str) -> int:
        value = self.scalar(name)
        if not value.is_integer() or value < 0:
            raise ValueError(f"Expected nonnegative integer metric {name!r}.")
        return int(value)

    def indices(self, name: str) -> IntArray:
        values = self.array(name)
        if values.ndim != 1 or not np.all(
            (values >= 0) & (values < 2**63) & (values == np.floor(values))
        ):
            raise ValueError(f"Expected index vector {name!r}.")
        return values.astype(np.int64)


def _notes(step: CoordinationStep, prefix: str) -> Iterator[tuple[str, _Metrics]]:
    """Only observations have structured labels. Solver labels can be arbitrary names."""
    for entry in step.decisions:
        if entry.status == "recorded" and entry.label.startswith(prefix):
            yield entry.label.removeprefix(prefix), _Metrics(entry.metrics)


def _validations(step: CoordinationStep) -> tuple[FitValidation, ...]:
    return tuple(
        FitValidation(
            name,
            fit.count("version"),
            fit.array("inputs"),
            fit.array("responses"),
            fit.array("validation_errors"),
            fit.count("selected_fitter"),
        )
        for name, fit in _notes(step, "validation:")
    )


def decision(step: CoordinationStep, architecture: str) -> ArchitectureDecision:
    """Decode a retained exchange using its architecture's numerical fields.

    Parameters
    ----------
    step : CoordinationStep
        Completed exchange from a distributed run or its archive.
    architecture : str
        Lowercase identifier from that run's architecture field.

    Returns
    -------
    ArchitectureDecision
        Immutable method-specific diagnostics.

    Raises
    ------
    ValueError
        Unknown architecture or a required metric is missing or has the wrong type.
    """
    m = _Metrics(step.metrics)
    n = step.number
    if architecture == "atc":
        links = tuple(
            TargetLink(child, link.indices("columns"), link.array("targets"), link.array("copies"))
            for child, link in _notes(step, "links:")
        )
        edges = tuple(
            TargetEdge(
                child,
                edge.indices("columns"),
                edge.array("targets"),
                edge.array("copies"),
                edge.array("residuals"),
                edge.array("multipliers"),
            )
            for child, edge in _notes(step, "edge:")
        )
        return ATCDecision(
            n,
            m.scalar("penalty"),
            m.scalar("next_penalty"),
            m.array("multipliers"),
            m.scalar("primal_error"),
            m.scalar("dual_error"),
            m.scalar("step"),
            links,
            edges,
        )
    if architecture in ("co1", "co2"):
        projections = tuple(
            Projection(
                name,
                p.indices("columns"),
                p.array("system"),
                p.array("projected"),
                p.array("mismatch"),
                p.array("optimum"),
            )
            for name, p in _notes(step, "projection:")
        )
        return CODecision(
            n,
            m.scalar("system_cost"),
            m.array("agreement"),
            m.array("squared_distances"),
            projections,
        )
    if architecture == "qsd":
        return QSDDecision(
            n,
            m.scalar("system_cost"),
            m.array("budgets"),
            m.array("local_costs"),
            m.array("margins"),
            m.scalar("minimum_margin"),
        )
    if architecture in ("epd", "ipd"):
        return PenaltyDecision(
            n,
            m.scalar("weight"),
            m.scalar("barrier") if architecture == "epd" else None,
            m.scalar("penalty"),
            m.scalar("local_cost"),
            m.scalar("master_value"),
            m.array("shared_copies"),
        )
    if architecture == "mdois":
        return MDOISDecision(
            n,
            m.array("incoming"),
            m.array("proposal"),
            m.scalar("design_step"),
            m.array("local_costs"),
        )
    if architecture == "eco":
        return ECODecision(
            n,
            m.scalar("consistency_cost"),
            m.scalar("elastic"),
            m.scalar("peer_elastic"),
            m.scalar("copy_step"),
        )
    if architecture == "aso":
        return ASODecision(
            n,
            m.array("embedded_design"),
            m.array("local_multipliers"),
            m.array("gradient"),
            m.array("local_derivative"),
            m.array("response_derivative"),
            m.scalar("local_condition"),
            m.scalar("sensitivity_condition"),
            m.count("sweeps"),
        )
    if architecture == "bliss":
        active = m.count("active_set_boundary")
        if active > 1:
            raise ValueError("Expected a binary active_set_boundary flag.")
        return BLISSDecision(
            n,
            m.scalar("predicted_change"),
            m.scalar("actual_change"),
            m.scalar("move_limit"),
            m.scalar("step_norm"),
            m.array("shared_gradient"),
            m.array("optimized_gradient"),
            m.array("sensitivity"),
            bool(active),
        )
    if architecture == "csso":
        return CSSODecision(
            n,
            m.scalar("predicted_cost"),
            m.array("predicted_outputs"),
            m.scalar("prediction_error"),
            m.scalar("prediction_tolerance"),
            m.scalar("design_step"),
            m.scalar("step"),
            m.scalar("next_step"),
            m.count("version"),
            m.count("sample_count"),
            m.count("validation_count"),
            m.indices("selected_fitters"),
            _validations(step),
        )
    if architecture == "bliss2000":
        return BLISS2000Decision(
            n,
            m.scalar("predicted_cost"),
            m.array("predicted_outputs"),
            m.array("verified_outputs"),
            m.scalar("model_error"),
            m.scalar("prediction_tolerance"),
            m.array("weights"),
            m.array("targets"),
            m.scalar("step"),
            m.scalar("radius"),
            m.scalar("next_radius"),
            m.count("sample_count"),
            m.count("validation_count"),
            m.indices("selected_fitters"),
            _validations(step),
        )
    raise ValueError(f"Unknown distributed architecture {architecture!r}.")


def decision_at(
    run: CoordinationResult | CoordinationRecord, exchange: int | None = None
) -> ArchitectureDecision:
    """Inspect an exchange by its original number, even after history thinning.

    Parameters
    ----------
    run : CoordinationResult or CoordinationRecord
        Live or saved distributed run.
    exchange : int or None
        Original exchange number starting at one. None selects the last complete check.

    Returns
    -------
    ArchitectureDecision
        Typed fields for the selected method. The raw metrics remain in the run.

    Raises
    ------
    TypeError, ValueError
        Invalid number, unavailable exchange, unknown method or invalid metrics.
    """
    step = run.final
    if exchange is not None:
        exchange = validate_integer(exchange, "exchange", minimum=1)
        if step is None or exchange != step.number:
            step = next((s for s in run.history if s.number == exchange), None)
    if step is None:
        raise ValueError("No retained check for the requested exchange.")
    return decision(step, run.architecture)


@dataclass(frozen=True, slots=True)
class CoordinationWork:
    """Whole-run work and nested counts supported by retained decisions.

    Attributes
    ----------
    discipline_calls, discipline_rows : int
        Total discipline calls and rows, including interrupted work.
    exchanges : int
        Number of completed verification passes, including discarded exchanges.
    elapsed_seconds : float
        Wall time of the run. Nested durations can overlap.
    retained_subproblems : int
        Recorded optimizer returns and fixed checks, including failures.
    retained_evaluations : int
        Sum of unique trials per Point subproblem or fixed check. The direct
        linear programs and the embedded method's outer solve omit trial counts.
    retained_analyses, retained_sweeps : int
        Recorded coupled analyses and their sweeps. The sweep count also includes
        retained embedded feedback updates.
    """

    discipline_calls: int
    discipline_rows: int
    exchanges: int
    elapsed_seconds: float
    retained_subproblems: int
    retained_evaluations: int
    retained_analyses: int
    retained_sweeps: int


def _retained(run: CoordinationResult | CoordinationRecord) -> Iterator[Decision]:
    for step in run.history:
        yield from step.decisions
    if run.final is not None and (not run.history or run.history[-1].number != run.final.number):
        yield from run.final.decisions
    yield from run.pending


def coordination_work(run: CoordinationResult | CoordinationRecord) -> CoordinationWork:
    """Count work through the last attempted subproblem, including pending decisions.

    Parameters
    ----------
    run : CoordinationResult or CoordinationRecord
        Live or saved distributed run.

    Returns
    -------
    CoordinationWork
        Complete discipline counts and visible nested work. A history limit or
        interruption can reduce nested counts.

    Raises
    ------
    ValueError
        A recorded work count is invalid.
    """
    problems = evaluations = analyses = sweeps = 0
    for entry in _retained(run):
        m = _Metrics(entry.metrics)
        if "evaluations" in entry.metrics:
            problems += 1
            evaluations += m.count("evaluations")
        elif (run.architecture == "bliss" and "solver_status" in entry.metrics) or (
            run.architecture == "aso" and entry.label == "outer" and "status_code" in entry.metrics
        ):
            problems += 1
        elif entry.label == "analysis" and "sweeps" in entry.metrics:
            analyses += 1
            sweeps += m.count("sweeps")
        elif run.architecture == "aso" and entry.label == "feedback" and entry.status == "recorded":
            sweeps += 1
    return CoordinationWork(
        sum(run.calls.values()),
        sum(run.rows.values()),
        0 if run.final is None else run.final.number,
        run.elapsed_seconds,
        problems,
        evaluations,
        analyses,
        sweeps,
    )
