# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Turn one multidisciplinary model into a scalar Point problem.

Multidisciplinary feasible (MDF) optimizes the design alone. Each trial solves the
coupled equations. A consistent analysis may still violate a design constraint.

Individual discipline feasible (IDF) lets the optimizer choose a target for each
coupling component. All disciplines read the same frozen targets. Objective and
constraint terms read the resulting outputs. Each new equality is target minus
output, divided by its declared scale. This includes one-way connections. A target
bound limits the IDF search and should contain all relevant physical responses.
Use an explicit term to constrain a response in all formulations.

Simultaneous analysis and design (SAND) chooses responses and internal states
with the design. The optimizer enforces the governing equations. All-at-once
(AAO) adds independent targets to that vector. Each discipline reads targets
instead of the other disciplines' proposed responses. The added equalities
enforce target agreement. Both require either explicit algebraic functions or
governing residuals for every discipline.

Point uses design coordinates z = x / scale. The solver leaves response,
state and target coordinates in physical units. A design derivative with
respect to z equals the physical derivative times the corresponding scale.
Scaling changes step sizes and stopping tests and can change the solution.

All formulations assume deterministic, independent rows. The objective and
constraints reuse the most recent identical batch. The observation history includes
numerical probes and final checks. Only the Point solver identifies its iterations.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy import point
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_output_group
from designoptpy.core.validation import validate_integer
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.problem import DEFAULT_CONSTRAINT_TOLERANCE, as_points
from designoptpy.point.workflow_dispatch import SolverOptions, SolverSpec

from .analysis import (
    AnalysisOptions,
    AnalysisResult,
    HistoryOptions,
    _analyze,
    _check_newton,
    _discrepancies,
    _simultaneous,
    evaluate_discipline,
)
from .attempts import AnalysisAttempt
from .incumbent import FeasibleDesign, FeasibleHistory, agreement_error
from .problem import Column, Discipline, Output, Problem, State, Term, initial_values
from .sensitivities import _packed_derivatives, _totals
from .states import LocalSolveError, _LocalEquations, _residuals


@dataclass(frozen=True, slots=True)
class MDF:
    """Multidisciplinary feasible formulation.

    Attributes
    ----------
    analysis : AnalysisOptions
        Coupled analysis settings for each design. Defaults to AnalysisOptions().
    gradient : {"direct", "adjoint"} or None
        Give the scipy-minimize solver an analytical objective gradient in
        :func:`solve`. Each discipline and objective with inputs must supply
        a Jacobian. If all constraints with inputs also supply Jacobians,
        the same solve differentiates them. Otherwise the solver probes
        all constraints. None leaves differentiation to the selected solver.
    warm_start : bool
        Start a single design from the previous completed single design's feedback.
        This can save sweeps. Evaluation order can then affect accuracy and select a
        different equilibrium. Multirow batches always use the supplied initial values.
    fallback : AnalysisOptions or None
        Retry the whole batch once from the supplied initial values if feedback
        fails to converge. The tolerance cannot exceed the primary tolerance.
        Local solve failures and budget stops end the run immediately.

    Raises
    ------
    TypeError, ValueError
        A setting has the wrong type or an invalid value.
    """

    analysis: AnalysisOptions = field(default_factory=AnalysisOptions)
    gradient: Literal["direct", "adjoint"] | None = None
    warm_start: bool = False
    fallback: AnalysisOptions | None = None

    def __post_init__(self) -> None:
        """Reject an invalid analysis configuration before model evaluation."""
        if not isinstance(self.analysis, AnalysisOptions):
            raise TypeError("analysis must be AnalysisOptions.")
        if not isinstance(self.warm_start, bool):
            raise TypeError("warm_start must be a boolean.")
        if self.fallback is not None:
            if not isinstance(self.fallback, AnalysisOptions):
                raise TypeError("fallback must be AnalysisOptions or None.")
            if self.fallback.tolerance > self.analysis.tolerance:
                raise ValueError("The fallback tolerance cannot exceed the analysis tolerance.")
            if self.fallback is self.analysis:
                # The archive identifies which policy ran even when their settings match.
                object.__setattr__(self, "fallback", replace(self.fallback))
        if self.gradient not in (None, "direct", "adjoint"):
            raise ValueError("MDF gradient must be direct, adjoint or None.")


@dataclass(frozen=True, slots=True)
class IDF:
    """Individual discipline feasible formulation with one target per coupled component.

    Attributes
    ----------
    gradient : {"analytical"} or None
        Give scipy-minimize objective and constraint derivatives in :func:`solve`.
        Each discipline and term with inputs must supply a Jacobian.
        None leaves differentiation to the selected solver.
    workers : int
        Positive thread limit for explicit disciplines. Use more than one
        only with thread-safe callbacks. A batch with local equation solves
        runs serially to track discipline rows.

    Raises
    ------
    TypeError, ValueError
        The derivative policy or thread limit is invalid.
    """

    gradient: Literal["analytical"] | None = None
    workers: int = 1

    def __post_init__(self) -> None:
        """Check the derivative policy and thread limit before evaluation."""
        if self.gradient not in (None, "analytical"):
            raise ValueError("IDF gradient must be analytical or None.")
        object.__setattr__(self, "workers", validate_integer(self.workers, "workers", minimum=1))


@dataclass(frozen=True, slots=True)
class SAND:
    """Simultaneous analysis and design in design, response and state order.

    Attributes
    ----------
    gradient : {"analytical"} or None
        Use the analytical derivatives described in :class:`IDF`.
        Each discipline must also declare algebraic=True.
        None leaves differentiation to the selected solver.

    Raises
    ------
    ValueError
        The derivative policy is invalid.
    """

    gradient: Literal["analytical"] | None = None

    def __post_init__(self) -> None:
        """Check the derivative policy before evaluation."""
        if self.gradient not in (None, "analytical"):
            raise ValueError("SAND gradient must be analytical or None.")


@dataclass(frozen=True, slots=True)
class AAO:
    """All-at-once formulation with targets after the SAND variables.

    Attributes
    ----------
    gradient : {"analytical"} or None
        Use the analytical derivatives and requirements of :class:`SAND`.
        None leaves differentiation to the selected solver.

    Raises
    ------
    ValueError
        The derivative policy is invalid.
    """

    gradient: Literal["analytical"] | None = None

    def __post_init__(self) -> None:
        """Check the derivative policy before evaluation."""
        if self.gradient not in (None, "analytical"):
            raise ValueError("AAO gradient must be analytical or None.")


@dataclass(frozen=True, slots=True, eq=False)
class Observation(ImmutableArrayRecord):
    """The values used together for a complete batch of optimizer trials.

    Attributes
    ----------
    number : int
        One-based batch number before history thinning.
    packed, values : FloatArray
        Packed rows in physical units and corresponding designs followed by all responses.
        SAND and AAO use the proposed values, including at inconsistent trials.
    objectives : FloatArray
        Sum of objective terms per row, shape (n,).
    inequalities, equalities : FloatArray
        Original constraint groups in declaration order. An absent group has zero columns.
    consistency : FloatArray
        Unscaled target minus response in coupling order. MDF and SAND have zero columns.
        Signed infinity means the difference exceeds the floating-point range.
    scaled_consistency : FloatArray
        Target discrepancies after scaling. The solver requires finite scaled values.
    governing, scaled_governing : FloatArray
        Raw and scaled governing residuals in problem.governing_names order.
        Empty in MDF and IDF. Signed infinity indicates an unrepresentable raw value.
    local_error : FloatArray
        Largest absolute scaled residual at the final local solutions per row.
        Zero without local solves. Verification compares this with the run tolerance.
    analysis : AnalysisResult or None
        Coupled analysis for MDF. None for the other formulations.
    elapsed_seconds : float
        Wall time of this batch.
    discipline_rows : int
        Cumulative discipline rows through this batch.
    problem : Problem
        Model that defines the output columns.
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
    local_error: FloatArray
    analysis: AnalysisResult | None
    elapsed_seconds: float
    discipline_rows: int
    problem: Problem

    @property
    def outputs(self) -> Mapping[Output, FloatArray]:
        """Proposed or computed responses keyed by output, with one row per trial."""
        return {key: self.values[:, self.problem.columns(key)] for key in self.problem.outputs}

    @property
    def states(self) -> Mapping[State, FloatArray]:
        """Proposed state matrices by declaration. Empty when states are eliminated."""
        if not self.governing.shape[1]:
            return {}
        start = self.problem.design_width + self.problem.output_width
        result = {}
        for state in self.problem.states:
            result[state] = self.packed[:, start : start + state.width]
            start += state.width
        return result


@dataclass(frozen=True, slots=True, eq=False)
class MdoResult(ImmutableArrayRecord):
    """Result of one multidisciplinary design optimization.

    Attributes
    ----------
    problem, architecture : Problem, MDF, IDF, SAND or AAO
        The caller's model and selected formulation.
    solver : str
        Point solver name.
    initial_couplings : tuple of float or None
        Starting values in coupling order. None marks an omitted feed-forward value.
    initial_outputs : tuple of float
        Proposed responses in output order for SAND and AAO. Empty otherwise.
    tolerance : float
        Nonnegative tolerance for design constraints and scaled equation discrepancies.
    status : str
        Point status value unless analysis failed (analysis_failed), a local solve
        failed (local_solve_failed), the discipline cap
        stopped work (max_discipline_rows), or verification withdrew Point success
        (verification_failed).
    success : bool
        True only for a successful Point solve and a feasible verified candidate.
    feasible : bool or None
        Whether bounds, design constraints and coupling checks passed. None when unchecked.
    consistent : bool or None
        Whether feedback converged and all required governing and target equations passed.
        None without a complete final observation.
    constraints_satisfied : bool or None
        Whether original constraint terms meet tolerance. None when unchecked.
    first_feasible, best_feasible : FeasibleDesign or None
        First and lowest-cost feasible trials. Retained even if the solver stops during a probe.
    solver_options : SolverOptions or None
        User controls before automatic derivative wiring. None requests solver defaults.
    packed_bounds : Bounds
        Physical bounds on all packed variables, including states and targets.
    point_result : OptimizationResult or None
        Original solver result in Point coordinates, including its history.
        None if interrupted before returning a candidate.
    final : Observation or None
        Values at the returned point in physical units, when available.
    failed_analysis : AnalysisResult or None
        Failed MDF batch with its convergence mask, if any.
    local_failure : LocalSolveError or None
        Failed local equation solve with the discipline name, row and Point evidence.
    calls, rows : mapping of str to int
        Calls and rows per discipline, including Jacobians, checks and interrupted batches.
        A residual-only model charges its local equation evaluations.
    n_evaluations, cache_hits : int
        Counts of completed batches and requests answered by the last observation.
    max_discipline_rows : int or None
        Shared cap on discipline rows. None means unlimited.
    elapsed_seconds : float
        Total wall time through verification.
    history_options, history : HistoryOptions, tuple of Observation
        Retention policy and completed evaluations in execution order.
    attempts : tuple of AnalysisAttempt
        Retained MDF attempts by batch, including failed and interrupted analyses.
        Each retry shares its primary attempt's batch number and retention decision.
    """

    problem: Problem
    architecture: MDF | IDF | SAND | AAO
    solver: str
    initial_couplings: tuple[float | None, ...]
    initial_outputs: tuple[float, ...]
    tolerance: float
    status: str
    success: bool
    feasible: bool | None
    consistent: bool | None
    constraints_satisfied: bool | None
    first_feasible: FeasibleDesign | None
    best_feasible: FeasibleDesign | None
    solver_options: SolverOptions | None
    packed_bounds: point.Bounds
    point_result: point.OptimizationResult | None
    final: Observation | None
    failed_analysis: AnalysisResult | None
    local_failure: LocalSolveError | None
    calls: Mapping[str, int]
    rows: Mapping[str, int]
    n_evaluations: int
    cache_hits: int
    max_discipline_rows: int | None
    elapsed_seconds: float
    history_options: HistoryOptions
    history: tuple[Observation, ...]
    attempts: tuple[AnalysisAttempt, ...]

    @property
    def design(self) -> FloatArray | None:
        """Physical design vector without targets, or None without a returned point."""
        if self.point_result is None:
            return None
        if self.final is not None:
            return self.final.packed[0, : self.problem.design_width]
        return _physical_design(self.problem, self.point_result.point[: self.problem.design_width])

    @property
    def outputs(self) -> Mapping[Output, FloatArray]:
        """Final output vectors. Empty when verification was unavailable."""
        return {} if self.final is None else {key: v[0] for key, v in self.final.outputs.items()}

    @property
    def states(self) -> Mapping[State, FloatArray]:
        """Final state vectors. Empty without a full-state observation."""
        return {} if self.final is None else {key: v[0] for key, v in self.final.states.items()}

    @property
    def objective_value(self) -> float | None:
        """Original cost of the verified point, or None without an observation."""
        return None if self.final is None else float(self.final.objectives[0])

    @property
    def analyses(self) -> tuple[AnalysisResult, ...]:
        """Completed coupled analyses in the retained evaluation history."""
        return tuple(obs.analysis for obs in self.history if obs.analysis is not None)


class _AnalysisFailedError(RuntimeError):
    def __init__(self, analysis: AnalysisResult) -> None:
        super().__init__("The coupled analysis did not converge.")
        self.analysis = analysis


class _RowLimitError(RuntimeError):
    pass


def _terms(problem: Problem, terms: tuple[Term, ...], values: FloatArray) -> FloatArray:
    """Collect columns in declaration order without probing a function for its width."""
    result = np.empty((len(values), sum(t.width for t in terms)))
    if len(values):
        start = 0
        for term in terms:
            raw = term.function(values[:, problem.input_columns(term)])
            columns = as_output_group(raw, len(values), name="term", finite=True)
            if columns.shape[1] != term.width:
                raise ValueError(f"Term expected {term.width} columns, got {columns.shape[1]}.")
            result[:, start : start + term.width] = columns
            start += term.width
    return result


def _physical_design(problem: Problem, scaled: FloatArray) -> FloatArray:
    """Restore exact physical bounds and starting values after floating-point division."""
    with np.errstate(over="ignore", under="ignore"):
        design = scaled * problem.design_scales
        for value in (problem.lower, problem.upper, problem.initial_design):
            design = np.where(scaled == value / problem.design_scales, value, design)
    if not np.isfinite(design).all():
        raise ValueError("The scaled design exceeds the physical range. Check Design.scale.")
    return design


class Formulation:
    """A Point problem and its shared deterministic evaluator. See :func:`formulate`.

    Attributes
    ----------
    point_problem : OptimizationProblem
        Scalar optimization problem. Point uses x / Design.scale for design columns
        and physical units elsewhere. Its callbacks and result use these coordinates.
    packed_bounds : Bounds
        Physical limits in the column order used by :meth:`evaluate`.
    variables, equalities : tuple of str
        Packed variable names and equality labels, each in solver order.
    """

    def __init__(
        self,
        problem: Problem,
        architecture: MDF | IDF | SAND | AAO,
        *,
        initial_couplings: Mapping[Output, ArrayLike] | None,
        tolerance: float,
        history_options: HistoryOptions,
    ) -> None:
        if not isinstance(problem, Problem):
            raise TypeError("problem must be a Problem.")
        if not isinstance(architecture, (MDF, IDF, SAND, AAO)):
            raise TypeError("architecture must be MDF(), IDF(), SAND() or AAO().")
        full = isinstance(architecture, (SAND, AAO))
        for d in problem.disciplines:
            if full and not d.algebraic and d.residual is None:
                raise ValueError(f"{d.name} needs governing residuals or algebraic=True.")
            if full and architecture.gradient is not None and not d.algebraic:
                raise ValueError(f"The analytical gradient requires algebraic=True for {d.name}.")
            if not full:
                d._require_response()
        if not isinstance(history_options, HistoryOptions):
            raise TypeError("history_options must be HistoryOptions.")
        if not problem.objectives:
            raise ValueError("Optimization needs at least one objective term.")
        self._analytical_constraints = False
        if architecture.gradient is not None:
            _check_gradient(problem)
            self._analytical_constraints = all(
                not t.inputs or t.jacobian is not None
                for t in problem.inequalities + problem.equalities
            )
            if not self._analytical_constraints and not isinstance(architecture, MDF):
                raise ValueError("Each constraint with inputs needs a declared jacobian.")
        if isinstance(tolerance, (bool, np.bool_, np.timedelta64)) or not isinstance(
            tolerance, (int, float, np.integer, np.floating)
        ):
            raise TypeError("tolerance must be a real scalar.")
        if not np.isfinite(float(tolerance)) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative.")
        self.problem = problem
        self.architecture = architecture
        self.history_options = history_options
        if isinstance(architecture, MDF):
            _check_newton(problem, architecture.analysis)
            if architecture.fallback is not None:
                _check_newton(problem, architecture.fallback)
        self._attempts: deque[tuple[AnalysisAttempt, ...]] = deque(
            maxlen=history_options.history_limit
        )
        self._batch = 0
        self._last: Observation | None = None
        self._partials: tuple[FloatArray, FloatArray, FloatArray] | None = None
        self._partial_number = 0
        self._calls = dict.fromkeys((d.name for d in problem.disciplines), 0)
        self._rows = self._calls.copy()
        self._row_limit: int | None = None
        self._history: list[Observation] | None = None
        self._feasible = FeasibleHistory()
        self._tolerance = float(tolerance)
        self._evaluations = 0
        self._hits = 0

        if full:
            required = tuple(y[j] for y in problem.outputs for j in range(y.width))
        elif isinstance(architecture, IDF):
            required = problem.couplings
        else:
            required = tuple(c for group in problem.groups for c in group.feedback)
        initial = initial_values(problem, initial_couplings, required)
        self._starts = {key: initial[list(problem.columns(key))] for key in initial_couplings or {}}
        self._initial = tuple(
            float(initial[index]) if component.source in self._starts else None
            for component, index in zip(problem.couplings, problem.coupling_columns, strict=True)
        )

        self._initial_outputs = (
            tuple(float(v) for v in initial[problem.design_width :]) if full else ()
        )
        names = [Column(d, j).name for d in problem.designs for j in range(d.width)]
        labels = [f"equality[{i}]" for i in range(sum(t.width for t in problem.equalities))]
        x, lower, upper = problem.initial_design, problem.lower, problem.upper
        scales: list[float] = []
        if full:
            names.extend(y[j].name for y in problem.outputs for j in range(y.width))
            names.extend(problem.state_names)
            labels.extend(f"governing:{label}" for label in problem.governing_names)
            x = np.concatenate((initial, *(s.initial for s in problem.states)))
            unknowns = problem.outputs + problem.states
            lower = np.concatenate((lower, *(v.lower for v in unknowns)))
            upper = np.concatenate((upper, *(v.upper for v in unknowns)))
        if isinstance(architecture, (IDF, AAO)):
            x = np.concatenate((x, initial[list(problem.coupling_columns)]))
            for component in problem.couplings:
                source, k = component.source, component.index
                assert isinstance(source, Output)
                names.append(f"target:{component.name}")
                labels.append(f"consistency:{component.name}")
                scales.append(float(source.scale[k]))
            lower = np.concatenate((lower, [c.source.lower[c.index] for c in problem.couplings]))
            upper = np.concatenate((upper, [c.source.upper[c.index] for c in problem.couplings]))
        self._scales = np.asarray(scales, dtype=np.float64)
        if len(set(names)) != len(names):
            raise ValueError("A declared variable name conflicts with a generated target name.")
        self.variables = tuple(names)
        self.equalities = tuple(labels)
        self.packed_bounds = point.Bounds(lower, upper)
        self._units = np.ones_like(x)
        self._units[: problem.design_width] = problem.design_scales
        self._scaled = bool(np.any(problem.design_scales != 1))
        with np.errstate(over="ignore", under="ignore"):
            start = x / self._units
            lo, hi = lower / self._units, upper / self._units
        if (
            not np.isfinite(start).all()
            or np.any(np.isfinite(lower) & ~np.isfinite(lo))
            or np.any(np.isfinite(upper) & ~np.isfinite(hi))
            or np.any((x != 0) & (start == 0))
            or np.any((lower != 0) & (lo == 0))
            or np.any((upper != 0) & (hi == 0))
            or np.any((lower != upper) & (lo == hi))
            or np.any((lower != x) & (lo == start))
            or np.any((upper != x) & (hi == start))
        ):
            raise ValueError("Design.scale cannot represent the starting point and bounds.")
        constraints = None
        if labels or problem.inequalities:
            constraints = point.NonlinearConstraints(
                combined=self._constraints,
                tolerance=tolerance,
                combined_jacobian=self._constraint_jacobian
                if self._analytical_constraints
                else None,
            )
        self.point_problem = point.OptimizationProblem(
            objective=self._objective,
            initial_design=start,
            bounds=point.Bounds(lo, hi),
            constraints=constraints,
        )

    def to_physical(self, packed: ArrayLike) -> FloatArray:
        """Convert Point coordinates to physical units.

        Parameters
        ----------
        packed : array_like
            A finite Point vector or matrix with columns in ``variables`` order.

        Returns
        -------
        FloatArray
            Physical coordinates of the same shape, suitable for :meth:`evaluate`.

        Raises
        ------
        ValueError
            The shape is invalid or a value is outside the finite range.
        """
        rows = as_points(packed, dimension=len(self.variables)).copy()
        if self._scaled:
            n = self.problem.design_width
            rows[:, :n] = _physical_design(self.problem, rows[:, :n])
        return rows[0] if np.ndim(packed) == 1 else rows

    def to_solver(self, packed: ArrayLike) -> FloatArray:
        """Convert physical units to Point coordinates.

        Parameters
        ----------
        packed : array_like
            A finite physical vector or matrix with columns in ``variables`` order.

        Returns
        -------
        FloatArray
            Point coordinates of the same shape.

        Raises
        ------
        ValueError
            The shape is invalid or a value is outside the finite range.
        """
        rows = as_points(packed, dimension=len(self.variables))
        with np.errstate(over="ignore", under="ignore"):
            scaled = rows / self._units
        if not np.isfinite(scaled).all() or np.any((rows != 0) & (scaled == 0)):
            raise ValueError("The physical design exceeds the solver range. Check Design.scale.")
        return scaled[0] if np.ndim(packed) == 1 else scaled

    def _reserve(self, discipline: Discipline, rows: int) -> None:
        """Charge each batch before evaluating an output or equation callback."""
        if self._row_limit is not None and sum(self._rows.values()) + rows > self._row_limit:
            raise _RowLimitError("Discipline row limit reached.")
        self._calls[discipline.name] += 1
        self._rows[discipline.name] += rows

    def _call(
        self,
        problem: Problem,
        discipline: Discipline,
        values: FloatArray,
        local_error: FloatArray | None = None,
    ) -> FloatArray:
        """Charge internal equation probes when a local solver supplies the outputs."""
        if isinstance(discipline.function, _LocalEquations):
            inputs = values[:, problem.input_columns(discipline)]
            return discipline.function(
                inputs, reserve=lambda n: self._reserve(discipline, n), local_error=local_error
            )
        self._reserve(discipline, len(values))
        return evaluate_discipline(problem, discipline, values)

    @property
    def attempts(self) -> tuple[AnalysisAttempt, ...]:
        """Retained MDF attempts by batch, including incomplete evaluations."""
        return tuple(attempt for batch in self._attempts for attempt in batch)

    def _mdf(self, designs: FloatArray, method: MDF) -> AnalysisResult:
        """Try the primary policy and at most one cold retry under one row budget."""
        starts = self._starts
        stage = "cold"
        previous = self._last
        if (
            method.warm_start
            and len(designs) == 1
            and previous is not None
            and len(previous.values) == 1
            and any(group.cyclic for group in self.problem.groups)
        ):
            starts = {key: previous.values[0, self.problem.columns(key)] for key in starts}
            stage = "warm"

        result = self._analyze_batch(designs, method.analysis, stage, starts)
        if not np.all(result.converged) and method.fallback is not None:
            result = self._analyze_batch(designs, method.fallback, "fallback", self._starts)
        if not np.all(result.converged):
            raise _AnalysisFailedError(result)
        return result

    def _analyze_batch(
        self,
        designs: FloatArray,
        options: AnalysisOptions,
        stage: str,
        starts: Mapping[Output, FloatArray],
    ) -> AnalysisResult:
        """Record completed and interrupted solves without changing their termination."""
        controls = self.history_options
        keep = controls.retain_evaluations and controls.history_limit != 0
        if keep:
            calls, rows = self._calls.copy(), self._rows.copy()
            started = time.perf_counter()
        try:
            result = _analyze(
                self.problem,
                designs,
                initial_couplings=starts,
                options=options,
                history_options=controls,
                reserve=self._reserve,
            )
        except (_RowLimitError, LocalSolveError) as error:
            if keep:
                # The interrupted solver cannot return an AnalysisResult. Use the
                # shared ledger to count every callback that actually started.
                seed = [
                    starts[c.source][c.index]
                    for group in self.problem.groups
                    for c in group.feedback
                    if isinstance(c.source, Output)
                ]
                self._record_attempt(
                    AnalysisAttempt(
                        self._batch,
                        stage,
                        "max_discipline_rows"
                        if isinstance(error, _RowLimitError)
                        else "local_solve_failed",
                        designs,
                        np.asarray(seed, dtype=float),
                        np.empty(0, dtype=bool),
                        np.empty(0),
                        np.empty(0, dtype=np.int64),
                        {name: self._calls[name] - n for name, n in calls.items()},
                        {name: self._rows[name] - n for name, n in rows.items()},
                        time.perf_counter() - started,
                    )
                )
            raise

        if keep:
            self._record_attempt(
                AnalysisAttempt(
                    self._batch,
                    stage,
                    "converged" if np.all(result.converged) else "analysis_failed",
                    designs,
                    result.initial_couplings,
                    result.converged,
                    result.scaled_error,
                    result.sweeps,
                    result.calls,
                    result.rows,
                    result.elapsed_seconds,
                )
            )
        return result

    def _record_attempt(self, attempt: AnalysisAttempt) -> None:
        """Apply history controls to whole batches, keeping a retry with its primary."""
        history = self._attempts
        if attempt.stage == "fallback":
            history[-1] += (attempt,)
            return
        if history:
            last = history[-1][0].number
            if last != 1 and last % self.history_options.history_stride:
                history.pop()
        history.append((attempt,))

    def _governing(
        self, packed: FloatArray, inputs: FloatArray, outputs: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Test the submitted unknowns without solving for replacement values."""
        p = self.problem
        raw = np.empty((len(packed), p.state_width + p.output_width))
        scaled = np.empty_like(raw)
        if not len(packed):
            return raw, scaled
        state_start = p.design_width + p.output_width
        offset = 0
        for d in p.disciplines:
            proposed = outputs[:, p.output_columns(d)]
            state_stop = state_start + sum(s.width for s in d.states)
            block = slice(offset, offset + len(d.residual_scale))
            if d.residual is not None:
                rows = np.column_stack(
                    (inputs[:, p.input_columns(d)], packed[:, state_start:state_stop], proposed)
                )
                self._reserve(d, len(rows))
                raw[:, block], scaled[:, block] = _residuals(
                    d.residual, rows, d.name, d.residual_scale
                )
            else:
                computed = self._call(p, d, inputs)
                raw[:, block], scaled[:, block] = _discrepancies(
                    proposed, computed, d.residual_scale
                )
                if not np.isfinite(scaled[:, block]).all():
                    raise ValueError(f"{d.name} scaled residual exceeds the floating-point range.")
            offset += len(d.residual_scale)
            state_start = state_stop
        return raw, scaled

    def evaluate(self, packed: ArrayLike) -> Observation:
        """Evaluate a batch of physical coordinates with the original model callbacks.

        Parameters
        ----------
        packed : array_like
            A finite physical vector or matrix with columns in ``variables`` order.
            Use :meth:`to_physical` on rows from Point.

        Returns
        -------
        Observation
            Unscaled values for the supplied rows.

        Raises
        ------
        ValueError
            A row or callback has invalid shape or data.
        RuntimeError
            The coupled analysis failed. Use :func:`solve` for a structured failure.
        """
        start = time.perf_counter()
        z = as_points(packed, dimension=len(self.variables))
        if self._last is not None and np.array_equal(self._last.packed, z):
            self._hits += 1
            return self._last
        self._batch += 1

        p = self.problem
        analysis = None
        local_error = np.zeros(len(z))
        governing = scaled_governing = np.empty((len(z), 0))
        consistency = scaled = np.empty((len(z), 0))
        if isinstance(self.architecture, MDF):
            analysis = self._mdf(z[:, : p.design_width], self.architecture)
            values = analysis.values
            local_error = analysis.local_error
        elif isinstance(self.architecture, IDF):
            # Never send an earlier discipline's computed output to a later input.
            inputs = np.zeros((len(z), p.design_width + p.output_width))
            inputs[:, : p.design_width] = z[:, : p.design_width]
            targets = z[:, p.design_width :]
            inputs[:, p.coupling_columns] = targets
            values = inputs.copy()
            if len(z):
                workers = self.architecture.workers
                with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
                    _simultaneous(
                        p,
                        p.disciplines,
                        inputs,
                        values,
                        pool=pool,
                        call=lambda d, source: self._call(p, d, source, local_error),
                        charge=self._reserve,
                    )
        else:
            stop = p.design_width + p.output_width
            values = z[:, :stop]
            inputs = values
            if isinstance(self.architecture, AAO):
                inputs = values.copy()
                inputs[:, p.coupling_columns] = z[:, stop + p.state_width :]
            governing, scaled_governing = self._governing(z, inputs, values)
        if isinstance(self.architecture, (IDF, AAO)):
            consistency, scaled = _discrepancies(
                inputs[:, p.coupling_columns], values[:, p.coupling_columns], self._scales
            )
            if not np.isfinite(scaled).all():
                raise ValueError("Scaled target discrepancy exceeds the floating-point range.")

        with np.errstate(over="raise", invalid="raise"):
            objectives = _terms(p, p.objectives, values).sum(axis=1)
        inequalities = _terms(p, p.inequalities, values)
        equalities = _terms(p, p.equalities, values)
        self._evaluations += 1
        current = Observation(
            self._batch,
            z,
            values,
            objectives,
            inequalities,
            equalities,
            consistency,
            scaled,
            governing,
            scaled_governing,
            local_error,
            analysis,
            time.perf_counter() - start,
            sum(self._rows.values()),
            p,
        )
        if self._history is not None:
            self._feasible.check_batch(current, self.packed_bounds, self._tolerance)
        self._last = current
        history, controls = self._history, self.history_options
        if history is not None and controls.retain_evaluations:
            if history and history[-1].number != 1 and history[-1].number % controls.history_stride:
                history.pop()
            history.append(current)
            if controls.history_limit is not None and len(history) > controls.history_limit:
                del history[0]
        return current

    def _objective(self, points: FloatArray) -> FloatArray:
        return self.evaluate(self.to_physical(points) if self._scaled else points).objectives

    def _constraints(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        trial = self.evaluate(self.to_physical(points) if self._scaled else points)
        return trial.inequalities, np.column_stack(
            (trial.equalities, trial.scaled_governing, trial.scaled_consistency)
        )

    def _jacobians(self, packed: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Share one derivative assembly across both solver callbacks at a trial."""
        mode = self.architecture.gradient
        if mode is None:
            raise ValueError("Select a gradient in the architecture before differentiating.")
        if np.ndim(packed) != 1:
            raise ValueError("The gradient requires one packed design vector.")
        trial = self.evaluate(packed)
        if self._partials is not None and self._partial_number == trial.number:
            return self._partials
        if mode in ("direct", "adjoint"):
            constraints = (
                self.problem.inequalities + self.problem.equalities
                if self._analytical_constraints
                else ()
            )
            totals = _totals(
                self.problem,
                trial.values[0],
                constraints,
                mode,
                "analytical",
                0.0,
                False,
                False,
                reserve=self._reserve,
            )
            self._partials = totals.objective, totals.inequalities, totals.equalities
        else:
            self._partials = _packed_derivatives(
                self.problem,
                trial.packed[0],
                trial.values[0],
                self._scales,
                full=isinstance(self.architecture, (SAND, AAO)),
                reserve=self._reserve,
            )
        self._partial_number = trial.number
        return self._partials

    def gradient(self, packed: ArrayLike) -> FloatArray:
        """Differentiate the summed objective in physical coordinates.

        Parameters
        ----------
        packed : array_like
            One finite physical vector in ``variables`` order.

        Returns
        -------
        FloatArray
            One derivative per packed variable in physical units.

        Raises
        ------
        ValueError
            The architecture has no gradient selected, or a value or derivative is invalid.
        RuntimeError
            The analysis failed at this trial.
        """
        return self._jacobians(packed)[0].copy()

    def _point_derivative(self, derivative: FloatArray) -> FloatArray:
        """Apply the chain rule for Point's scaled design coordinates."""
        with np.errstate(over="ignore", under="ignore"):
            scaled = derivative * self._units
        if not np.isfinite(scaled).all() or np.any((derivative != 0) & (scaled == 0)):
            raise ValueError("The scaled derivative exceeds the solver range. Check Design.scale.")
        return scaled

    def _point_gradient(self, packed: FloatArray) -> FloatArray:
        """Return the objective gradient in Point coordinates."""
        return self._point_derivative(self.gradient(self.to_physical(packed)))

    def _constraint_jacobian(self, packed: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Give Point the original and generated constraint rows in solver order."""
        _, inequalities, equalities = self._jacobians(self.to_physical(packed))
        return self._point_derivative(inequalities), self._point_derivative(equalities)


def formulate(
    problem: Problem,
    architecture: MDF | IDF | SAND | AAO,
    *,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
    history_options: HistoryOptions | None = None,
) -> Formulation:
    """Build the Point problem without running a discipline.

    Parameters
    ----------
    problem : Problem
        Deterministic model with at least one objective term.
    architecture : MDF, IDF, SAND or AAO
        Choice of how to enforce coupling consistency.
    initial_couplings : mapping of Output to array_like, optional
        Initial vectors for feedback sources in MDF or coupled sources in IDF. Supply
        all output vectors for SAND and AAO. AAO starts each target at its response.
    tolerance : float
        Finite nonnegative Point tolerance for logical and scaled consistency residuals.
    history_options : HistoryOptions or None
        Analysis retention. None uses the defaults.

    Returns
    -------
    Formulation
        Inspectable packing and evaluator.

    Raises
    ------
    TypeError, ValueError
        A declaration, initial value or option is invalid.
    """
    return Formulation(
        problem,
        architecture,
        initial_couplings=initial_couplings,
        tolerance=tolerance,
        history_options=HistoryOptions() if history_options is None else history_options,
    )


def _check_gradient(problem: Problem) -> None:
    """Do not hide numerical discipline work inside a gradient callback."""
    for item in problem.disciplines + problem.objectives:
        if item.inputs and item.jacobian is None:
            label = item.name if isinstance(item, Discipline) else "Each objective with inputs"
            raise ValueError(f"{label} needs a declared jacobian for the analytical gradient.")


def mdf_gradient(
    form: Formulation, *, method: Literal["direct", "adjoint"] = "adjoint", sparse: bool = False
) -> Callable[[FloatArray], FloatArray]:
    """Build an analytical objective gradient for a multidisciplinary feasible (MDF) problem.

    Pass the callback to a Point solver that accepts a gradient. It shares
    the formulation's cached analysis and differentiates its equilibrium.

    Parameters
    ----------
    form : Formulation
        MDF problem with Jacobians on all disciplines and objective terms with inputs.
    method : {"direct", "adjoint"}
        Direction of the feedback solve.
    sparse : bool
        True selects sparse factorization. See :func:`total_derivatives`.

    Returns
    -------
    callable
        The summed cost gradient in Point coordinates. Both the input and
        derivative use the scaled design variables of ``form.point_problem``.

    Raises
    ------
    ValueError
        Invalid formulation, options, design, partials or feedback linearization.
    RuntimeError
        The coupled analysis failed at a requested design.
    """
    if not isinstance(form.architecture, MDF):
        raise ValueError("An MDF gradient requires an MDF formulation.")
    if method not in ("direct", "adjoint") or not isinstance(sparse, bool):
        raise ValueError("Use direct or adjoint and a Boolean sparse option.")
    _check_gradient(form.problem)

    def gradient(design: FloatArray) -> FloatArray:
        if design.ndim != 1:
            raise ValueError("The MDF gradient requires one design vector.")
        base = form.evaluate(form.to_physical(design)).values[0]
        totals = _totals(
            form.problem,
            base,
            (),
            method,
            "analytical",
            0.0,
            False,
            sparse,
            reserve=form._reserve,
        )
        return form._point_derivative(totals.objective)

    return gradient


def _solver_options(
    form: Formulation | MDF | IDF | SAND | AAO, solver: str, options: SolverOptions | None
) -> tuple[SolverSpec, SolverOptions | None]:
    """Check the solver selection even when an incompatible model has no formulation."""
    spec = point.describe_solver(solver)
    method = form.architecture if isinstance(form, Formulation) else form
    if method.gradient is not None:
        if options is None:
            options = ScipyMinimizeOptions()
        if spec.name != "scipy-minimize" or not isinstance(options, ScipyMinimizeOptions):
            raise ValueError("Use scipy-minimize with ScipyMinimizeOptions for these gradients.")
        if options.gradient is not None:
            raise ValueError("Specify the objective gradient only once.")
        if options.method in ("Nelder-Mead", "Powell", "COBYLA", "COBYQA"):
            raise ValueError(f"{options.method} does not use a supplied objective gradient.")
        if isinstance(form, Formulation):
            options = replace(options, gradient=form._point_gradient)
    if spec.problem_family != "scalar":
        raise ValueError("MDO requires a scalar Point solver.")
    if options is not None:
        _, expected = spec.load()
        if expected is not None and not isinstance(options, expected):
            raise TypeError(f"solver options must be {expected.__name__}.")
    if not isinstance(form, Formulation):
        if isinstance(options, ScipyMinimizeOptions):
            options.check_support(gradient_supplied=method.gradient is not None)
        return spec, options
    bounds = form.point_problem.bounds
    if isinstance(options, ScipyMinimizeOptions):
        options.check_support(
            bounded=bool(np.isfinite(bounds.lower).any() or np.isfinite(bounds.upper).any()),
            constrained=form.point_problem.has_constraints,
            equalities=bool(form.equalities),
        )
    if spec.name == "scipy-differential-evolution" and not (
        np.isfinite(bounds.lower).all() and np.isfinite(bounds.upper).all()
    ):
        raise ValueError("SciPy differential evolution requires finite bounds.")
    if form.point_problem.has_constraints and spec.name not in {
        "scipy-minimize",
        "sqp",
        "mma",
        "slp",
        "augmented-lagrangian",
        "interior-point",
        "filter-sqp",
        "trust-region-sqp",
        "reduced-hessian-sqp",
        "cobyqa",
        "generalized-reduced-gradient",
        "scipy-differential-evolution",
    }:
        raise ValueError(
            f"{spec.name} is not supported for constrained MDO. Use scipy-minimize or sqp."
        )
    return spec, options


def solve(
    problem: Problem,
    architecture: MDF | IDF | SAND | AAO,
    *,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    solver: str = "scipy-minimize",
    options: SolverOptions | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
    history_options: HistoryOptions | None = None,
    max_discipline_rows: int | None = None,
) -> MdoResult:
    """Optimize and verify the submitted point in the original model.

    Parameters
    ----------
    problem, architecture, initial_couplings, tolerance, history_options
        Model and controls of :func:`formulate`. History retention also applies to observations.
    solver : str
        Scalar Point solver. Constrained problems require a nonlinear constraint solver
        such as the default scipy-minimize or sqp.
    options : SolverOptions or None
        Point solver options. None uses the solver defaults. User-supplied Point
        callbacks, including gradients, must use Point coordinates as described
        in :class:`Formulation`. Model functions and local Jacobians use physical units.
    max_discipline_rows : int or None
        Nonnegative cap on all discipline rows including final checks. None sets no cap.

    Returns
    -------
    MdoResult
        Candidate, solver status, convergence evidence and work totals.

    Raises
    ------
    TypeError, ValueError
        A declaration, callback result, solver or option is invalid.
    """
    start = time.perf_counter()
    if max_discipline_rows is not None:
        max_discipline_rows = validate_integer(
            max_discipline_rows, "max_discipline_rows", minimum=0
        )
    requested_options = options
    form = formulate(
        problem,
        architecture,
        initial_couplings=initial_couplings,
        tolerance=tolerance,
        history_options=history_options,
    )
    spec, options = _solver_options(form, solver, options)
    history: list[Observation] = []
    form._history = history
    form._row_limit = max_discipline_rows
    run: point.OptimizationResult | None = None
    final = None
    failed = None
    local_failure = None
    feasible = consistent = satisfied = None
    try:
        result = point.solve(form.point_problem, spec, options=options)
        if not isinstance(result, point.OptimizationResult):
            raise TypeError("Expected a scalar Point result.")
        run = result
        status = run.status.value
        # A finite solver point may still be outside its declared model domain.
        if not np.all(form.point_problem.bounds.contains(run.point)):
            feasible = False
        elif form._evaluations:
            final = form.evaluate(form.to_physical(run.point))
            satisfied = bool(
                np.all(final.inequalities <= tolerance)
                and np.all(np.abs(final.equalities) <= tolerance)
            )
            # Inner convergence alone can be looser than the run's agreement criterion.
            consistent = bool(np.all(agreement_error(final) <= tolerance))
            feasible = consistent and satisfied
        if run.success and feasible is not True:
            status = "verification_failed"
    except _AnalysisFailedError as error:
        failed = error.analysis
        status = "analysis_failed"
    except LocalSolveError as error:
        local_failure = error
        status = "local_solve_failed"
    except _RowLimitError:
        status = "max_discipline_rows"
    finally:
        # Later inspection of the Point callbacks must not spend this run's budget.
        form._history = None
        form._row_limit = None
        form._last = None
        form._partials = None
    return MdoResult(
        problem=problem,
        architecture=architecture,
        solver=spec.name,
        solver_options=requested_options,
        packed_bounds=form.packed_bounds,
        first_feasible=form._feasible.first,
        best_feasible=form._feasible.best,
        initial_couplings=form._initial,
        initial_outputs=form._initial_outputs,
        tolerance=tolerance,
        status=status,
        success=run is not None and run.success and feasible is True,
        feasible=feasible,
        consistent=consistent,
        constraints_satisfied=satisfied,
        point_result=run,
        final=final,
        failed_analysis=failed,
        local_failure=local_failure,
        calls=form._calls,
        rows=form._rows,
        n_evaluations=form._evaluations,
        cache_hits=form._hits,
        max_discipline_rows=max_discipline_rows,
        elapsed_seconds=time.perf_counter() - start,
        history_options=form.history_options,
        history=tuple(history),
        attempts=form.attempts,
    )
