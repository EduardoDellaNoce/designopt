# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Coordinate discipline optimizations and check a submitted system design.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The coordinator proposes a design and responses. A verification pass evaluates
each discipline at the same proposal, without feeding any updates forward.
Agreement requires the proposed responses to equal the computed responses.
Independent copies of a quantity can impose additional agreement conditions.
The original terms use the recomputed responses. When those change a coupling
input, a second pass checks these values before they can qualify as feasible.

Inner optimizers use Point's constrained minimization. A local success cannot
certify system feasibility or optimality. Each architecture chooses when to
stop and which local decisions to record. The session counts verification,
derivative probes and nested solves against one discipline work limit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Never, Protocol

import numpy as np
from numpy.typing import ArrayLike

from designoptpy import point
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_vector
from designoptpy.core.io import RunResultsValue
from designoptpy.core.validation import validate_integer
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.problem import DEFAULT_CONSTRAINT_TOLERANCE
from designoptpy.point.workflow_dispatch import SolverOptions

from .analysis import (
    AnalysisOptions,
    HistoryOptions,
    _analyze,
    _discrepancies,
    evaluate_discipline,
)
from .formulation import _terms
from .incumbent import FeasibleDesign, FeasibleHistory
from .problem import Discipline, Output, Problem, Term, initial_values
from .states import LocalSolveError, _LocalEquations

if TYPE_CHECKING:
    from .dispatch import Distributed

type Metric = float | FloatArray


def _tolerance(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    if not np.isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return float(value)


class SubproblemDriver(Protocol):
    """Solve a scalar Point problem supplied by a coordination method.

    The driver receives optimizer coordinates. For a scaled subproblem these
    are ``(x - origin) / scales``. Point callbacks accept batches in those
    coordinates. They evaluate the original model and charge its work.
    """

    def __call__(self, problem: point.OptimizationProblem, /) -> point.OptimizationResult:
        """Return a scalar Point result in the supplied coordinates.

        Parameters
        ----------
        problem : OptimizationProblem
            Initial design, bounds, objective and optional nonlinear constraints.

        Returns
        -------
        OptimizationResult
            Endpoint and stop status. Point checks feasibility independently.
        """
        ...


@dataclass(frozen=True, slots=True)
class SubproblemSolver:
    """Choose a scalar Point solver or driver for one level of coordination.

    The selected solver must support the bounds and constraints of that
    subproblem. A less accurate local solve can change a system gradient
    obtained by reoptimization. Check the original feasibility and work.

    Attributes
    ----------
    solver : str or SubproblemDriver
        Solver name accepted by :func:`designoptpy.point.describe_solver`
        or a callable that accepts one Point problem. Configure a callable
        inside the driver. Archives save its qualified name only.
    options : SolverOptions or None
        Solver-specific Point options. None uses the solver's own defaults.

    Raises
    ------
    TypeError, ValueError
        Unknown solver, nonscalar problem family or incompatible options.
    """

    solver: str | SubproblemDriver
    options: SolverOptions | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.solver, str):
            if not callable(self.solver):
                raise TypeError("solver must be a Point solver name or a callable driver.")
            if self.options is not None:
                raise TypeError("Configure a custom driver directly. Leave options unset.")
            return
        spec = point.describe_solver(self.solver)
        if spec.problem_family != "scalar":
            raise ValueError("A coordination subproblem needs a scalar Point solver.")
        if self.options is not None:
            _, expected = spec.load()
            if expected is not None and not isinstance(self.options, expected):
                raise TypeError(f"{spec.name} requires {expected.__name__}.")
        object.__setattr__(self, "solver", spec.name)


@dataclass(frozen=True, slots=True)
class CoordinationOptions:
    """Set the iteration and analysis controls of a coordination method.

    Attributes
    ----------
    max_iterations : int
        Positive limit on coordination sweeps or ASO outer optimizer iterations.
        CO and QSD use only max_system_evaluations for the outer limit.
    max_system_evaluations : int
        Positive limit on uncached system trials for CO, QSD and ASO.
        This includes optimizer probes and excludes final verification.
    step_tolerance : float
        Finite nonnegative threshold for the architecture's step test.
    analysis : AnalysisOptions
        Coupled analysis settings when an architecture requests equilibrium.
    system_solver : SubproblemSolver or None
        Override the system optimizer, including a collaborative optimization
        method's own solver choice. None keeps the architecture's settings.
        No override applies to a closed-form update, a linear program or the
        specialized asymmetric subspace optimization gradient solve.
    discipline_solvers : mapping of str to SubproblemSolver
        Override the local optimizer by discipline name. Other disciplines
        keep their method settings. Fixed subproblems need only a check.
        Linear programs retain their specialized solver.

    Raises
    ------
    TypeError, ValueError
        A control has the wrong type or lies outside its domain.
    """

    max_iterations: int = 30
    max_system_evaluations: int = 30
    step_tolerance: float = 1e-6
    analysis: AnalysisOptions = field(default_factory=AnalysisOptions)
    system_solver: SubproblemSolver | None = None
    discipline_solvers: Mapping[str, SubproblemSolver] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check controls before calling a discipline."""
        object.__setattr__(
            self,
            "max_iterations",
            validate_integer(self.max_iterations, "max_iterations", minimum=1),
        )
        object.__setattr__(
            self,
            "max_system_evaluations",
            validate_integer(self.max_system_evaluations, "max_system_evaluations", minimum=1),
        )
        object.__setattr__(
            self, "step_tolerance", _tolerance(self.step_tolerance, "step_tolerance")
        )
        if not isinstance(self.analysis, AnalysisOptions):
            raise TypeError("analysis must be AnalysisOptions.")
        if self.system_solver is not None and not isinstance(self.system_solver, SubproblemSolver):
            raise TypeError("system_solver must be a SubproblemSolver.")
        if not isinstance(self.discipline_solvers, Mapping):
            raise TypeError("discipline_solvers must map discipline names to solvers.")
        for name, solver in self.discipline_solvers.items():
            if not isinstance(name, str) or not isinstance(solver, SubproblemSolver):
                raise TypeError("discipline_solvers must map strings to SubproblemSolver records.")
        object.__setattr__(
            self, "discipline_solvers", MappingProxyType(dict(self.discipline_solvers))
        )


@dataclass(frozen=True, slots=True)
class Values:
    """One scalar objective and two vectors of constraint residuals."""

    cost: float
    inequalities: FloatArray
    equalities: FloatArray

    @property
    def violation(self) -> float:
        """Largest positive inequality or absolute equality residual, zero if absent."""
        return float(
            max(
                np.max(self.inequalities, initial=0.0), np.max(np.abs(self.equalities), initial=0.0)
            )
        )


@dataclass(frozen=True, slots=True, eq=False)
class Decision(ImmutableArrayRecord):
    """One local solve, system solve or method-specific observation.

    Attributes
    ----------
    label : str
        Subproblem or observation name supplied by the method.
    status : str
        Point stop status, "fixed" for a feasible fixed subproblem, "infeasible"
        for a failed fixed check, or "recorded" for a method observation.
    metrics : mapping of str to float or FloatArray
        Numerical evidence. Solver entries include the start, endpoint,
        iteration count and unique evaluation count. Endpoints within bounds
        also have an evaluated cost and residuals. Optimizer history
        columns give iteration, cost and variables. Endpoints and histories use
        original units. The optimizer uses (variables - origin) / scales.
        Analysis history columns give
        feedback group, sweep number and maximum scaled error.
    solver : str or None
        Point solver name or qualified driver name. None for other observations.
    solver_options : RunResultsValue
        Point options, including defaults for a named solver. None for
        custom drivers and observations without a Point options record.
    """

    label: str
    status: str
    metrics: Mapping[str, Metric]
    solver: str | None = None
    solver_options: RunResultsValue = None


@dataclass(frozen=True, slots=True, eq=False)
class CoordinationStep(ImmutableArrayRecord):
    """One complete verification pass and the decisions that led to it.

    Attributes
    ----------
    number : int
        One-based sweep number before history thinning.
    design, outputs : FloatArray
        Submitted design and response vectors, each in declaration order.
    responses, consistency : FloatArray
        Recomputed responses and submitted minus recomputed values in original units.
    mismatch : FloatArray
        Additional scaled differences between local copies and shared values.
    objective_value : float
        Original summed cost at the recomputed responses.
    inequalities, equalities : FloatArray
        Original constraint terms at the recomputed responses.
    scaled_error : float
        Maximum scaled error across both passes, copies and local equations.
    local_error : float
        Largest scaled local governing error across the verification passes.
    response_check : FloatArray or None
        Responses at the recomputed vector when the first pass passed and
        changed a coupling input. None when no second pass was necessary.
    violation : float
        Maximum positive inequality or absolute equality residual.
    feasible : bool
        Design bounds, original constraints and all agreement tests passed.
    discipline_rows : int
        Cumulative discipline rows through this check.
    elapsed_seconds : float
        Elapsed wall time from the start through this check.
    decisions : tuple of Decision
        Recorded subproblems and observations since the preceding sweep.
    metrics : mapping of str to float or FloatArray
        Method-specific evidence such as penalties, predictions and step lengths.
    """

    number: int
    design: FloatArray
    outputs: FloatArray
    responses: FloatArray
    consistency: FloatArray
    mismatch: FloatArray
    objective_value: float
    inequalities: FloatArray
    equalities: FloatArray
    scaled_error: float
    violation: float
    feasible: bool
    discipline_rows: int
    elapsed_seconds: float
    decisions: tuple[Decision, ...]
    metrics: Mapping[str, Metric]
    local_error: float
    response_check: FloatArray | None


@dataclass(frozen=True, slots=True, eq=False)
class CoordinationResult(ImmutableArrayRecord):
    """Outcome of a coordinated optimization and the evidence for its verdict.

    Attributes
    ----------
    problem : Problem
        The original model with its callbacks.
    architecture : str
        Method name.
    settings : mapping of str to RunResultsValue
        Method-specific settings. A custom callback is identified by name.
        User mappings become ordered name and value entries. This keeps
        discipline names distinct from reserved archive keys.
    options, history_options : CoordinationOptions, HistoryOptions
        Numerical controls and retention policy.
    initial_outputs : FloatArray
        Starting response vector. Unspecified private values start at zero.
    tolerance : float
        Constraint and scaled agreement threshold.
    max_discipline_rows : int or None
        Shared row limit. None means unlimited.
    status : str
        "converged" means the method stopped with a verified design.
        "max_iterations", "max_system_evaluations" or "max_discipline_rows" means
        the corresponding limit stopped work.
        "analysis_failed" means the feedback iteration failed. "local_solve_failed"
        identifies an unsolved discipline equation. "subproblem_failed" means an
        optimization with a replaceable driver failed. Its decision identifies
        the system or discipline. "verification_failed" means the method requested
        success without a feasible final step. "system_failed" and
        "linear_program_failed" identify a failed system or linear optimization.
        "unresolved_derivative" means a finite difference was unavailable.
        "sensitivity_unavailable" means a derivative of the optimized or coupled
        system failed its numerical checks. "penalty_range" and "penalty_overflow"
        mark parameters outside the numerical range or an overflowing update.
    success : bool
        True only for a verified convergence. This does not certify optimality.
    first_feasible, best_feasible : FeasibleDesign or None
        First and lowest-cost feasible checks, even with no retained history.
    history : tuple of CoordinationStep
        Retained sweeps. The last completed sweep is also available as final.
    final : CoordinationStep or None
        Latest complete check, even on a later interruption. None before any check.
    pending : tuple of Decision
        Recorded decisions after the last complete check.
    calls, rows : mapping of str to int
        Actual calls and rows by discipline, including unfinished work. A residual-only
        discipline counts each local equation evaluation.
    elapsed_seconds : float
        Total wall time through the end of the run.
    """

    problem: Problem
    architecture: str
    settings: Mapping[str, RunResultsValue]
    options: CoordinationOptions
    history_options: HistoryOptions
    initial_outputs: FloatArray
    tolerance: float
    max_discipline_rows: int | None
    status: str
    success: bool
    history: tuple[CoordinationStep, ...]
    final: CoordinationStep | None
    pending: tuple[Decision, ...]
    first_feasible: FeasibleDesign | None
    best_feasible: FeasibleDesign | None
    calls: Mapping[str, int]
    rows: Mapping[str, int]
    elapsed_seconds: float

    @property
    def design(self) -> FloatArray | None:
        """Last fully checked design or None before any check."""
        return None if self.final is None else self.final.design

    @property
    def objective_value(self) -> float | None:
        """Last checked original cost or None before any check."""
        return None if self.final is None else self.final.objective_value

    @property
    def consistent(self) -> bool | None:
        """Whether the last agreement test passed, or None without a check."""
        return None if self.final is None else self.final.scaled_error <= self.tolerance

    @property
    def constraints_satisfied(self) -> bool | None:
        """Whether the last original constraint terms passed, or None without a check."""
        return None if self.final is None else self.final.violation <= self.tolerance

    @property
    def feasible(self) -> bool | None:
        """Whether the last complete check passed, or None without a check."""
        return None if self.final is None else self.final.feasible


class CoordinationStop(RuntimeError):  # noqa: N818 - control transfer across nested optimizers
    """Stop nested solves and pass their status to the outer driver."""


def _callable_name(value: Callable[..., object]) -> str:
    module = getattr(value, "__module__", type(value).__module__)
    name = getattr(value, "__qualname__", type(value).__qualname__)
    return f"{module}.{name}"


def _setting(value: object) -> RunResultsValue:
    """Keep numeric configuration while excluding live callback instances."""
    if value is None or isinstance(value, (bool, str, float, int)):
        return value
    if isinstance(value, (np.generic, np.ndarray)):
        return _setting(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_setting(v) for v in value]
    if isinstance(value, Mapping):
        return [{"name": str(k), "value": _setting(v)} for k, v in value.items()]
    if callable(value):
        return _callable_name(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _setting(getattr(value, f.name)) for f in fields(value)}
    return str(getattr(value, "__qualname__", type(value).__qualname__))


def _solver_settings(solver: str, options: SolverOptions | None) -> RunResultsValue:
    """Resolve the default options of a named Point solver for the run record."""
    if options is None:
        _, cls = point.describe_solver(solver).load()
        if cls is not None:
            try:
                options = cls()
            except TypeError:
                # Some options require arguments and have no default record.
                return None
    return _setting(options)


class Session:
    """One mutable coordination run. Array arguments here are individual rows."""

    def __init__(
        self,
        problem: Problem,
        *,
        initial_couplings: Mapping[Output, ArrayLike] | None = None,
        options: CoordinationOptions | None = None,
        tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
        history_options: HistoryOptions | None = None,
        max_discipline_rows: int | None = None,
    ) -> None:
        if not isinstance(problem, Problem):
            raise TypeError("problem must be a Problem.")
        if not problem.objectives:
            raise ValueError("Optimization needs at least one objective term.")
        for d in problem.disciplines:
            d._require_response()
        self.started = perf_counter()
        self.problem = problem
        self.options = CoordinationOptions() if options is None else options
        self.history_options = HistoryOptions() if history_options is None else history_options
        if not isinstance(self.options, CoordinationOptions):
            raise TypeError("options must be CoordinationOptions.")
        names = {d.name for d in problem.disciplines}
        unknown = set(self.options.discipline_solvers) - names
        if unknown:
            raise ValueError(f"Unknown discipline solver assignments: {sorted(unknown)}.")
        if not isinstance(self.history_options, HistoryOptions):
            raise TypeError("history_options must be HistoryOptions.")
        self.tolerance = _tolerance(tolerance, "tolerance")
        self.max_discipline_rows = (
            None
            if max_discipline_rows is None
            else validate_integer(max_discipline_rows, "max_discipline_rows", minimum=0)
        )
        seed = initial_values(problem, initial_couplings, problem.couplings)
        self.x, self.y = seed[: problem.design_width], seed[problem.design_width :]
        self.initial_outputs = self.y.copy()
        self.lower, self.upper = problem.lower, problem.upper
        self.y_lower = np.concatenate([out.lower for out in problem.outputs])
        self.y_upper = np.concatenate([out.upper for out in problem.outputs])
        self.scales = np.concatenate([out.scale for out in problem.outputs])
        self.coupled = np.asarray(problem.coupling_columns, dtype=np.int64) - problem.design_width
        self.shared = self._design_indices(None)
        self.calls = dict.fromkeys((d.name for d in problem.disciplines), 0)
        self.rows = self.calls.copy()
        self.status = "max_iterations"
        self.history: list[CoordinationStep] = []
        self.pending: list[Decision] = []
        self.final: CoordinationStep | None = None
        self._feasible = FeasibleHistory()

    def check_solvers(self, architecture: Distributed) -> None:
        """Reject overrides that the selected architecture cannot use."""
        from .aso import ASO
        from .bliss import BLISS
        from .eco import ECO
        from .mdois import MDOIS

        if self.options.system_solver is not None and isinstance(
            architecture, (ASO, BLISS, ECO, MDOIS)
        ):
            raise ValueError(f"{type(architecture).__name__} cannot override the system solver.")
        names = set(self.options.discipline_solvers)
        if isinstance(architecture, BLISS) and names:
            raise ValueError("BLISS requires its own linear program solver.")
        if isinstance(architecture, ASO) and names - {architecture.embedded}:
            raise ValueError("Only the embedded discipline has a local solver in ASO.")

    def _design_indices(self, owner: str | None) -> IntArray:
        return np.asarray(
            [i for x in self.problem.designs if x.owner == owner for i in self.problem.columns(x)],
            dtype=np.int64,
        )

    def local(self, d: Discipline) -> IntArray:
        """Return the design indices owned by the discipline."""
        return self._design_indices(d.name)

    def outputs(self, d: Discipline) -> IntArray:
        """Return the indices in the response vector produced by this discipline."""
        return (
            np.asarray(self.problem.output_columns(d), dtype=np.int64) - self.problem.design_width
        )

    def _reserve(self, d: Discipline, rows: int) -> None:
        if (
            self.max_discipline_rows is not None
            and sum(self.rows.values()) + rows > self.max_discipline_rows
        ):
            self.stop("max_discipline_rows")
        self.calls[d.name] += 1
        self.rows[d.name] += rows

    def _call(
        self,
        problem: Problem,
        d: Discipline,
        values: FloatArray,
        *,
        local_error: FloatArray | None = None,
    ) -> FloatArray:
        if isinstance(d.function, _LocalEquations):
            inputs = values[:, problem.input_columns(d)]
            try:
                return d.function(
                    inputs, reserve=lambda n: self._reserve(d, n), local_error=local_error
                )
            except LocalSolveError as error:
                run = error.result
                self._log(
                    d.name,
                    run.status.value,
                    row=float(error.row),
                    inputs=inputs[error.row],
                    point=run.point,
                    residuals=np.empty(0) if run.final_residuals is None else run.final_residuals,
                    iterations=float(run.n_iterations),
                )
                self.stop("local_solve_failed")
        self._reserve(d, len(values))
        return evaluate_discipline(problem, d, values)

    def response(self, d: Discipline, x: FloatArray, y: FloatArray) -> FloatArray:
        """Evaluate a discipline at fixed inputs and charge its work to this run."""
        return self._call(self.problem, d, np.concatenate((x, y))[None, :]).ravel()

    def _values(
        self, x: FloatArray, y: FloatArray, owner: str | None, *, all_owners: bool
    ) -> Values:
        row = np.concatenate((x, y))[None, :]

        def group(terms: tuple[Term, ...]) -> FloatArray:
            selected = terms if all_owners else tuple(t for t in terms if t.owner == owner)
            return _terms(self.problem, selected, row).ravel()

        with np.errstate(over="raise", invalid="raise"):
            cost = float(group(self.problem.objectives).sum())
        return Values(
            cost,
            group(self.problem.inequalities),
            group(self.problem.equalities),
        )

    def terms(self, x: FloatArray, y: FloatArray, owner: str | None) -> Values:
        """Evaluate only one owner's terms. None selects system terms."""
        return self._values(x, y, owner, all_owners=False)

    def all_terms(self, x: FloatArray, y: FloatArray) -> Values:
        """Evaluate the original cost and constraints in declared order."""
        return self._values(x, y, None, all_owners=True)

    def analyze(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Return all responses at equilibrium, stopping on nonconvergence."""
        seed = {
            out: y[np.asarray(self.problem.columns(out)) - self.problem.design_width]
            for out in self.problem.outputs
        }
        run = _analyze(
            self.problem,
            x,
            initial_couplings=seed,
            options=self.options.analysis,
            history_options=self.history_options,
            evaluate=self._call,
            parallel_reserve=self._reserve,
        )
        self._log(
            "analysis",
            "converged" if run.converged[0] else "analysis_failed",
            design=x,
            initial=y,
            outputs=run.values[0, self.problem.design_width :],
            sweeps=float(run.sweeps[0]),
            scaled_error=float(run.scaled_error[0]),
            history=np.array(
                [(step.group, step.number, step.scaled_error[0]) for step in run.history],
                dtype=float,
            ).reshape(-1, 3),
            elapsed_seconds=run.elapsed_seconds,
        )
        if not run.converged[0]:
            self.stop("analysis_failed")
        return run.values[0, self.problem.design_width :].copy()

    def _log(
        self, label: str, status: str, choice: SubproblemSolver | None = None, /, **metrics: Metric
    ) -> None:
        controls = self.history_options
        if controls.retain_evaluations and controls.history_limit != 0:
            name, options = None, None
            if choice is not None:
                if isinstance(choice.solver, str):
                    name = choice.solver
                    options = _solver_settings(name, choice.options)
                else:
                    name = _callable_name(choice.solver)
            self.pending.append(Decision(label, status, metrics, name, options))
            if controls.history_limit is not None and len(self.pending) > controls.history_limit:
                del self.pending[0]

    def note(self, label: str, **metrics: Metric) -> None:
        """Add numerical evidence to the next coordination record."""
        self._log(label, "recorded", **metrics)

    def stop(self, status: str) -> Never:
        """Interrupt the outer method even when called inside nested optimizations."""
        self.status = status
        raise CoordinationStop(status)

    def finish(self, status: str = "converged") -> None:
        """Accept a convergence claim only after an exact verification passed."""
        if status == "converged" and (self.final is None or not self.final.feasible):
            status = "verification_failed"
        self.status = status

    def result(self, name: str, method: object) -> CoordinationResult:
        """Snapshot the complete and interrupted steps without evaluating callbacks."""
        settings = _setting(method)
        if not isinstance(settings, dict):
            raise TypeError("Expected a method options record.")
        return CoordinationResult(
            self.problem,
            name,
            settings,
            self.options,
            self.history_options,
            self.initial_outputs,
            self.tolerance,
            self.max_discipline_rows,
            self.status,
            self.status == "converged" and self.final is not None and self.final.feasible,
            tuple(self.history),
            self.final,
            tuple(self.pending),
            self._feasible.first,
            self._feasible.best,
            self.calls,
            self.rows,
            perf_counter() - self.started,
        )

    def record(
        self, x: FloatArray, y: FloatArray, *, mismatch: FloatArray | None = None, **metrics: Metric
    ) -> bool:
        """Check the supplied design and responses without repairing discrepancies."""
        p = self.problem
        design = as_vector(x, name="design", size=p.design_width)
        outputs = as_vector(y, name="outputs", size=p.output_width)
        copies = np.empty(0) if mismatch is None else np.asarray(mismatch, dtype=float).ravel()
        local_error = np.zeros(1)

        def verify(candidate: FloatArray) -> FloatArray:
            row = np.concatenate((design, candidate))[None, :]
            return np.concatenate(
                [self._call(p, d, row, local_error=local_error).ravel() for d in p.disciplines]
            )

        responses = verify(outputs)
        raw, scaled = _discrepancies(outputs[None, :], responses[None, :], self.scales)
        error = float(max(np.max(np.abs(scaled), initial=0.0), np.max(np.abs(copies), initial=0.0)))
        if not np.isfinite(copies).all():
            error = np.inf
        error = max(error, float(local_error[0]))
        response_check = None
        if error <= self.tolerance and not np.array_equal(
            outputs[self.coupled], responses[self.coupled]
        ):
            # A small incoming discrepancy can grow in a strongly coupled system.
            response_check = verify(responses)
            _, outgoing = _discrepancies(responses[None, :], response_check[None, :], self.scales)
            error = max(error, float(np.max(np.abs(outgoing))), float(local_error[0]))
        checked = self.all_terms(design, responses)
        feasible = bool(
            np.all((design >= self.lower) & (design <= self.upper))
            and error <= self.tolerance
            and checked.violation <= self.tolerance
        )
        number = 1 if self.final is None else self.final.number + 1
        self.final = CoordinationStep(
            number,
            design,
            outputs,
            responses,
            raw[0],
            copies,
            checked.cost,
            checked.inequalities,
            checked.equalities,
            error,
            checked.violation,
            feasible,
            sum(self.rows.values()),
            perf_counter() - self.started,
            tuple(self.pending),
            metrics,
            float(local_error[0]),
            response_check,
        )
        if feasible:
            self._feasible.add(
                FeasibleDesign(
                    design,
                    responses,
                    checked.cost,
                    number,
                    0,
                    self.final.discipline_rows,
                    error,
                    checked.violation,
                )
            )
        self.pending.clear()
        self.x, self.y = design.copy(), outputs.copy()
        controls = self.history_options
        if controls.retain_evaluations and controls.history_limit != 0:
            if (
                self.history
                and self.history[-1].number != 1
                and self.history[-1].number % controls.history_stride
            ):
                self.history.pop()
            self.history.append(self.final)
            if controls.history_limit is not None and len(self.history) > controls.history_limit:
                del self.history[0]
        return feasible

    def minimize(
        self,
        label: str,
        initial: FloatArray,
        lower: FloatArray,
        upper: FloatArray,
        evaluate: Callable[[FloatArray], Values],
        *,
        discipline: Discipline | None = None,
        scales: FloatArray | None = None,
        origin: FloatArray | None = None,
        method: str = "SLSQP",
        ftol: float = 1e-10,
        verify_failed: Callable[[FloatArray], Values] | None = None,
    ) -> FloatArray:
        """Minimize a deterministic subproblem, returning a checked endpoint.

        Point asks for objectives and constraints separately. Share exact rows
        within this solve so both requests see the same nested optimizations.
        """
        initial = np.asarray(initial, dtype=float).copy()
        n = len(initial)
        units = np.ones(n) if scales is None else as_vector(scales, name="scales", size=n)
        center = np.zeros(n) if origin is None else as_vector(origin, name="origin", size=n)
        if np.any(units <= 0):
            raise ValueError(f"{label} needs positive coordinate scales.")
        scaled = bool(np.any(units != 1) or np.any(center != 0))
        with np.errstate(over="ignore"):
            z0 = (initial - center) / units
            lo, hi = (lower - center) / units, (upper - center) / units
        if (
            not np.isfinite(z0).all()
            or np.any(np.isfinite(lower) & ~np.isfinite(lo))
            or np.any(np.isfinite(upper) & ~np.isfinite(hi))
            or np.any((lower != upper) & (lo == hi))
            or np.any((lower != initial) & (lo == z0))
            or np.any((upper != initial) & (hi == z0))
        ):
            raise ValueError(f"{label} cannot represent its start and bounds at these scales.")

        def physical(z: FloatArray) -> FloatArray:
            if not scaled:
                return z
            # Restore exact bounds and the cached start after floating-point division.
            x = center + units * z
            x = np.where(z == lo, lower, np.where(z == hi, upper, x))
            return np.where(z == z0, initial, x)

        cache: dict[bytes, Values] = {}

        def at(row: FloatArray) -> Values:
            key = row.tobytes()
            if key not in cache:
                v = evaluate(row.copy())
                if (
                    not np.isfinite(v.cost)
                    or not np.isfinite(v.inequalities).all()
                    or not np.isfinite(v.equalities).all()
                ):
                    raise ValueError(f"{label} supplied a nonfinite cost or constraint.")
                cache[key] = v
            return cache[key]

        def objective(batch: FloatArray) -> FloatArray:
            return np.array([at(row).cost for row in physical(batch)], dtype=float)

        def constraints(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
            values = [at(row) for row in physical(batch)]
            return np.stack([v.inequalities for v in values]), np.stack(
                [v.equalities for v in values]
            )

        start = perf_counter()
        first = at(initial)
        choice = None
        history = np.empty((0, 2 + len(initial)))
        if not initial.size:
            success = first.violation <= self.tolerance
            status = "fixed" if success else "infeasible"
            end = initial
            iterations = 0
        else:
            residuals = None
            if first.inequalities.size or first.equalities.size:
                residuals = point.NonlinearConstraints(
                    combined=constraints, tolerance=self.tolerance
                )
            problem = point.OptimizationProblem(
                objective=objective,
                initial_design=z0,
                bounds=point.Bounds(lo, hi),
                constraints=residuals,
            )
            choice = (
                self.options.system_solver
                if discipline is None
                else self.options.discipline_solvers.get(discipline.name)
            )
            if choice is None:
                controls = ScipyMinimizeOptions(
                    method=method,
                    scipy_options=(
                        {"maxiter": 500, "tol": 1e-8, "catol": self.tolerance}
                        if method == "COBYLA"
                        else {"maxiter": 300, "ftol": ftol}
                    ),
                    retain_backend_result=False,
                    history_limit=(
                        self.history_options.history_limit
                        if self.history_options.retain_evaluations
                        else 0
                    ),
                )
                choice = SubproblemSolver("scipy-minimize", controls)
            result = point.solve(problem, choice.solver, options=choice.options)
            if not isinstance(result, point.OptimizationResult):
                raise TypeError("Expected a scalar Point result.")
            success = result.success and result.feasible is True
            status = result.status.value
            end = physical(as_vector(result.point, name="subproblem endpoint", size=n))
            iterations = result.n_iterations
            limit = self.history_options.history_limit
            if result.history and self.history_options.retain_evaluations and limit != 0:
                retained = result.history if limit is None else result.history[-limit:]
                history = np.array(
                    [
                        (step.iteration, step.objective_value, *physical(step.point))
                        for step in retained
                    ],
                    dtype=float,
                )
        # An invalid driver endpoint must not trigger an out-of-domain model call.
        last = at(end) if np.all((lower <= end) & (end <= upper)) else None
        failed = not success or last is None or last.violation > self.tolerance
        # A cached endpoint can precede a stationarity probe. Restore the
        # submitted system design without accepting the failed solve.
        if (
            failed
            and last is not None
            and verify_failed is not None
            and end.tobytes() != next(reversed(cache))
        ):
            verify_failed(end.copy())
        endpoint: dict[str, Metric] = {}
        if last is not None:
            endpoint.update(
                objective_value=last.cost,
                inequalities=last.inequalities,
                equalities=last.equalities,
            )
        self._log(
            label,
            status,
            choice,
            initial=initial,
            point=end,
            scales=units,
            origin=center,
            iterations=float(iterations),
            history=history,
            evaluations=float(len(cache)),
            elapsed_seconds=perf_counter() - start,
            **endpoint,
        )
        if failed:
            self.stop("subproblem_failed")
        return end.copy()
