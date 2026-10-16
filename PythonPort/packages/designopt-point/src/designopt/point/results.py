"""Store solver outputs, callback counts, and iteration records in read-only result objects.

Retain method-specific design transitions and termination evidence for later inspection.
Separate completed work from retained history so discarding records does not change reported work.

Read-only records prevent field reassignment and retain independent numerical array copies.
These copies preserve recorded results when callers later change their input arrays. The protected
fields and numerical copies are immutable snapshots. Supported nested containers are copied
recursively; unsupported objects can remain shared.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.problem import (
    BoolArray,
    ConstraintValues,
    FloatArray,
    OptimizationProblem,
)


class _NumberedIteration(Protocol):
    """Read-only iteration number required by history retention.

    Expose an iteration number for retention decisions.
    The history filter needs this value without depending on a concrete record class. Requiring
    the named property instead of class inheritance is structural typing, expressed by a Protocol.
    """

    @property
    def iteration(self) -> int:
        """Return the completed iteration number.

        Return the completed iteration identifier.
        Sparse history uses the identifier to distinguish retained records from skipped work.
        """
        ...


def _retain_history[T: _NumberedIteration](
    history: list[T], stride: int, limit: int | None = None
) -> None:
    """Retain the first, stride-aligned, and latest appended iteration records.

    Keep the first, stride-aligned, and newest record before applying the optional latest-record
    cap.
    Completed iteration counts remain with the caller, so thinning history does not erase work.

    Parameters
    ----------
    history : list
        Modifiable retained history after appending its newest record.
    stride : int
        Validated positive iteration spacing. The first and latest records
        are retained regardless of this spacing before applying the optional cap.
    limit : int | None
        Optional nonnegative cap retaining the latest selected records. Zero
        clears retained history; callers separately track completed work.
    """
    if len(history) > 1 and history[-2].iteration != 1 and history[-2].iteration % stride:
        del history[-2]
    if limit is not None and len(history) > limit:
        del history[: len(history) - limit]


class OptimizationStatus(StrEnum):
    """Normalized solver termination states and the returned-design selection state.

    Name convergence, budget, infeasibility, unboundedness, numerical, and requested-stop outcomes.
    A stopping condition and a convergence certificate are distinct result states.
    BEST_FEASIBLE_SELECTED states that best-feasible selection returned an earlier design instead
    of the final solver design. That earlier design is not a convergence certificate.
    The result field ``solver_status`` then keeps the termination of the solver run.
    """

    CONVERGED = "converged"
    OPTIMAL = "optimal"
    OBJECTIVE_THRESHOLD = "objective_threshold"
    MAX_ITERATIONS = "max_iterations"
    MAX_EVALUATIONS = "max_evaluations"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    NUMERICAL_ERROR = "numerical_error"
    NO_FEASIBLE_STEP = "no_feasible_step"
    NO_REPRESENTABLE_PROGRESS = "no_representable_progress"
    STOPPED = "stopped"
    BEST_FEASIBLE_SELECTED = "best_feasible_selected"


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationCounts(ImmutableArrayRecord):
    """Counts of evaluations performed by a solver.

    Report callback row counts, batch counts, derivative work, and subproblem counts.
    Separate units let callers distinguish batched model work from solver derivative estimates.

    Attributes
    ----------
    objective : int
        Number of design rows passed to the objective callback, including probes.
    constraints : int
        Number of design rows passed to constraint callbacks. Separate inequality
        and equality callbacks count separately; linear coefficient arithmetic is excluded
        in solvers using callback accounting.
    gradient : int | None
        Analytic callback calls or solver-reported gradient evaluations,
        including numerical gradients. None means unavailable; zero means no work.
    hessian : int | None
        Analytic callback calls or solver-reported Hessian evaluations.
        None means unavailable; zero means no work.
    subproblems : int
        Number of solver subproblems reported by the method.
    objective_batches, constraint_batches : int | None
            Actual callback invocations for each callback kind, or None when the solver does not
            provide
        this evidence.
    """

    objective: int = 0
    constraints: int = 0
    gradient: int | None = 0
    hessian: int | None = 0
    subproblems: int = 0
    objective_batches: int | None = None
    constraint_batches: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ObjectiveEvaluation(ImmutableArrayRecord):
    """Detailed evaluation information for a single point.

    Retain raw objective columns, the scalarized base objective, constraints, and merit
    contributions for one design.
    The decomposition explains why the final scalar can differ from the raw objective.

    Attributes
    ----------
    point : FloatArray
        Selected design point.
    base_objectives : FloatArray
        Raw objective callback values before scalarization, shape (n_objectives,).
    unconstrained_objective : float
        Scalarized base objective before constraint penalties, barriers, and multiplier terms.
    objective : float
        Final scalar after scalarization and configured constraint terms.
    constraints : ConstraintValues | None
        Evaluated residual matrices for this design, or None when not retained.
    inequality_penalty : float
        Sum of inequality penalty values before penalty-factor scaling.
    equality_penalty : float
        Sum of equality penalty values before penalty-factor scaling.
    barrier : float
        Sum of barrier terms before penalty-factor scaling.
    """

    point: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: float
    objective: float
    constraints: ConstraintValues | None = None
    inequality_penalty: float = 0.0
    equality_penalty: float = 0.0
    barrier: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LineSearchIteration(ImmutableArrayRecord):
    """One objective evaluation made by a line search.

    Record one evaluated line point, its trial multiplier, objective value, and working interval.
    A trial record can be rejected, so its multiplier is not necessarily the accepted final step.

    Attributes
    ----------
    iteration : int
        Evaluation identifier within the line search.
    search_type : str
        Search phase that produced this evaluation.
    step_size : float
        Trial scalar multiplier used to form this evaluated line point.
    point : FloatArray
        Selected design point.
    objective : float | None
        Evaluated scalar at the trial point, or None when that value is unavailable.
    working_interval : tuple[float, float]
        Current scalar step interval during this evaluation.
    """

    iteration: int
    search_type: str
    step_size: float
    point: FloatArray
    objective: float | None
    working_interval: tuple[float, float]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LineSearchResult(ImmutableArrayRecord):
    """Accepted line-search step and its complete evaluation trace.

    Store the accepted scalar step, ordered evaluations, and line-search completion flag.
    A failed backtracking search accepts zero for the design update, so the design does not move.
    This no-motion fallback does not mean that a trial satisfied the search criterion.
    The trace preserves rejected trials even when no trial satisfies that criterion.

    Attributes
    ----------
    step_size : float
        Multiplier selected for the design update, including accepted zero on failed backtracking.
        Use converged to distinguish criterion satisfaction from the no-motion fallback.
    iterations : tuple[LineSearchIteration, ...]
        Ordered line-search evaluation records, including bracketing and refinement.
    converged : bool
        Whether the line search met its own termination criterion.
    """

    step_size: float
    iterations: tuple[LineSearchIteration, ...]
    converged: bool

    @property
    def last_rejected_trial(self) -> LineSearchIteration | None:
        """Last noninitial trial when the search criterion was not satisfied.

        Return the final noninitial trial when the search did not converge, or None otherwise.
        Failed backtracking returns an accepted step of zero, which preserves the starting design.
        This property keeps the rejected trial separate from that no-motion fallback.
        """
        if not self.converged and self.iterations and self.iterations[-1].iteration > 0:
            return self.iterations[-1]
        return None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class IterationRecord(ImmutableArrayRecord):
    """Common point-and-objective trace record.

    Store the completed iteration identifier, selected design, scalar value, and optional evaluation
    decomposition.
    The method defines selection timing, so interpret the design with its method-specific transition
    record.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    point : FloatArray
        Recorded design, shape (n_variables,). Gradient methods store the accepted
        endpoint; population methods store their selected best candidate.
    objective_value : float
        Scalar value corresponding to ``point`` under the method's evaluation policy.
    evaluation : ObjectiveEvaluation | None
        Objective decomposition at ``point``, when supplied by the method.
    """

    iteration: int
    point: FloatArray
    objective_value: float
    evaluation: ObjectiveEvaluation | None = None


class StopCallback(Protocol):
    """Early-stop callback for the current completed iteration.

    Receive each current iteration record and return a stop decision.
    Callbacks can observe work discarded by sparse or zero-length retained history.
    """

    def __call__(self, iteration: IterationRecord, /) -> bool:
        """Request termination at the current completed iteration.

        Return True to request termination at the supplied iteration.
        The solver records the triggering work according to its history retention settings.
        """

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientIteration(IterationRecord):
    """One transition from ``starting_point`` to the accepted ``point``.

    Store the pre-step design and derivative information together with the accepted endpoint.
    Separating these states makes a retained transition interpretable without intermediate history.

    The gradient, direction, and method-specific curvature information belong
    to the start of the step. ``point``, ``objective_value``, and ``evaluation``
    describe the accepted endpoint. Retaining ``starting_point`` makes each record
    interpretable even when intermediate iterations are omitted.

    Attributes
    ----------
    gradient : FloatArray
        Gradient of the evaluator scalar at ``starting_point``, shape (n_variables,).
    search_direction : FloatArray
        Direction after bound projection and optional normalization, shape (n_variables,).
    step_size : float
        Accepted multiplier of ``search_direction`` in the design update.
    line_search : LineSearchResult | None
        Search evaluations along the direction starting at ``starting_point``.
    starting_point : FloatArray
        Design before the step, shape (n_variables,). Required so every retained
        record describes a complete transition even when history is sparse.
    """

    starting_point: FloatArray
    gradient: FloatArray
    search_direction: FloatArray
    step_size: float
    line_search: LineSearchResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationIteration(IterationRecord):
    """Common trace record for a population optimizer.

    Store the starting population, updated population, and aligned objective values.
    The pre-update state explains the operators that produced the selected population.

    Attributes
    ----------
    starting_population : FloatArray | None
        Population before this update, independent of history stride.
    population : FloatArray
        Population after selection or movement, shape (n_population, n_variables).
    population_objectives : FloatArray
        Evaluator scalar values aligned with the recorded population.
    """

    starting_population: FloatArray | None = None
    population: FloatArray
    population_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedIteration(IterationRecord):
    """Common constrained-optimizer trace record.

    Retain actual constraint residuals at the accepted design.
    Constraint evidence supplements the objective trace when judging feasibility.

    Attributes
    ----------
    constraints : ConstraintValues
        Actual nonlinear residuals at the accepted endpoint ``point``.
    """

    constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OptimizationResult(ImmutableArrayRecord):
    """Base result shared by every optimizer and generic plotter.

    Retain the selected design, objective, termination evidence, completed work counts, and optional
    histories.
    A returned candidate does not establish global optimality; success follows the selected method
    stopping rules.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem used by the solve, including callbacks, bounds, and constraint metadata.
    point : FloatArray
        Final selected design, shape (n_variables,).
    objective_value : float
        Scalar value at ``point``. Methods using ObjectiveEvaluator may include
        scalarization and constraint terms; consult the method's evaluation policy.
    status : OptimizationStatus
        State of the returned design: the termination status of the algorithm, or
        BEST_FEASIBLE_SELECTED when best-feasible selection returned an earlier design.
    solver_status : OptimizationStatus | None
        Termination status of the solver run, after the final feasibility check. It equals
        ``status`` unless best-feasible selection returned an earlier design. Construction fills
        an omitted value with ``status``, so a constructed result never holds None.
    success : bool
        Whether the algorithm satisfied its success criterion. A selected earlier design has
        success False.
    message : str
        Human-readable termination explanation.
    n_iterations : int
        Completed algorithm iterations; may exceed the number of retained records.
    counts : EvaluationCounts
        Objective and constraint evaluation counters.
    initial_point : FloatArray
        Starting design or selected initial population member, shape (n_variables,).
    initial_objective_value : float
        Scalar value at ``initial_point`` under the method's evaluation policy.
    history : tuple[IterationRecord, ...]
        Ordered iteration or evaluation records.
    objective_log : object | None
        Optional exact objective call history retained by a wrapper.
    constraint_log : object | None
        Optional exact constraint call history retained by a wrapper.
    feasibility_result : OptimizationResult | None
        Optional auxiliary violation-minimization result with its termination evidence.
        Its problem uses violation as the objective; its feasible flag does not certify original
        residuals.
    feasibility_options : object | None
        Effective scoped preparation policy retained when feasible-start recovery ran.
    feasible : bool | None
        Final bound and configured constraint feasibility when verified by the
        callback-accounted route; None means the route did not certify it.
    merit_function : Callable | None
        Saved evaluation policy with one sample per row for subsequent landscape plots.
        These later evaluations are outside the completed optimization counts.
    evaluation_options : object | None
        Saved scalarization/penalty policy used by merit_function.
    backend_result : object | None
        Underlying solver output retained by adapters, including available
        multipliers, derivatives or populations. Its fields remain solver-specific.
    """

    problem: OptimizationProblem
    point: FloatArray
    objective_value: float
    status: OptimizationStatus
    solver_status: OptimizationStatus | None = None
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    initial_point: FloatArray
    initial_objective_value: float
    history: tuple[IterationRecord, ...] = field(default_factory=tuple)
    objective_log: object | None = None
    constraint_log: object | None = None
    feasibility_result: OptimizationResult | None = None
    feasibility_options: object | None = None
    feasible: bool | None = None
    merit_function: Callable[[object], FloatArray] | None = None
    evaluation_options: object | None = None
    backend_result: object | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Fill an omitted solver status with status, then freeze the record fields.

        Without best-feasible selection the returned design is the solver design, so the two
        statuses agree. A policy that replaces the design passes both statuses explicitly.
        """
        if self.solver_status is None:
            object.__setattr__(self, "solver_status", self.status)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def converged(self) -> bool:
        """Whether termination established the method's convergence criterion.

        Return True for CONVERGED or OPTIMAL termination states.
        Budget and requested-stop states do not establish this convergence property.
        """
        return self.status in (OptimizationStatus.CONVERGED, OptimizationStatus.OPTIMAL)

    @property
    def budget_exhausted(self) -> bool:
        """Whether termination reached an iteration or evaluation budget.

        Return True when termination reached an iteration or callback evaluation cap.
        Budget termination remains separate from mathematical convergence.
        """
        return self.status in (
            OptimizationStatus.MAX_ITERATIONS,
            OptimizationStatus.MAX_EVALUATIONS,
        )

    @property
    def point_history(self) -> FloatArray:
        """Initial point followed by each retained iteration point.

        Stack the initial design with each retained iteration design in record order.
        Sparse retention can omit intermediate movement even when completed work counts remain
        larger.

        Returns
        -------
        ndarray of shape (len(history) + 1, n_dimensions)
            Initial design followed by each retained record's selected design.
        """

        values = [np.asarray(self.initial_point, dtype=np.float64).reshape(-1)]
        values.extend(np.asarray(item.point, dtype=np.float64).reshape(-1) for item in self.history)
        return np.vstack(values)

    @property
    def objective_history(self) -> FloatArray:
        """Initial objective followed by each retained iteration value.

        Return the initial scalar objective followed by retained iteration objective values.
        Each value uses the method evaluation policy for its corresponding recorded design.

        Returns
        -------
        ndarray of shape (len(history) + 1,)
            Initial objective followed by each retained record's scalar value.
        """

        return np.asarray(
            [self.initial_objective_value, *(item.objective_value for item in self.history)]
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientOptimizationResult(OptimizationResult):
    """Result from a first- or second-order local optimizer.

    Use the common result fields for a local method that computes first or second derivatives.
    Its gradient transition history explains movements from pre-step designs to accepted endpoints.
    """


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SequentialOptimizationResult(OptimizationResult):
    """Result of a search phase followed by a local-refinement phase.

    Retain both the search and refinement results alongside the combined top-level result.
    Separate phase results preserve each phase termination and work evidence.

    Attributes
    ----------
    search_result : OptimizationResult
        Complete result from the first search phase.
    refinement_result : OptimizationResult
        Complete result from the following local refinement phase.
    """

    search_result: OptimizationResult
    refinement_result: OptimizationResult


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationOptimizationResult(OptimizationResult):
    """Result from an optimizer that evolves a population.

    Retain initial and final populations with their objective values.
    Population rows describe several candidates, while the common point field selects one
    incumbent (best candidate so far).

    Attributes
    ----------
    initial_population : FloatArray
        Candidate design rows before population updates.
    initial_population_objectives : FloatArray
        Objective values aligned with the initial population rows.
    final_population : FloatArray
        Candidate design rows after the last population update.
    final_population_objectives : FloatArray
        Objective values aligned with the final population rows.
    """

    initial_population: FloatArray
    initial_population_objectives: FloatArray
    final_population: FloatArray
    final_population_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedOptimizationResult(OptimizationResult):
    """Result with final nonlinear-constraint information.

    Add final constraint residuals to the common scalar solver result.
    These residuals let callers inspect the final design feasibility directly.

    Attributes
    ----------
    final_constraints : ConstraintValues
        Constraint residuals at the final selected design.
    """

    final_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearProgrammingResult(OptimizationResult):
    """Dense simplex result with slacks and phase summaries.

    Add slack values and optional simplex phase statuses to the common solver result.
    External linear program adapters can use the same record without supplying a simplex pivot
    trace.

    A slack value measures the remaining allowance in an inequality.
    Phase I seeks a feasible basis; Phase II minimizes the original linear objective.

    Attributes
    ----------
    slack_values : FloatArray
        Slack values associated with the linear program result.
    phase_one_status : OptimizationStatus | None
        Termination status of the initial simplex feasibility phase, or None when unavailable.
    phase_two_status : OptimizationStatus | None
        Termination status of the objective optimization phase, or None when unavailable.
    """

    slack_values: FloatArray
    phase_one_status: OptimizationStatus | None = None
    phase_two_status: OptimizationStatus | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParetoIteration(ImmutableArrayRecord):
    """One multiobjective population and its current nondominated archive.

    Retain the updated population, violation values, and feasible nondominated archive for one
    generation.
    A design is nondominated when no competitor is no worse in every minimized objective
    and strictly better in at least one objective. Equal values in other objectives do not prevent
    dominance.

    The archive stores feasible tradeoffs found so far.
    Environmental selection means choosing survivors from the combined parent and offspring
    populations.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    population : FloatArray
        Designs after environmental selection, shape (n_population, n_variables).
    population_objectives : FloatArray
        Raw minimized objective columns for the selected population.
    population_violations : FloatArray
        Constraint-violation measure for each selected individual.
    nondominated : BoolArray
        Mask of feasible nondominated members of the selected population.
    pareto_designs : FloatArray
        Feasible nondominated archive after incorporating this generation.
    pareto_objectives : FloatArray
        Objective matrix aligned with pareto_designs, shape (n_archive, n_objectives).
    """

    iteration: int
    population: FloatArray
    population_objectives: FloatArray
    population_violations: FloatArray
    nondominated: BoolArray
    pareto_designs: FloatArray
    pareto_objectives: FloatArray


class ParetoStopCallback(Protocol):
    """Early-stop callback for the current Pareto search generation.

    Receive each current Pareto generation and return a stop decision.
    Generation records provide the archive and population state needed for a custom stopping rule.
    """

    def __call__(self, iteration: ParetoIteration, /) -> bool:
        """Request termination after the current generation.

        Return True to request termination after the supplied generation.
        History retention controls whether that generation remains stored, not whether the callback
        receives it.
        """

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiobjectiveOptimizationResult(ImmutableArrayRecord):
    """Nondominated feasible archive returned by a multiobjective solver.

    Return a feasible nondominated archive with final population and termination evidence.
    Multiple objective tradeoffs do not define one universally best design, so the archive remains
    explicit.

    The archive is a stored set of feasible tradeoffs.
    Nondominated means no competing design is no worse everywhere and strictly better in at
    least one objective.

    Attributes
    ----------
    problem : OptimizationProblem
        Problem used by the solve, including callbacks, bounds, and constraint metadata.
    pareto_designs : FloatArray
        Feasible nondominated design rows in the returned archive.
    pareto_objectives : FloatArray
        Objective columns aligned with the Pareto archive design rows.
    status : OptimizationStatus
        Termination status reported by the algorithm.
    success : bool
        Whether the algorithm satisfied its success criterion.
    message : str
        Human-readable termination explanation.
    n_iterations : int
        Actual completed iteration count, including work omitted from retained history.
    counts : EvaluationCounts
        Objective and constraint evaluation counters.
    final_population : FloatArray
        Candidate design rows after the last population update.
    final_population_objectives : FloatArray
        Objective values aligned with the final population rows.
    final_population_constraints : ConstraintValues
        Constraint residuals aligned with the final population rows.
    initial_feasible_design : FloatArray
            Starting candidate after optional feasibility preparation; inspect retained feasibility
        evidence before certification.
    history : tuple[ParetoIteration, ...]
        Ordered iteration or evaluation records.
    objective_log : object | None
        Optional exact objective call history retained by a wrapper.
    constraint_log : object | None
        Optional exact constraint call history retained by a wrapper.
    constraint_violation_feasible : float | None
        Optional violation objective value from initial feasibility preparation.
    feasibility_result : OptimizationResult | None
        Optional auxiliary violation-minimization result with its termination evidence.
        Its problem uses violation as the objective; its feasible flag does not certify original
        residuals.
    """

    problem: OptimizationProblem
    pareto_designs: FloatArray
    pareto_objectives: FloatArray
    status: OptimizationStatus
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    final_population: FloatArray
    final_population_objectives: FloatArray
    final_population_constraints: ConstraintValues
    initial_feasible_design: FloatArray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    history: tuple[ParetoIteration, ...] = field(default_factory=tuple)
    objective_log: object | None = None
    constraint_log: object | None = None
    constraint_violation_feasible: float | None = None
    feasibility_result: OptimizationResult | None = None
    feasibility_options: object | None = None

    @property
    def converged(self) -> bool:
        """Whether evolutionary archive convergence was established.

        Return True only for CONVERGED termination.
        An archive can contain useful feasible designs after a budget stop without archive
        convergence.
        """
        return self.status is OptimizationStatus.CONVERGED

    @property
    def feasible(self) -> bool:
        """Whether a nonempty archive of feasible designs was returned.

        Return True when the result contains at least one feasible archive design.
        An empty archive provides no feasible returned candidate.
        """
        return bool(self.pareto_designs.shape[0])
