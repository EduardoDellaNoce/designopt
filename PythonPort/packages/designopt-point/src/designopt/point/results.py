"""Immutable result and iteration trace models.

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
    """Read-only iteration number required by history retention."""

    @property
    def iteration(self) -> int:
        """Return the completed iteration number."""
        ...


def _retain_history[T: _NumberedIteration](
    history: list[T], stride: int, limit: int | None = None
) -> None:
    """Retain the first, stride-aligned, and latest appended iteration records.

    Parameters
    ----------
    history : list
        Mutable retained history after appending its newest record.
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
    """Normalized solver termination states."""

    CONVERGED = "converged"
    OPTIMAL = "optimal"
    OBJECTIVE_THRESHOLD = "objective_threshold"
    MAX_ITERATIONS = "max_iterations"
    MAX_EVALUATIONS = "max_evaluations"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    NUMERICAL_ERROR = "numerical_error"
    NO_FEASIBLE_STEP = "no_feasible_step"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationCounts(ImmutableArrayRecord):
    """Counts of evaluations performed by a solver.

    Attributes
    ----------
    objective : int
        Number of design rows passed to the objective callback, including probes.
    constraints : int
        Number of design rows passed to constraint callbacks. Separate inequality
        and equality callbacks count separately; linear coefficient arithmetic is excluded
        in solvers using callback accounting.
    gradient : int | None
        Analytic callback calls or backend-reported gradient evaluations,
        including numerical gradients. None means unavailable; zero means no work.
    hessian : int | None
        Analytic callback calls or backend-reported Hessian evaluations.
        None means unavailable; zero means no work.
    subproblems : int
        Number of solver subproblems reported by the method.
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
        Stored constraints.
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

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    search_type : str
        Search type recorded for this iteration.
    step_size : float
        Accepted multiplier of ``search_direction`` in the design update.
    point : FloatArray
        Selected design point.
    objective : float | None
        Objective callback or evaluated objective data.
    working_interval : tuple[float, float]
        Working interval recorded for this iteration.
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

    Attributes
    ----------
    step_size : float
        Accepted multiplier of the supplied search direction.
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
        """Last evaluated rejected trial when no step was accepted."""
        if not self.converged and self.iterations and self.iterations[-1].iteration > 0:
            return self.iterations[-1]
        return None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class IterationRecord(ImmutableArrayRecord):
    """Common point-and-objective trace record.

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
    """Uniform early-stop callback invoked after an iteration is retained."""

    def __call__(self, iteration: IterationRecord, /) -> bool:
        """Return true to stop with the triggering iteration in the result trace."""

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientIteration(IterationRecord):
    """One transition from ``starting_point`` to the accepted ``point``.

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

    Attributes
    ----------
    constraints : ConstraintValues
        Actual nonlinear residuals at the accepted endpoint best_point.
    """

    constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OptimizationResult(ImmutableArrayRecord):
    """Base result shared by every optimizer and generic plotter.

    Attributes
    ----------
    problem : OptimizationProblem
        Stored problem.
    point : FloatArray
        Final selected design, shape (n_variables,).
    objective_value : float
        Scalar value at ``point``. Methods using ObjectiveEvaluator may include
        scalarization and constraint terms; consult the method's evaluation policy.
    status : OptimizationStatus
        Termination status reported by the algorithm.
    success : bool
        Whether the algorithm satisfied its success criterion.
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
        Stored objective log.
    constraint_log : object | None
        Stored constraint log.
    feasibility_result : OptimizationResult | None
        Stored feasibility result.
    feasibility_options : object | None
        Effective scoped preparation policy retained when feasible-start recovery ran.
    feasible : bool | None
        Final bound and configured constraint feasibility when verified by the
        callback-accounted route; None means the route did not certify it.
    merit_function : Callable | None
        Saved sample-major evaluation policy for subsequent landscape plots.
        These later evaluations are outside the completed optimization counts.
    evaluation_options : object | None
        Saved scalarization/penalty policy used by merit_function.
    backend_result : object | None
        Native backend output retained by adapters, including available
        multipliers, derivatives or populations. Its fields remain backend-specific.
    """

    problem: OptimizationProblem
    point: FloatArray
    objective_value: float
    status: OptimizationStatus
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

    @property
    def converged(self) -> bool:
        """Whether termination established the method's convergence criterion."""
        return self.status in (OptimizationStatus.CONVERGED, OptimizationStatus.OPTIMAL)

    @property
    def budget_exhausted(self) -> bool:
        """Whether termination reached an iteration or evaluation budget."""
        return self.status in (
            OptimizationStatus.MAX_ITERATIONS,
            OptimizationStatus.MAX_EVALUATIONS,
        )

    @property
    def point_history(self) -> FloatArray:
        """Initial point followed by the best point from each iteration.

        Returns
        -------
        ndarray of shape (len(history) + 1, n_dimensions)
            Initial design followed by each iteration's recorded best design.

        """

        values = [np.asarray(self.initial_point, dtype=np.float64).reshape(-1)]
        values.extend(np.asarray(item.point, dtype=np.float64).reshape(-1) for item in self.history)
        return np.vstack(values)

    @property
    def objective_history(self) -> FloatArray:
        """Initial objective followed by the best value from each iteration.

        Returns
        -------
        ndarray of shape (len(history) + 1,)
            Initial objective followed by each iteration's best objective.

        """

        return np.asarray(
            [self.initial_objective_value, *(item.objective_value for item in self.history)]
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientOptimizationResult(OptimizationResult):
    """Result from a first- or second-order local optimizer."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SequentialOptimizationResult(OptimizationResult):
    """Result of a search phase followed by a local-refinement phase.

    Attributes
    ----------
    search_result : OptimizationResult
        Stored search result.
    refinement_result : OptimizationResult
        Stored refinement result.
    """

    search_result: OptimizationResult
    refinement_result: OptimizationResult


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationOptimizationResult(OptimizationResult):
    """Result from an optimizer that evolves a population.

    Attributes
    ----------
    initial_population : FloatArray
        Stored initial population.
    initial_population_objectives : FloatArray
        Stored initial population objectives.
    final_population : FloatArray
        Stored final population.
    final_population_objectives : FloatArray
        Stored final population objectives.
    """

    initial_population: FloatArray
    initial_population_objectives: FloatArray
    final_population: FloatArray
    final_population_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstrainedOptimizationResult(OptimizationResult):
    """Result with final nonlinear-constraint information.

    Attributes
    ----------
    final_constraints : ConstraintValues
        Stored final constraints.
    """

    final_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearProgrammingResult(OptimizationResult):
    """Dense simplex result with slacks and phase summaries.

    Attributes
    ----------
    slack_values : FloatArray
        Stored slack values.
    phase_one_status : OptimizationStatus | None
        Stored phase one status.
    phase_two_status : OptimizationStatus | None
        Stored phase two status.
    """

    slack_values: FloatArray
    phase_one_status: OptimizationStatus | None = None
    phase_two_status: OptimizationStatus | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ParetoIteration(ImmutableArrayRecord):
    """One multiobjective population and its current nondominated archive.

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
    """Early-stop callback for a retained Pareto-search generation."""

    def __call__(self, iteration: ParetoIteration, /) -> bool:
        """Return true to stop after retaining the supplied generation."""

        ...


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiobjectiveOptimizationResult(ImmutableArrayRecord):
    """Nondominated feasible archive returned by a multiobjective solver.

    Attributes
    ----------
    problem : OptimizationProblem
        Stored problem.
    pareto_designs : FloatArray
        Stored pareto designs.
    pareto_objectives : FloatArray
        Stored pareto objectives.
    status : OptimizationStatus
        Termination status reported by the algorithm.
    success : bool
        Whether the algorithm satisfied its success criterion.
    message : str
        Human-readable termination explanation.
    n_iterations : int
        Stored n iterations.
    counts : EvaluationCounts
        Objective and constraint evaluation counters.
    final_population : FloatArray
        Stored final population.
    final_population_objectives : FloatArray
        Stored final population objectives.
    final_population_constraints : ConstraintValues
        Stored final population constraints.
    initial_feasible_design : FloatArray
        Stored initial feasible design.
    history : tuple[ParetoIteration, ...]
        Ordered iteration or evaluation records.
    objective_log : object | None
        Stored objective log.
    constraint_log : object | None
        Stored constraint log.
    constraint_violation_feasible : float | None
        Stored constraint violation feasible.
    feasibility_result : OptimizationResult | None
        Stored feasibility result.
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
        """Whether evolutionary archive convergence was established."""
        return self.status is OptimizationStatus.CONVERGED

    @property
    def feasible(self) -> bool:
        """Whether a nonempty archive of feasible designs was returned."""
        return bool(self.pareto_designs.shape[0])
