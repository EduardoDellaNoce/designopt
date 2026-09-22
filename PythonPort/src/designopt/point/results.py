"""Immutable result and iteration trace models.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.problem import (
    BoolArray,
    ConstraintValues,
    FloatArray,
    IntArray,
    OptimizationProblem,
)


def _retain_history[T: IterationRecord | ParetoIteration](history: list[T], stride: int) -> None:
    """Retain the first, stride-aligned, and latest appended iteration records.

    Parameters
    ----------
    history : list
        Mutable retained history after appending its newest record.
    stride : int
        Validated positive iteration spacing. The first and latest records
        are retained regardless of this spacing.
    """
    if len(history) > 1 and history[-2].iteration != 1 and history[-2].iteration % stride:
        del history[-2]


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


@dataclass(frozen=True, slots=True)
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
    gradient : int
        Stored gradient.
    hessian : int
        Stored hessian.
    subproblems : int
        Stored subproblems.
    """

    objective: int = 0
    constraints: int = 0
    gradient: int = 0
    hessian: int = 0
    subproblems: int = 0
    objective_batches: int | None = None
    constraint_batches: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectiveEvaluation(ImmutableArrayRecord):
    """Detailed evaluation information for a single point.

    Attributes
    ----------
    point : FloatArray
        Selected design point.
    base_objectives : FloatArray
        Stored base objectives.
    unconstrained_objective : float
        Stored unconstrained objective.
    objective : float
        Objective callback or evaluated objective data.
    constraints : ConstraintValues | None
        Stored constraints.
    inequality_penalty : float
        Stored inequality penalty.
    equality_penalty : float
        Stored equality penalty.
    barrier : float
        Stored barrier.
    """

    point: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: float
    objective: float
    constraints: ConstraintValues | None = None
    inequality_penalty: float = 0.0
    equality_penalty: float = 0.0
    barrier: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class LineSearchIteration(ImmutableArrayRecord):
    """One objective evaluation made by a line search.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    search_type : str
        Search type recorded for this iteration.
    step_size : float
        Step size recorded for this iteration.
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


@dataclass(frozen=True, slots=True, kw_only=True)
class LineSearchResult(ImmutableArrayRecord):
    """Accepted line-search step and its complete evaluation trace.

    Attributes
    ----------
    step_size : float
        Stored step size.
    iterations : tuple[LineSearchIteration, ...]
        Stored iterations.
    converged : bool
        Stored converged.
    """

    step_size: float
    iterations: tuple[LineSearchIteration, ...]
    converged: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class IterationRecord(ImmutableArrayRecord):
    """Common point-and-objective trace record.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    best_x : FloatArray
        Best x recorded for this iteration.
    best_fun : float
        Best fun recorded for this iteration.
    evaluation : ObjectiveEvaluation | None
        Evaluation recorded for this iteration.
    """

    iteration: int
    best_x: FloatArray
    best_fun: float
    evaluation: ObjectiveEvaluation | None = None


class StopCallback(Protocol):
    """Uniform early-stop callback invoked after an iteration is retained."""

    def __call__(self, iteration: IterationRecord, /) -> bool:
        """Return true to stop with the triggering iteration in the result trace."""

        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternSearchIteration(IterationRecord):
    """One bounded coordinate-poll iteration.

    Attributes
    ----------
    mesh_size : float
        Mesh size recorded for this iteration.
    poll_points : FloatArray
        Poll points recorded for this iteration.
    poll_objectives : FloatArray
        Poll objectives recorded for this iteration.
    poll_violations : FloatArray
        Poll violations recorded for this iteration.
    accepted : BoolArray
        Accepted recorded for this iteration.
    """

    mesh_size: float
    poll_points: FloatArray
    poll_objectives: FloatArray
    poll_violations: FloatArray
    accepted: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ParetoIteration(ImmutableArrayRecord):
    """One multiobjective population and its current nondominated archive.

    Attributes
    ----------
    iteration : int
        Iteration recorded for this iteration.
    population : FloatArray
        Population recorded for this iteration.
    population_objectives : FloatArray
        Population objectives recorded for this iteration.
    population_violations : FloatArray
        Population violations recorded for this iteration.
    nondominated : BoolArray
        Nondominated recorded for this iteration.
    pareto_designs : FloatArray
        Pareto designs recorded for this iteration.
    pareto_objectives : FloatArray
        Pareto objectives recorded for this iteration.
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


@dataclass(frozen=True, slots=True, kw_only=True)
class GradientIteration(IterationRecord):
    """Iteration produced by a gradient-based solver.

    Attributes
    ----------
    gradient : FloatArray
        Gradient recorded for this iteration.
    search_direction : FloatArray
        Search direction recorded for this iteration.
    step_size : float
        Step size recorded for this iteration.
    line_search : LineSearchResult | None
        Line search recorded for this iteration.
    """

    gradient: FloatArray
    search_direction: FloatArray
    step_size: float
    line_search: LineSearchResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ConjugateGradientIteration(GradientIteration):
    """Gradient iteration with a conjugacy coefficient.

    Attributes
    ----------
    beta : float
        Beta recorded for this iteration.
    """

    beta: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class NewtonIteration(GradientIteration):
    """Gradient iteration carrying a Hessian matrix.

    Attributes
    ----------
    hessian : FloatArray
        Hessian recorded for this iteration.
    used_gradient_fallback : bool
        Used gradient fallback recorded for this iteration.
    """

    hessian: FloatArray
    used_gradient_fallback: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class QuasiNewtonIteration(GradientIteration):
    """Gradient iteration carrying an inverse-Hessian approximation.

    Attributes
    ----------
    inverse_hessian : FloatArray
        Inverse hessian recorded for this iteration.
    """

    inverse_hessian: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationIteration(IterationRecord):
    """Common trace record for a population optimizer.

    Attributes
    ----------
    population : FloatArray
        Population recorded for this iteration.
    population_objectives : FloatArray
        Population objectives recorded for this iteration.
    """

    population: FloatArray
    population_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneticIteration(PopulationIteration):
    """Genetic algorithm operators and decisions for one generation.

    Attributes
    ----------
    fitness : FloatArray
        Fitness recorded for this iteration.
    parent_indices : IntArray
        Parent indices recorded for this iteration.
    crossover_factors : FloatArray
        Crossover factors recorded for this iteration.
    crossover_is_offspring : BoolArray
        Crossover is offspring recorded for this iteration.
    offspring : FloatArray
        Offspring recorded for this iteration.
    mutation_factors : FloatArray
        Mutation factors recorded for this iteration.
    mutation_is_mutated : BoolArray
        Mutation is mutated recorded for this iteration.
    mutated : FloatArray
        Mutated recorded for this iteration.
    survivor_is_new : BoolArray
        Survivor is new recorded for this iteration.
    population_age : IntArray
        Population age recorded for this iteration.
    """

    fitness: FloatArray
    parent_indices: IntArray
    crossover_factors: FloatArray
    crossover_is_offspring: BoolArray
    offspring: FloatArray
    mutation_factors: FloatArray
    mutation_is_mutated: BoolArray
    mutated: FloatArray
    survivor_is_new: BoolArray
    population_age: IntArray


@dataclass(frozen=True, slots=True, kw_only=True)
class DifferentialEvolutionIteration(PopulationIteration):
    """Differential-evolution mutation and selection trace.

    Attributes
    ----------
    donor_indices : IntArray
        Donor indices recorded for this iteration.
    donor_vectors : FloatArray
        Donor vectors recorded for this iteration.
    trial_vectors : FloatArray
        Trial vectors recorded for this iteration.
    recombination_mask : BoolArray
        Per-individual mask recording whether the trial vector was taken
        from the donor vector (``True``) or kept from the population
        (``False``). Recorded explicitly rather than derived from
        ``trial_vectors == donor_vectors``, which is ambiguous whenever a
        donor vector coincidentally equals the population vector it was
        not selected to replace.
    accepted : BoolArray
        Accepted recorded for this iteration.
    """

    donor_indices: IntArray
    donor_vectors: FloatArray
    trial_vectors: FloatArray
    recombination_mask: BoolArray
    accepted: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ParticleSwarmIteration(PopulationIteration):
    """Particle-swarm velocity and personal-best trace.

    Attributes
    ----------
    velocities : FloatArray
        Velocities recorded for this iteration.
    personal_best : FloatArray
        Personal best recorded for this iteration.
    personal_best_objectives : FloatArray
        Personal best objectives recorded for this iteration.
    improved : BoolArray
        Improved recorded for this iteration.
    """

    velocities: FloatArray
    personal_best: FloatArray
    personal_best_objectives: FloatArray
    improved: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstrainedIteration(IterationRecord):
    """Common constrained-optimizer trace record.

    Attributes
    ----------
    constraints : ConstraintValues
        Constraints recorded for this iteration.
    """

    constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
class SimplexIteration(IterationRecord):
    """One post-pivot simplex tableau.

    Attributes
    ----------
    tableau : FloatArray
        Tableau recorded for this iteration.
    phase : int
        Phase recorded for this iteration.
    entering_variable : int
        Entering variable recorded for this iteration.
    leaving_row : int
        Leaving row recorded for this iteration.
    basis : IntArray
        Basis recorded for this iteration.
    tableau_objective : float
        Tableau objective recorded for this iteration.
    """

    tableau: FloatArray
    phase: int
    entering_variable: int
    leaving_row: int
    basis: IntArray
    tableau_objective: float


@dataclass(frozen=True, slots=True, kw_only=True)
class BayesianIteration(IterationRecord):
    """One Bayesian acquisition, evaluation, and surrogate-refit cycle.

    Attributes
    ----------
    exploration : float
        Exploration recorded for this iteration.
    trial_points : FloatArray
        Trial points recorded for this iteration.
    candidate_points : FloatArray
        Candidate points recorded for this iteration.
    predicted_improvement : FloatArray
        Predicted improvement recorded for this iteration.
    evaluated_points : FloatArray
        Evaluated points recorded for this iteration.
    evaluated_objectives : FloatArray
        Evaluated objectives recorded for this iteration.
    surrogate : object | None
        Objective surrogate refitted after this iteration's evaluations, kept so
        the per-iteration progress view can be reconstructed from the trace.
    """

    exploration: float
    trial_points: FloatArray
    candidate_points: FloatArray
    predicted_improvement: FloatArray
    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    surrogate: object | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizationResult(ImmutableArrayRecord):
    """Base result shared by every optimizer and generic plotter.

    Attributes
    ----------
    problem : OptimizationProblem
        Stored problem.
    x : FloatArray
        Stored x.
    fun : float
        Stored fun.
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
    initial_x : FloatArray
        Stored initial x.
    initial_fun : float
        Stored initial fun.
    history : tuple[IterationRecord, ...]
        Ordered iteration or evaluation records.
    objective_log : object | None
        Stored objective log.
    constraint_log : object | None
        Stored constraint log.
    feasibility_result : OptimizationResult | None
        Stored feasibility result.
    """

    problem: OptimizationProblem
    x: FloatArray
    fun: float
    status: OptimizationStatus
    success: bool
    message: str
    n_iterations: int
    counts: EvaluationCounts
    initial_x: FloatArray
    initial_fun: float
    history: tuple[IterationRecord, ...] = field(default_factory=tuple)
    objective_log: object | None = None
    constraint_log: object | None = None
    feasibility_result: OptimizationResult | None = None

    @property
    def point_history(self) -> FloatArray:
        """Initial point followed by the best point from each iteration.

        Returns
        -------
        ndarray of shape (n_iterations + 1, n_dimensions)
            Initial design followed by each iteration's recorded best design.

        """

        values = [np.asarray(self.initial_x, dtype=np.float64).reshape(-1)]
        values.extend(
            np.asarray(item.best_x, dtype=np.float64).reshape(-1) for item in self.history
        )
        return np.vstack(values)

    @property
    def objective_history(self) -> FloatArray:
        """Initial objective followed by the best value from each iteration.

        Returns
        -------
        ndarray of shape (n_iterations + 1,)
            Initial objective followed by each iteration's best objective.

        """

        return np.asarray([self.initial_fun, *(item.best_fun for item in self.history)])

    @property
    def iterations(self) -> int:
        """Compatibility alias for the number of iterations.

        Returns
        -------
        int
            Value of :attr:`n_iterations`.

        """

        return self.n_iterations

    @property
    def function_evaluations(self) -> int:
        """Compatibility alias for objective evaluation count.

        Returns
        -------
        int
            Objective callback count stored in :attr:`counts`.

        """

        return self.counts.objective


@dataclass(frozen=True, slots=True, kw_only=True)
class GradientOptimizationResult(OptimizationResult):
    """Result from a first- or second-order local optimizer."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternSearchResult(OptimizationResult):
    """Pattern-search result including final constraint residuals.

    Attributes
    ----------
    final_constraints : ConstraintValues
        Stored final constraints.
    """

    final_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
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


@dataclass(frozen=True, slots=True, kw_only=True)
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


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstrainedOptimizationResult(OptimizationResult):
    """Result with final nonlinear-constraint information.

    Attributes
    ----------
    final_constraints : ConstraintValues
        Stored final constraints.
    """

    final_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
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


@dataclass(frozen=True, slots=True, kw_only=True)
class QuadraticProgrammingResult(OptimizationResult):
    """Active-set QP result with final multipliers.

    Attributes
    ----------
    inequality_multipliers : FloatArray
        Stored inequality multipliers.
    equality_multipliers : FloatArray
        Stored equality multipliers.
    active_inequalities : BoolArray
        Stored active inequalities.
    """

    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    active_inequalities: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class SamplingResult(OptimizationResult):
    """All samples and evaluations made by sampling optimization.

    Attributes
    ----------
    evaluated_points : FloatArray
        Stored evaluated points.
    evaluated_objectives : FloatArray
        Stored evaluated objectives.
    evaluated_constraints : ConstraintValues
        Stored evaluated constraints.
    """

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
class BayesianOptimizationResult(OptimizationResult):
    """Final Bayesian training data and fitted objective surrogate.

    Attributes
    ----------
    evaluated_points : FloatArray
        Stored evaluated points.
    evaluated_objectives : FloatArray
        Stored evaluated objectives.
    evaluated_constraints : ConstraintValues
        Stored evaluated constraints.
    surrogate : object
        Stored surrogate.
    initial_surrogate : object | None
        Objective surrogate fitted to the initial design of experiments, before
        the first acquisition iteration.
    """

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues
    surrogate: object
    initial_surrogate: object | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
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

    @property
    def x(self) -> FloatArray:
        """Compatibility alias for nondominated designs.

        Returns
        -------
        ndarray of shape (n_pareto, n_dimensions)
            Nondominated design rows from :attr:`pareto_designs`.

        """

        return self.pareto_designs

    @property
    def fun(self) -> FloatArray:
        """Compatibility alias for nondominated objective vectors.

        Returns
        -------
        ndarray of shape (n_pareto, n_objectives)
            Objective vectors corresponding to :attr:`pareto_designs`.

        """

        return self.pareto_objectives

    @property
    def iterations(self) -> int:
        """Compatibility alias for the retained generation count.

        Returns
        -------
        int
            Retained generation count from :attr:`n_iterations`.

        """

        return self.n_iterations

    @property
    def function_evaluations(self) -> int:
        """Compatibility alias for objective evaluation count.

        Returns
        -------
        int
            Objective callback count stored in :attr:`counts`.

        """

        return self.counts.objective
