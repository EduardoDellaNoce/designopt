"""Immutable result and iteration trace models.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, Protocol, cast

import numpy as np

from transparent_optimization.problem import (
    BoolArray,
    ConstraintValues,
    FloatArray,
    IntArray,
    OptimizationProblem,
)


def _read_only_value(value: object) -> object:
    """Copy arrays into read-only storage and recurse through tuple traces."""

    if isinstance(value, np.ndarray):
        array = np.array(value, copy=True)
        array.setflags(write=False)
        return array
    if isinstance(value, tuple):
        return tuple(_read_only_value(item) for item in value)
    return value


class _ImmutableArrayRecord:
    """Make NumPy payloads match the immutability promised by frozen records."""

    __slots__ = ()

    def __post_init__(self) -> None:
        for record_field in fields(cast(Any, self)):
            value = getattr(self, record_field.name)
            immutable = _read_only_value(value)
            if immutable is not value:
                object.__setattr__(self, record_field.name, immutable)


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
class EvaluationCounts(_ImmutableArrayRecord):
    """Counts of evaluations performed by a solver."""

    objective: int = 0
    constraints: int = 0
    gradient: int = 0
    hessian: int = 0
    subproblems: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectiveEvaluation(_ImmutableArrayRecord):
    """Detailed evaluation information for a single point."""

    point: FloatArray
    base_objectives: FloatArray
    unconstrained_objective: float
    objective: float
    constraints: ConstraintValues | None = None
    inequality_penalty: float = 0.0
    equality_penalty: float = 0.0
    barrier: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class LineSearchIteration(_ImmutableArrayRecord):
    """One objective evaluation made by a line search."""

    iteration: int
    search_type: str
    step_size: float
    point: FloatArray
    objective: float | None
    working_interval: tuple[float, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class LineSearchResult(_ImmutableArrayRecord):
    """Accepted line-search step and its complete evaluation trace."""

    step_size: float
    iterations: tuple[LineSearchIteration, ...]
    converged: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class IterationRecord(_ImmutableArrayRecord):
    """Common point-and-objective trace record."""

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
    """One bounded coordinate-poll iteration."""

    mesh_size: float
    poll_points: FloatArray
    poll_objectives: FloatArray
    poll_violations: FloatArray
    accepted: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ParetoIteration(_ImmutableArrayRecord):
    """One multiobjective population and its current nondominated archive."""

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
    """Iteration produced by a gradient-based solver."""

    gradient: FloatArray
    search_direction: FloatArray
    step_size: float
    line_search: LineSearchResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ConjugateGradientIteration(GradientIteration):
    """Gradient iteration with a conjugacy coefficient."""

    beta: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class NewtonIteration(GradientIteration):
    """Gradient iteration carrying a Hessian matrix."""

    hessian: FloatArray
    used_gradient_fallback: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class QuasiNewtonIteration(GradientIteration):
    """Gradient iteration carrying an inverse-Hessian approximation."""

    inverse_hessian: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationIteration(IterationRecord):
    """Common trace record for a population optimizer."""

    population: FloatArray
    population_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneticIteration(PopulationIteration):
    """Genetic algorithm operators and decisions for one generation."""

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
    """Differential-evolution mutation and selection trace."""

    donor_indices: IntArray
    donor_vectors: FloatArray
    trial_vectors: FloatArray
    accepted: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ParticleSwarmIteration(PopulationIteration):
    """Particle-swarm velocity and personal-best trace."""

    velocities: FloatArray
    personal_best: FloatArray
    personal_best_objectives: FloatArray
    improved: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstrainedIteration(IterationRecord):
    """Common constrained-optimizer trace record."""

    constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
class SimplexIteration(IterationRecord):
    """One post-pivot simplex tableau."""

    tableau: FloatArray
    phase: int
    entering_variable: int
    leaving_row: int
    basis: IntArray
    tableau_objective: float


@dataclass(frozen=True, slots=True, kw_only=True)
class BayesianIteration(IterationRecord):
    """One Bayesian acquisition, evaluation, and surrogate-refit cycle."""

    exploration: float
    trial_points: FloatArray
    candidate_points: FloatArray
    predicted_improvement: FloatArray
    evaluated_points: FloatArray
    evaluated_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizationResult(_ImmutableArrayRecord):
    """Base result shared by every optimizer and generic plotter."""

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
        """Initial point followed by the best point from each iteration."""

        values = [np.asarray(self.initial_x, dtype=np.float64).reshape(-1)]
        values.extend(
            np.asarray(item.best_x, dtype=np.float64).reshape(-1) for item in self.history
        )
        return np.vstack(values)

    @property
    def objective_history(self) -> FloatArray:
        """Initial objective followed by the best value from each iteration."""

        return np.asarray([self.initial_fun, *(item.best_fun for item in self.history)])

    @property
    def iterations(self) -> int:
        """Compatibility alias for the number of iterations."""

        return self.n_iterations

    @property
    def function_evaluations(self) -> int:
        """Compatibility alias for objective evaluation count."""

        return self.counts.objective


@dataclass(frozen=True, slots=True, kw_only=True)
class GradientOptimizationResult(OptimizationResult):
    """Result from a first- or second-order local optimizer."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternSearchResult(OptimizationResult):
    """Pattern-search result including final constraint residuals."""

    final_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
class SequentialOptimizationResult(OptimizationResult):
    """Result of a search phase followed by a local-refinement phase."""

    search_result: OptimizationResult
    refinement_result: OptimizationResult


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationOptimizationResult(OptimizationResult):
    """Result from an optimizer that evolves a population."""

    initial_population: FloatArray
    initial_population_objectives: FloatArray
    final_population: FloatArray
    final_population_objectives: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstrainedOptimizationResult(OptimizationResult):
    """Result with final nonlinear-constraint information."""

    final_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearProgrammingResult(OptimizationResult):
    """Dense simplex result with slacks and phase summaries."""

    slack_values: FloatArray
    phase_one_status: OptimizationStatus | None = None
    phase_two_status: OptimizationStatus | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class QuadraticProgrammingResult(OptimizationResult):
    """Active-set QP result with final multipliers."""

    inequality_multipliers: FloatArray
    equality_multipliers: FloatArray
    active_inequalities: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class SamplingResult(OptimizationResult):
    """All samples and evaluations made by sampling optimization."""

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues


@dataclass(frozen=True, slots=True, kw_only=True)
class BayesianOptimizationResult(OptimizationResult):
    """Final Bayesian training data and fitted objective surrogate."""

    evaluated_points: FloatArray
    evaluated_objectives: FloatArray
    evaluated_constraints: ConstraintValues
    surrogate: object


@dataclass(frozen=True, slots=True, kw_only=True)
class MultiobjectiveOptimizationResult(_ImmutableArrayRecord):
    """Nondominated feasible archive returned by a multiobjective solver."""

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
        """Compatibility alias for nondominated designs."""

        return self.pareto_designs

    @property
    def fun(self) -> FloatArray:
        """Compatibility alias for nondominated objective vectors."""

        return self.pareto_objectives

    @property
    def iterations(self) -> int:
        """Compatibility alias for the retained generation count."""

        return self.n_iterations

    @property
    def function_evaluations(self) -> int:
        """Compatibility alias for objective evaluation count."""

        return self.counts.objective
