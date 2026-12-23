# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Strength Pareto Evolutionary Algorithm 2 (SPEA2) for bounded minimization.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

SPEA2 keeps a fixed number of parents in an external archive. Initially the
archive is empty. Each generation scores the new population together with the
previous archive. Repeated observations count separately.

A feasible member dominates another feasible member if it improves at least
one objective without worsening any other. Every feasible member dominates
every infeasible member. Among infeasible members, smaller summed constraint
violation wins. Each constraint source determines feasibility with its own tolerance.

- Strength S counts the members a row dominates. Raw fitness R sums the
  strengths of its dominators. Nondominated rows have R = 0.
- Density D = 1 / (2 + distance to neighbor k) breaks ties in R. Neighbor
  rank k is the integer square root of the combined row count. Distances use
  Euclidean distance in raw objective units. Give objectives comparable scales.
- Keep the nondominated rows. Fill vacancies in order of increasing R + D.
  If too many rows qualify, remove the row with the closest neighbor. Resolve
  ties by comparing second neighbors, then third neighbors, and so on.
  Update the neighbor lists after each removal. This protects isolated rows.
- Binary tournaments draw with replacement from the archive alone. The lower
  fitness wins. Convex crossover and Gaussian mutation produce a new population.
  Projection clips to the bounds and rounds integer variables.

Truncation can discard tradeoffs. The result reports nondominance only within
the archive. It cannot certify Pareto optimality or coverage of the full front.

References
----------
Zitzler, Laumanns and Thiele (2001), SPEA2: Improving the Strength Pareto
Evolutionary Algorithm, section 3, doi:10.3929/ethz-a-004284029.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])),
...     [[0], [0.1], [0.5], [1]], [0], [1])
>>> options = StrengthParetoEvolutionOptions(
...     population_size=4, archive_size=3, max_iterations=0, rng=3)
>>> result = strength_pareto_evolution(problem, options=options)
>>> np.sort(result.pareto_designs[:, 0]).tolist()
[0.0, 0.5, 1.0]
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isqrt

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import _domain_excess, account_evaluations, with_row_cap
from designoptpy.point.methods.pareto_search import (
    ParetoSearchOptions,
    _batched_offspring,
    _initial_population,
    _objective_values,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    MultiobjectiveOptimizationResult,
    OptimizationStatus,
    ParetoIteration,
    _retain_history,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StrengthParetoEvolutionIteration(ParetoIteration):
    """One generation with fitness evidence for environmental selection.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The pool holds the previous archive followed by the offspring. The inherited
    ``population`` holds the new mating archive. The ``pareto_designs`` field
    holds its distinct feasible nondominated observations. The stall count
    tracks unchanged fronts with zero tolerance.

    Attributes
    ----------
    strength, raw_fitness : IntArray
        Strength and raw fitness of every pool row, in pool order.
    density : FloatArray
        Density of every pool row before truncation, in pool order.
    selected_indices : IntArray
        Zero-based pool indices in mating archive order.
    pool_objectives : FloatArray | None
        One objective vector per pool row when ``retain_pool`` is True.
    pool_constraints : ConstraintValues | None
        Constraint observations in pool order when ``retain_pool`` is True.
    """

    strength: IntArray
    raw_fitness: IntArray
    density: FloatArray
    selected_indices: IntArray
    pool_objectives: FloatArray | None
    pool_constraints: ConstraintValues | None


@dataclass(frozen=True, slots=True, eq=False)
class StrengthParetoEvolutionOptions(ImmutableArrayRecord):
    """Controls for :func:`strength_pareto_evolution`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    population_size : int, default=100
        Initial designs and offspring per generation, at least 2.
    archive_size : int | None, default=None
        Mating archive size from 1 to ``population_size``. None uses ``population_size``.
        Tradeoff: a smaller archive reduces distance calculations but can lose tradeoffs.
    max_iterations : int, default=100
        Generation limit, at least 0. Zero selects only the initial archive.
    max_evaluations : int | None, default=None
        Maximum combined objective and nonlinear constraint rows, at least 0.
        Includes the final check. None adds no limit to the problem budget.
    crossover_rate : float, default=0.8
        Probability in [0, 1] of combining two parents with independent uniform
        weights per coordinate. Otherwise the child copies the first parent.
    mutation_rate : float, default=0.2
        Probability in [0, 1] of mutating each coordinate.
    mutation_scale : float, default=0.1
        Gaussian step standard deviation as a fraction of the bound width,
        finite and nonnegative.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative integer seed or None for operating-system entropy.
    history_stride : int, default=1
        Keep the first, latest and every such generation, at least 1.
    history_limit : int | None, default=None
        Maximum number of recent records, at least 1. None keeps all retained records.
    retain_pool : bool, default=False
        Keep the objectives and constraints used for each fitness calculation.
    stop_callback : Callable[[StrengthParetoEvolutionIteration], bool] | None, default=None
        Called after each complete generation. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or lies outside its domain.
    """

    population_size: int = 100
    archive_size: int | None = None
    max_iterations: int = 100
    max_evaluations: int | None = None
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    mutation_scale: float = 0.1
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_pool: bool = False
    stop_callback: Callable[[StrengthParetoEvolutionIteration], bool] | None = None

    def __post_init__(self) -> None:
        """Check the archive capacity and the variation and retention controls."""
        _normalize_real_fields(self)
        validate_integer(self.population_size, "population_size", minimum=2)
        if self.archive_size is not None:
            validate_integer(self.archive_size, "archive_size", minimum=1)
            if self.archive_size > self.population_size:
                raise ValueError("archive_size cannot exceed population_size.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        for name in ("crossover_rate", "mutation_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1].")
        if self.mutation_scale < 0 or not np.isfinite(self.mutation_scale):
            raise ValueError("mutation_scale must be finite and nonnegative.")
        _validate_rng(self.rng)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not isinstance(self.retain_pool, bool):
            raise TypeError("retain_pool must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


def _fitness(
    objectives: FloatArray, feasible: BoolArray, violation: FloatArray
) -> tuple[IntArray, IntArray, FloatArray, FloatArray]:
    """Compute strengths, raw fitness, neighbor distances and all pairwise distances."""
    count = len(objectives)
    no_worse = np.ones((count, count), dtype=bool)
    better = np.zeros_like(no_worse)
    distances = np.zeros((count, count))
    for column in objectives.T:
        no_worse &= column[:, None] <= column
        better |= column[:, None] < column
        # hypot avoids overflow and underflow from squaring objective differences.
        with np.errstate(over="ignore"):
            distances = np.hypot(distances, column[:, None] - column)
    if not np.all(np.isfinite(distances)):
        raise ValueError("Objective distances exceed the float64 range.")

    dominates = np.where(
        feasible[:, None],
        ~feasible | (no_worse & better),
        ~feasible & (violation[:, None] < violation),
    )
    strength = dominates.sum(axis=1, dtype=np.int64)
    raw_fitness = strength @ dominates
    # The zero self-distance occupies position zero, also for coincident rows.
    k = isqrt(count)
    neighbor = np.partition(distances, k, axis=1)[:, k]
    return strength, raw_fitness, neighbor, distances


def _select_archive(
    raw_fitness: IntArray, neighbor: FloatArray, distances: FloatArray, size: int
) -> IntArray:
    """Fill by fitness or truncate the nondominated front by neighbor order."""
    selected = np.flatnonzero(raw_fitness == 0)
    if selected.size <= size:
        # R is integral and D lies in (0, 1/2] and decreases with distance. Comparing
        # the two keys separately preserves distinctions lost in a rounded sum.
        return np.lexsort((-neighbor, raw_fitness))[:size]

    # Sort once. Deleting a neighbor does not change the order of the others.
    neighbors = selected[np.argsort(distances[np.ix_(selected, selected)], axis=1)]
    while selected.size > size:
        tied = np.arange(selected.size)
        for column in neighbors.T[1:]:
            gaps = distances[selected[tied], column[tied]]
            tied = tied[gaps == gaps.min()]
            # Coincident objective rows also tie on every later neighbor.
            if len(tied) == 1 or np.all(distances[selected[tied], selected[tied[-1]]] == 0):
                break
        # A complete tie retains the earlier observation.
        remove = tied[-1]
        discarded = selected[remove]
        selected = np.delete(selected, remove)
        neighbors = np.delete(neighbors, remove, axis=0)
        neighbors = neighbors[neighbors != discarded].reshape(selected.size, selected.size)
    return selected


def strength_pareto_evolution(
    problem: OptimizationProblem, *, options: StrengthParetoEvolutionOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Approximate the feasible front of a bounded problem by strength Pareto evolution.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Finite bounds and widths, up to ``population_size`` initial rows, optional
        integer variables and constraints. The objective must return at least two
        finite columns for every design, including infeasible designs.
    options : StrengthParetoEvolutionOptions | None
        None uses ``StrengthParetoEvolutionOptions()``.

    Returns
    -------
    MultiobjectiveOptimizationResult
        The final population is the mating archive with its original observations.
        The reported front contains distinct feasible nondominated observations
        that pass a fresh constraint check. A denied check leaves the front
        unqualified. A denied batch preserves the last completed generation, or
        the planned initial designs without values. Only the generation limit,
        row budget or callback stops the search. None establishes convergence.

    Raises
    ------
    ValueError
        The problem violates the input contract, the objective width changes,
        or a mutation scale, violation sum or objective distance exceeds float64 range.
    """
    controls = StrengthParetoEvolutionOptions() if options is None else options
    if controls.max_evaluations is None:
        return _evolve(problem, options=controls)
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_evolve(capped, options=controls), problem=problem)


@account_evaluations
def _evolve(
    problem: OptimizationProblem, *, options: StrengthParetoEvolutionOptions
) -> MultiobjectiveOptimizationResult:
    """Score each complete batch and select the archive before drawing any parents."""
    with np.errstate(over="ignore", invalid="ignore"):
        width = problem.bounds.width
        if not np.all(np.isfinite(width)):
            raise ValueError("strength_pareto_evolution requires finite bounds and widths.")
        if not np.all(np.isfinite(width * options.mutation_scale)):
            raise ValueError("mutation_scale times the bound width exceeds the float64 range.")
    if len(problem.initial_design) > options.population_size:
        raise ValueError("Initial designs cannot exceed population_size.")
    size = options.population_size if options.archive_size is None else options.archive_size
    variation = ParetoSearchOptions(
        crossover_rate=options.crossover_rate,
        mutation_rate=options.mutation_rate,
        mutation_scale=options.mutation_scale,
    )
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    batch = _initial_population(problem, options.population_size, generator)
    # These are also the return values if the initial batch is denied.
    archive = batch
    objectives = np.empty((len(batch), 0))
    constraints: ConstraintValues | None = None
    front = np.empty(0, dtype=np.int64)
    history: list[StrengthParetoEvolutionIteration] = []
    stall = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum generations reached."

    for iteration in range(options.max_iterations + 1):
        try:
            values = _objective_values(problem, batch)
            if values.shape[1] < 2:
                raise ValueError(
                    "strength_pareto_evolution requires at least two objective columns."
                )
            if iteration and values.shape[1] != objectives.shape[1]:
                raise ValueError("The objective column count changed between generations.")
            observations = problem.evaluate_constraints(batch)
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = (
                f"The evaluation budget denied {error.requested_rows} {error.callback_kind} rows "
                f"in generation {iteration}."
            )
            break

        if constraints is None:
            pool, pool_objectives, pool_constraints = batch, values, observations
        else:
            pool = np.vstack((archive, batch))
            pool_objectives = np.vstack((objectives, values))
            pool_constraints = ConstraintValues(
                np.vstack((constraints.inequality, observations.inequality)),
                np.vstack((constraints.equality, observations.equality)),
                constraints.inequality_tolerance,
                constraints.equality_tolerance,
            )
        feasible = pool_constraints.feasible()
        with np.errstate(over="ignore"):
            violation = pool_constraints.total_violation()
        if not np.all(np.isfinite(violation)):
            raise ValueError("The summed constraint violation exceeds the float64 range.")
        strength, raw, neighbor, distances = _fitness(pool_objectives, feasible, violation)
        selected = _select_archive(raw, neighbor, distances, size)
        archive, objectives = pool[selected], pool_objectives[selected]
        constraints = ConstraintValues(
            pool_constraints.inequality[selected],
            pool_constraints.equality[selected],
            pool_constraints.inequality_tolerance,
            pool_constraints.equality_tolerance,
        )

        # The archive either kept all dominators of a survivor or contains
        # only nondominated rows. Raw fitness zero thus still identifies the front.
        nondominated = feasible[selected] & (raw[selected] == 0)
        previous = front
        candidates = np.flatnonzero(nondominated)
        _, unique = np.unique(
            np.hstack((archive[candidates], objectives[candidates])), axis=0, return_index=True
        )
        front = candidates[np.sort(unique)]
        if iteration:
            # The previous archive starts the pool, so the existing distance
            # matrix also gives the Hausdorff distance between successive fronts.
            change = np.inf
            if previous.size and previous.size == front.size:
                gaps = distances[np.ix_(previous, selected[front])]
                change = float(max(gaps.min(axis=0).max(), gaps.min(axis=1).max()))
            stall = stall + 1 if change == 0 else 0
            history.append(
                StrengthParetoEvolutionIteration(
                    iteration=iteration,
                    offspring=batch,
                    offspring_objectives=values,
                    front_change=change,
                    stall_iterations=stall,
                    population=archive,
                    population_objectives=objectives,
                    population_violations=violation[selected],
                    nondominated=nondominated,
                    pareto_designs=archive[front],
                    pareto_objectives=objectives[front],
                    strength=strength,
                    raw_fitness=raw,
                    density=1.0 / (neighbor + 2.0),
                    selected_indices=selected,
                    pool_objectives=pool_objectives if options.retain_pool else None,
                    pool_constraints=pool_constraints if options.retain_pool else None,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break

        if iteration < options.max_iterations:
            # Each tournament prefers lower R, then larger neighbor distance
            # (lower D). Keep the fitness assigned before environmental selection.
            batch = _batched_offspring(
                problem,
                archive,
                raw[selected],
                neighbor[selected],
                options.population_size,
                variation,
                generator,
            )

    loop_status = status
    qualification_available = constraints is not None
    constraint_violation: float | None = None
    if front.size:
        designs = archive[front]
        try:
            checked = problem.evaluate_constraints(designs)
        except EvaluationBudgetExceededError:
            qualification_available = False
            status = OptimizationStatus.MAX_EVALUATIONS
            message += " The evaluation budget denied the final archive check."
        else:
            qualified = problem.domain_contains(designs) & checked.feasible()
            front = front[qualified]
            if front.size:
                excess = np.maximum(checked.violation(), _domain_excess(problem, designs))
                constraint_violation = float(excess[qualified].max())

    return MultiobjectiveOptimizationResult(
        problem=problem,
        pareto_designs=archive[front],
        pareto_objectives=objectives[front],
        status=status,
        solver_status=loop_status,
        success=False,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(),
        final_population=archive,
        final_population_objectives=objectives,
        final_population_constraints=constraints,
        qualification_available=qualification_available,
        initial_feasible_design=problem.initial_design,
        history=tuple(history),
        constraint_violation=constraint_violation,
        initial_rng_state=initial_rng_state,
    )
