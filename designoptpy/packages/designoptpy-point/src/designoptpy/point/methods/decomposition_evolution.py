# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Multiobjective evolutionary algorithm based on decomposition (MOEA/D).

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

MOEA/D (Zhang and Li, 2007, sections II and III) minimizes several objectives.
One weight vector defines one scalar subproblem and one population slot.
Nearby weights often favor similar designs. Each neighborhood contains the
nearest weights in Euclidean distance, including the slot itself.

Each generation visits the slots in order. Crossover mixes two parents.
Differential variation adds a scaled parent difference to the current design.
As in Li and Zhang (2009, section III-A), occasional mating across the whole
population promotes exploration. Polynomial mutation adds small steps more
often than large steps. A uniform draw repairs each out-of-bounds coordinate.
Projection enforces the integer restrictions.

The ideal point holds the smallest value seen for each objective among feasible
designs. Each feasible child updates it before comparison, even if the child
never enters the population. Each neighbor compares both designs with its own
weights and the same updated ideal point. Smaller scores win.

- Tchebycheff minimizes the largest weighted deviation from the ideal point.
- Weighted sum minimizes the sum of weighted objectives. It can miss nonconvex
  parts of a front. Zero weights omit objectives in both of these methods.
- Penalty boundary intersection adds a penalty for distance from the weight
  ray to distance along it. The ray starts at the ideal point.

Scores use raw objective units. The objectives need comparable scales.
Feasible designs take priority. Between infeasible designs, the smaller sum
of violations beyond the constraint tolerances wins. Only neighbors can change,
even after global mating. Limiting replacements preserves diversity. Later
slots use earlier replacements immediately.

A separate archive considers every feasible observation, including rejected
children. The final check removes designs that violate the domain or fresh
constraint evaluations. Nondominance holds within the returned archive.
The search cannot certify a complete front or Pareto optimality.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import (
...     DecompositionEvolutionOptions, OptimizationProblem, decomposition_evolution,
... )
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x[:, 0]**2, (1 - x[:, 0])**2)),
...     [[0.0], [1.0]], [0.0], [1.0],
... )
>>> options = DecompositionEvolutionOptions(population_size=6, max_iterations=2, rng=3)
>>> result = decomposition_evolution(problem, options=options)
>>> result.history[-1].ideal_point.tolist()
[0.0, 0.0]
>>> result.counts.objective
18
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import comb
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import _domain_excess, account_evaluations, with_row_cap
from designoptpy.point.methods.multiobjective import nondominated_mask, reference_directions
from designoptpy.point.methods.pareto_search import (
    _front_change,
    _initial_population,
    _objective_values,
    _update_archive,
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
class DecompositionEvolutionIteration(ParetoIteration):
    """Record one generation with one child per weight vector.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    weights : FloatArray
        Weight rows in population order, normalized to sum to one.
    ideal_point : FloatArray | None
        Best feasible value seen for each objective. None before the first feasible row.
    parents : IntArray
        Two sampled population indices per child. Differential variation also uses
        the child's own slot as the base.
    replacements : IntArray
        Indices replaced by each child, in update order. Unused entries hold -1.
    """

    weights: FloatArray
    ideal_point: FloatArray | None
    parents: IntArray
    replacements: IntArray


@dataclass(frozen=True, slots=True, eq=False)
class DecompositionEvolutionOptions(ImmutableArrayRecord):
    """Configure :func:`decomposition_evolution`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    population_size : int | None, default=None
        Number of weight vectors, at least two or three for differential variation.
        None uses the number of supplied weights, or 100 without weights.
    weights : FloatArray | None, default=None
        One finite nonnegative nonzero row per slot, one column per objective.
        Rows must differ after normalization to unit sum. None uses the largest
        Das-Dennis lattice that fits, then uniform simplex samples for remaining slots.
    neighborhood_size : int | None, default=None
        Slots per neighborhood, from two up to the population size.
        Differential variation requires at least three slots.
        None uses up to 20 slots. Earlier slots win distance ties.
    neighborhood_probability : float, default=0.9
        Probability in [0, 1] of sampling parents within the neighborhood.
    max_replacements : int, default=2
        Maximum neighbors replaced per child, from one to the neighborhood size.
        The search visits neighbors in random order.
    scalarization : str, default="tchebycheff"
        One of "tchebycheff", "weighted-sum" or "penalty-boundary-intersection".
    boundary_penalty : float | None, default=None
        Positive finite multiplier for perpendicular distance. Only for
        "penalty-boundary-intersection", where None uses 5.
    variation : str, default="crossover"
        "crossover" mixes parents with a uniform fraction. "differential" adds
        the scaled difference of two other designs to the current design.
    differential_weight : float | None, default=None
        Multiplier on the parent difference in (0, 2]. Only for "differential",
        where None uses 0.5.
    mutation_rate : float | None, default=None
        Per-coordinate mutation probability in [0, 1]. None uses one divided by
        the number of variables.
    mutation_index : float, default=20.0
        Positive finite polynomial distribution index. Larger values favor smaller steps.
    max_iterations : int, default=100
        Maximum number of generations, at least zero.
    max_evaluations : int | None, default=None
        Cap on objective and nonlinear constraint rows together, at least zero.
        None adds no cap to the problem budget.
    archive_size_limit : int | None, default=None
        Positive archive size limit. None keeps all nondominated observations.
        Tradeoff: a limit saves memory but discards rows with lower crowding distance.
    history_stride : int, default=1
        Positive interval between retained records. Keep the first and latest too.
    history_limit : int | None, default=None
        Positive limit on recent retained records. None keeps all retained records.
    stop_callback : Callable[[DecompositionEvolutionIteration], bool] | None, default=None
        Return True to stop after a generation. None disables the callback.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative seed or None for operating-system entropy.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or value, or two settings are incompatible.
    """

    population_size: int | None = None
    weights: FloatArray | None = None
    neighborhood_size: int | None = None
    neighborhood_probability: float = 0.9
    max_replacements: int = 2
    scalarization: Literal["tchebycheff", "weighted-sum", "penalty-boundary-intersection"] = (
        "tchebycheff"
    )
    boundary_penalty: float | None = None
    variation: Literal["crossover", "differential"] = "crossover"
    differential_weight: float | None = None
    mutation_rate: float | None = None
    mutation_index: float = 20.0
    max_iterations: int = 100
    max_evaluations: int | None = None
    archive_size_limit: int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: Callable[[DecompositionEvolutionIteration], bool] | None = None
    rng: Generator | int | None = None

    def __post_init__(self) -> None:
        """Validate choices, ranges and compatible sizes before sampling."""
        _normalize_real_fields(self)
        object.__setattr__(
            self,
            "scalarization",
            parse_choice(
                self.scalarization,
                ("tchebycheff", "weighted-sum", "penalty-boundary-intersection"),
                name="scalarization",
            ),
        )
        object.__setattr__(
            self,
            "variation",
            parse_choice(self.variation, ("crossover", "differential"), name="variation"),
        )
        minimum = 3 if self.variation == "differential" else 2
        if self.population_size is not None:
            validate_integer(self.population_size, "population_size", minimum=minimum)
        if self.weights is not None:
            weights = as_float_array(self.weights, name="weights", ndim=2)
            if weights.shape[0] < minimum or weights.shape[1] < 2:
                raise ValueError(f"weights must have at least {minimum} rows and two columns.")
            if (
                not np.all(np.isfinite(weights))
                or np.any(weights < 0)
                or not weights.any(axis=1).all()
            ):
                raise ValueError("weights must have finite nonnegative, nonzero rows.")
            scaled = weights / weights.max(axis=1, keepdims=True)
            normalized = scaled / scaled.sum(axis=1, keepdims=True)
            if np.any((weights > 0) & (normalized == 0)):
                raise ValueError("A positive entry of weights underflows after normalization.")
            if np.unique(normalized, axis=0).shape[0] != weights.shape[0]:
                raise ValueError("weights must differ after normalization.")
            object.__setattr__(self, "weights", normalized)
            if weights.shape[0] != self._size():
                raise ValueError("weights must have population_size rows.")
        if self.neighborhood_size is not None:
            validate_integer(self.neighborhood_size, "neighborhood_size", minimum=minimum)
            if self.neighborhood_size > self._size():
                raise ValueError("neighborhood_size cannot exceed population_size.")
        validate_integer(self.max_replacements, "max_replacements", minimum=1)
        if self.max_replacements > self._neighbors():
            raise ValueError("max_replacements cannot exceed neighborhood_size.")
        if not 0 <= self.neighborhood_probability <= 1:
            raise ValueError("neighborhood_probability must lie in [0, 1].")
        if self.mutation_rate is not None and not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must lie in [0, 1].")
        if not 0 < self.mutation_index < np.inf:
            raise ValueError("mutation_index must be positive and finite.")
        if self.differential_weight is not None and (
            self.variation != "differential" or not 0 < self.differential_weight <= 2
        ):
            raise ValueError("differential_weight requires differential variation and (0, 2].")
        if self.boundary_penalty is not None and (
            self.scalarization != "penalty-boundary-intersection"
            or not 0 < self.boundary_penalty < np.inf
        ):
            raise ValueError(
                "boundary_penalty must be positive, finite and used with "
                "penalty-boundary-intersection."
            )
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        if self.archive_size_limit is not None:
            validate_integer(self.archive_size_limit, "archive_size_limit", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        _validate_rng(self.rng)
        ImmutableArrayRecord.__post_init__(self)

    def _size(self) -> int:
        """Resolve the population size from supplied weights or the default."""
        if self.population_size is not None:
            return self.population_size
        return self.weights.shape[0] if self.weights is not None else 100

    def _neighbors(self) -> int:
        """Keep small populations usable without an explicit neighborhood size."""
        return self.neighborhood_size or min(20, self._size())


def _default_weights(size: int, columns: int, generator: Generator) -> FloatArray:
    """Fill unused slots with uniform draws on the simplex."""
    partitions = 0
    while comb(partitions + columns, columns - 1) <= size:
        partitions += 1
    lattice = reference_directions(columns, partitions) if partitions else np.empty((0, columns))
    extra = generator.dirichlet(np.ones(columns), size - lattice.shape[0])
    return np.vstack((lattice, extra))


def _offspring(
    target: FloatArray,
    parents: FloatArray,
    problem: OptimizationProblem,
    options: DecompositionEvolutionOptions,
    generator: Generator,
) -> FloatArray:
    """Apply variation, polynomial mutation and domain repair to one child."""
    first, second = parents
    lower, upper = problem.bounds.lower, problem.bounds.upper
    rate = options.mutation_rate if options.mutation_rate is not None else 1 / target.size
    with np.errstate(over="ignore"):
        if options.variation == "differential":
            child = target + (options.differential_weight or 0.5) * (first - second)
        else:
            fraction = generator.random()
            child = (1 - fraction) * first + fraction * second
        mutate = generator.random(target.size) < rate
        # The inverse distribution gives a symmetric step in [-1, 1].
        draws = generator.uniform(-1, 1, size=mutate.sum())
        step = np.sign(draws) * (1 - (1 - np.abs(draws)) ** (1 / (options.mutation_index + 1)))
        child[mutate] += (upper[mutate] - lower[mutate]) * step
    outside = (child < lower) | (child > upper)
    if outside.any():
        child[outside] = generator.uniform(lower[outside], upper[outside])
    return problem.project(child)


def _scores(
    objectives: FloatArray,
    weights: FloatArray,
    ideal: FloatArray,
    options: DecompositionEvolutionOptions,
) -> FloatArray:
    """Score each neighbor or the same child under each neighbor's weights."""
    with np.errstate(over="ignore", invalid="ignore"):
        if options.scalarization == "weighted-sum":
            scores = np.sum(weights * objectives, axis=1)
        elif options.scalarization == "tchebycheff":
            scores = np.max(weights * (objectives - ideal), axis=1)
        else:
            unit = weights / np.linalg.norm(weights, axis=1, keepdims=True)
            deviation = objectives - ideal
            along = np.sum(unit * deviation, axis=1)
            perpendicular = np.hypot.reduce(deviation - along[:, None] * unit, axis=1)
            scores = along + (options.boundary_penalty or 5.0) * perpendicular
    if not np.all(np.isfinite(scores)):
        raise ValueError("Scalarization exceeds the float64 range. Rescale the objectives.")
    return np.asarray(scores, dtype=np.float64)


def _violations(constraints: ConstraintValues) -> FloatArray:
    """Reject sums that cannot rank infeasible rows."""
    with np.errstate(over="ignore"):
        violation = constraints.total_violation(None)
    if not np.all(np.isfinite(violation)):
        raise ValueError("Total constraint violation exceeds the float64 range.")
    return violation


def decomposition_evolution(
    problem: OptimizationProblem, *, options: DecompositionEvolutionOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Search a bounded domain for tradeoffs with neighboring scalar subproblems.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        At least two finite minimized objective columns, finite bounds and widths,
        and at most one initial design per slot. Integer variables and linear and
        nonlinear constraints are supported. Children are evaluated one row at a time.
    options : DecompositionEvolutionOptions | None
        None uses unmodified defaults.

    Returns
    -------
    MultiobjectiveOptimizationResult
        The archive, population and :class:`DecompositionEvolutionIteration` records.
        The subproblem count is the number of initialized weight vectors.
        Generation limits, row limits and callback stops never indicate convergence.
        If a budget interrupts a generation, completed children still contribute
        to the population and archive. Only full generations have history records.

    Raises
    ------
    ValueError
        Bounds or widths are nonfinite, too many initial rows were supplied,
        weight and objective widths differ, callback rows have invalid shapes or
        values, or a score or violation exceeds the float64 range.
    """
    controls = DecompositionEvolutionOptions() if options is None else options
    if controls.max_evaluations is None:
        return _decomposition_evolution(problem, options=controls)
    result = _decomposition_evolution(
        with_row_cap(problem, controls.max_evaluations), options=controls
    )
    return replace(result, problem=problem)


@account_evaluations
def _decomposition_evolution(
    problem: OptimizationProblem, *, options: DecompositionEvolutionOptions
) -> MultiobjectiveOptimizationResult:
    """Run sequential neighborhood updates inside the row accounting boundary."""
    size = options._size()
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.isfinite(problem.bounds.upper - problem.bounds.lower).all():
            raise ValueError("decomposition_evolution requires finite bounds and widths.")
    if problem.initial_design.shape[0] > size:
        raise ValueError("initial designs cannot exceed population_size.")
    generator = np.random.default_rng(options.rng)
    initial_state = copy.deepcopy(generator.bit_generator.state)
    population = _initial_population(problem, size, generator)
    try:
        objectives = _objective_values(problem, population)
        columns = objectives.shape[1]
        if columns < 2:
            raise ValueError("decomposition_evolution requires at least two objective columns.")
        weights = options.weights
        if weights is None:
            weights = _default_weights(size, columns, generator)
        elif weights.shape[1] != columns:
            raise ValueError("weights must hold one column per objective.")
        constraints = problem.evaluate_constraints(population)
    except EvaluationBudgetExceededError:
        return MultiobjectiveOptimizationResult(
            problem=problem,
            pareto_designs=population[:0],
            pareto_objectives=np.empty((0, 0)),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message="The row budget denied part or all of the initial evaluation.",
            n_iterations=0,
            counts=EvaluationCounts(),
            final_population=population,
            final_population_objectives=np.empty((size, 0)),
            final_population_constraints=None,
            qualification_available=False,
            initial_feasible_design=problem.initial_design,
            initial_rng_state=initial_state,
        )

    neighbors = np.empty((size, options._neighbors()), dtype=np.int64)
    for i, weight in enumerate(weights):
        distances = np.hypot.reduce(weights - weight, axis=1)
        neighbors[i] = np.argsort(distances, kind="stable")[: neighbors.shape[1]]
    all_slots = np.arange(size)
    # Copy residuals along with the accepted objective observation at every replacement.
    inequality = constraints.inequality.copy()
    equality = constraints.equality.copy()
    violations = _violations(constraints)
    feasible = violations == 0
    ideal = objectives[feasible].min(axis=0) if feasible.any() else None
    archive, front = _update_archive(
        population[:0],
        objectives[:0],
        population,
        objectives,
        constraints,
        None,
        0.0,
        options.archive_size_limit,
    )
    history: list[DecompositionEvolutionIteration] = []
    stalled = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum generations reached."
    for iteration in range(1, options.max_iterations + 1):
        offspring = np.empty_like(population)
        values = np.empty_like(objectives)
        child_inequality = np.empty_like(inequality)
        child_equality = np.empty_like(equality)
        parents = np.empty((size, 2), dtype=np.int64)
        replacements = np.full((size, options.max_replacements), -1, dtype=np.int64)
        completed = 0
        for i, neighborhood in enumerate(neighbors):
            local = generator.random() < options.neighborhood_probability
            pool = neighborhood if local else all_slots
            if options.variation == "differential":
                pool = pool[pool != i]
            parents[i] = generator.choice(pool, size=2, replace=False)
            child = _offspring(population[i], population[parents[i]], problem, options, generator)
            try:
                value = _objective_values(problem, child)
                if value.shape[1] != columns:
                    raise ValueError("objective column count changed between evaluations.")
                residuals = problem.evaluate_constraints(child)
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                message = "The row budget interrupted a generation."
                break
            if (
                residuals.inequality.shape[1] != inequality.shape[1]
                or residuals.equality.shape[1] != equality.shape[1]
            ):
                raise ValueError("constraint column count changed between evaluations.")
            offspring[i], values[i] = child[0], value[0]
            child_inequality[i], child_equality[i] = residuals.inequality[0], residuals.equality[0]
            completed += 1

            violation = _violations(residuals)[0]
            improves = violation < violations[neighborhood]
            if violation == 0:
                ideal = value[0] if ideal is None else np.minimum(ideal, value[0])
                # The moving ideal invalidates cached incumbent scores.
                compare = violations[neighborhood] == 0
                slots = neighborhood[compare]
                incumbent = _scores(objectives[slots], weights[slots], ideal, options)
                candidate = _scores(value, weights[slots], ideal, options)
                improves[compare] = candidate < incumbent
            selected = generator.permutation(neighborhood[improves])[: options.max_replacements]
            replacements[i, : selected.size] = selected
            population[selected] = child
            objectives[selected] = value
            violations[selected] = violation
            inequality[selected] = residuals.inequality
            equality[selected] = residuals.equality

        # The archive never supplies parents, so merge the evaluated children together.
        previous = front
        child_constraints = ConstraintValues(
            child_inequality[:completed],
            child_equality[:completed],
            constraints.inequality_tolerance,
            constraints.equality_tolerance,
        )
        archive, front = _update_archive(
            archive,
            front,
            offspring[:completed],
            values[:completed],
            child_constraints,
            None,
            0.0,
            options.archive_size_limit,
        )
        if completed < size:
            break
        change = _front_change(previous, front)
        stalled = stalled + 1 if change == 0 else 0
        feasible = violations == 0
        nondominated = np.zeros(size, dtype=bool)
        if feasible.any():
            nondominated[feasible] = nondominated_mask(objectives[feasible])
        history.append(
            DecompositionEvolutionIteration(
                iteration=iteration,
                offspring=offspring,
                offspring_objectives=values,
                front_change=change,
                stall_iterations=stalled,
                population=population,
                population_objectives=objectives,
                population_violations=violations,
                nondominated=nondominated,
                pareto_designs=archive,
                pareto_objectives=front,
                weights=weights,
                ideal_point=ideal,
                parents=parents,
                replacements=replacements,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break

    loop_status = status
    qualified = True
    excess = None
    if archive.shape[0]:
        try:
            checked = problem.evaluate_constraints(archive)
        except EvaluationBudgetExceededError:
            qualified = False
            status = OptimizationStatus.MAX_EVALUATIONS
            message += " The row budget denied the final archive check."
        else:
            keep = problem.domain_contains(archive) & checked.feasible()
            raw = np.maximum(checked.violation(), _domain_excess(problem, archive))
            if keep.any():
                excess = float(raw[keep].max())
            archive, front = archive[keep], front[keep]
    return MultiobjectiveOptimizationResult(
        problem=problem,
        pareto_designs=archive,
        pareto_objectives=front,
        status=status,
        solver_status=loop_status,
        success=False,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(subproblems=size),
        final_population=population,
        final_population_objectives=objectives,
        final_population_constraints=ConstraintValues(
            inequality,
            equality,
            constraints.inequality_tolerance,
            constraints.equality_tolerance,
        ),
        qualification_available=qualified,
        initial_feasible_design=problem.initial_design,
        history=tuple(history),
        constraint_violation=excess,
        initial_rng_state=initial_state,
    )
