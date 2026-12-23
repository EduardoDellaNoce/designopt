# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select tradeoffs by the hypervolume lost when one population member leaves.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The S metric selection evolutionary multiobjective algorithm (SMS-EMOA)
adds a single child to a fixed-size population. Uniformly drawn parents
undergo simulated binary crossover and polynomial mutation. Projection
enforces bounds and integer coordinates. The largest summed excess over
the constraint tolerances loses first when any design is infeasible.

For feasible designs, successive removal of nondominated rows defines
fronts. Only the last front competes for deletion. Each point covers the
box between its objective vector and a worse reference point. Its exclusive
contribution is the volume covered by that point alone **within that front**.
Measuring against the whole population would give every dominated point
zero contribution. Deleting the smallest contributor loses the least volume.
With exact geometry and a fixed reference the population hypervolume
cannot decrease, since deleting the child would recover the old population.

The archive contains the feasible nondominated survivors. It provides
no evidence of Pareto optimality outside this population.

References
----------
Beume, Naujoks and Emmerich (2007), SMS-EMOA: Multiobjective selection
based on dominated hypervolume, section 2.1, doi:10.1016/j.ejor.2006.08.008.

Examples
--------
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])),
...     [[0.0], [1.0]], [0.0], [1.0])
>>> options = HypervolumeEvolutionOptions(population_size=5, max_iterations=10, rng=3)
>>> result = hypervolume_evolution(problem, options=options)
>>> result.counts.objective
15
>>> np.sort(result.pareto_designs[:, 0])[[0, -1]]
array([0., 1.])
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import _domain_excess, account_evaluations, with_row_cap
from designoptpy.point.methods.multiobjective import (
    _exact_float_values,
    hypervolume_contributions,
    nondominated_mask,
)
from designoptpy.point.methods.pareto_search import (
    _front_change,
    _initial_population,
    _nondominated_ranks,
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
class HypervolumeEvolutionIteration(ParetoIteration):
    """One deletion and the surviving population.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Indices refer to the previous population followed by the child.
    The last candidate loses an exact tie. A stall means zero archive movement.

    Attributes
    ----------
    candidate_indices : IntArray
        Zero-based indices eligible for deletion, in population order.
    contributions : FloatArray | None
        Exclusive volumes in candidate order. None for a single candidate
        or a decision by constraint violation.
    reference_point : FloatArray | None
        Reference for the contributions. None when no volume was needed.
    removed_index : int
        Zero-based index of the discarded member.
    counts : EvaluationCounts
        Cumulative callback counts through this generation.
    elapsed_seconds : float
        Time from initialization through this generation, in seconds.
    """

    candidate_indices: IntArray
    contributions: FloatArray | None
    reference_point: FloatArray | None
    removed_index: int
    counts: EvaluationCounts
    elapsed_seconds: float


@dataclass(frozen=True, slots=True, eq=False)
class HypervolumeEvolutionOptions(ImmutableArrayRecord):
    """Controls for :func:`hypervolume_evolution`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    population_size : int, default=100
        Number of survivors, at least 2.
    max_iterations : int, default=1000
        Largest number of children, at least 0.
    max_evaluations : int | None, default=None
        Additional cap on objective and nonlinear constraint rows, at least 0.
        None uses only the problem budget.
    hypervolume_reference_point : FloatArray | None, default=None
        Fixed selection reference in raw units, one finite entry per objective.
        Rows outside its open box contribute zero. With None and two objectives,
        one copy of each extreme survives when possible. The coordinate maxima
        bound the interior rectangles. Otherwise None uses the combined population
        maxima plus one in each objective.
    monte_carlo_samples : int | None, default=None
        Positive sample count per comparison. None uses exact geometry.
        Tradeoff: sampling can reduce cost but miss small contributions,
        change the survivors and consume additional random draws.
    crossover_rate : float, default=0.9
        Probability of crossover per child, in [0, 1].
    mutation_rate : float | None, default=None
        Probability of mutation per coordinate, in [0, 1].
        None uses the reciprocal of the number of variables.
    crossover_index, mutation_index : float, default=15 and 20
        Finite nonnegative distribution indices. Larger indices favor
        offspring closer to their parents and shorter mutation steps.
    rng : Generator | int | None, default=None
        Generator, nonnegative seed, or None for fresh entropy.
    history_stride : int, default=1
        Keep the first, latest and every nth generation, with n at least 1.
    history_limit : int | None, default=None
        Maximum retained records, at least 1. None imposes no limit.
    stop_callback : Callable[[HypervolumeEvolutionIteration], bool] | None, default=None
        Return True after a completed generation to stop. None disables the callback.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, shape or value.
    """

    population_size: int = 100
    max_iterations: int = 1000
    max_evaluations: int | None = None
    hypervolume_reference_point: FloatArray | None = None
    monte_carlo_samples: int | None = None
    crossover_rate: float = 0.9
    mutation_rate: float | None = None
    crossover_index: float = 15.0
    mutation_index: float = 20.0
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: Callable[[HypervolumeEvolutionIteration], bool] | None = None

    def __post_init__(self) -> None:
        """Check domains and freeze the reference point."""
        _normalize_real_fields(self)
        validate_integer(self.population_size, "population_size", minimum=2)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        if self.monte_carlo_samples is not None:
            validate_integer(self.monte_carlo_samples, "monte_carlo_samples", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must lie in [0, 1].")
        if self.mutation_rate is not None and not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must lie in [0, 1].")
        for name in ("crossover_index", "mutation_index"):
            value = getattr(self, name)
            if value < 0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.hypervolume_reference_point is not None:
            point = _exact_float_values(
                self.hypervolume_reference_point, "hypervolume_reference_point"
            )
            if point.ndim != 1 or point.size < 2 or not np.all(np.isfinite(point)):
                raise ValueError("hypervolume_reference_point must be a finite objective vector.")
            object.__setattr__(self, "hypervolume_reference_point", point)
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


def hypervolume_evolution(
    problem: OptimizationProblem, *, options: HypervolumeEvolutionOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Approximate the feasible front with one child and one deletion per generation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Exact contributions are inexpensive for two objectives. Their cost grows
    quickly for four or more. See the module docstring for the selection rule.

    Parameters
    ----------
    problem : OptimizationProblem
        Minimize at least two finite objectives over finite bounds with finite
        widths. Initial rows must fit the population. Constraints and integer
        coordinates are optional.
    options : HypervolumeEvolutionOptions | None
        None uses the default controls.

    Returns
    -------
    MultiobjectiveOptimizationResult
        Last completed population and its checked nondominated archive.
        The run stops at a limit or callback without a convergence claim.
        NUMERICAL_ERROR keeps the previous population if the selection
        reference, contribution or constraint sum is unavailable.

    Raises
    ------
    ValueError
        Bounds, initial population, reference width or objective rows are invalid.
    """
    options = HypervolumeEvolutionOptions() if options is None else options
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(problem.bounds.width)):
            raise ValueError("hypervolume_evolution requires finite bounds and widths.")
    if len(problem.initial_design) > options.population_size:
        raise ValueError("initial designs cannot exceed population_size.")
    if options.max_evaluations is None:
        return _hypervolume_evolution(problem, options=options)
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_hypervolume_evolution(capped, options=options), problem=problem)


def _child(
    problem: OptimizationProblem,
    population: FloatArray,
    options: HypervolumeEvolutionOptions,
    rng: Generator,
) -> FloatArray:
    """Draw one child by bounded simulated binary crossover and polynomial mutation."""
    first, second = population[rng.choice(len(population), 2, replace=False)]
    child = first.copy()
    lower, upper = problem.bounds.lower, problem.bounds.upper
    if rng.random() < options.crossover_rate:
        # Draw one side of the parent midpoint. Truncate the distribution of
        # the spread factor at the bound on that side before inverting it.
        power = options.crossover_index + 1
        for j in np.flatnonzero((first != second) & (rng.random(len(child)) < 0.5)):
            left, right = sorted((float(first[j]), float(second[j])))
            gap = right - left
            towards_left = rng.random() < 0.5
            room = left - float(lower[j]) if towards_left else float(upper[j]) - right
            inverse_limit = 1 / (1 + 2 * (room / gap))
            draw = rng.random() * (2 - inverse_limit**power)
            spread = (draw if draw <= 1 else 1 / (2 - draw)) ** (1 / power)
            shift = (spread - 1) * 0.5 * gap
            child[j] = left - shift if towards_left else right + shift

    rate = options.mutation_rate if options.mutation_rate is not None else 1 / len(child)
    power = options.mutation_index + 1
    widths = problem.bounds.width
    for j in np.flatnonzero((widths > 0) & (rng.random(len(child)) < rate)):
        # The available fraction of the interval truncates the polynomial tail.
        direction = -1 if rng.random() < 0.5 else 1
        bound = lower[j] if direction < 0 else upper[j]
        fraction = abs(bound - child[j]) / widths[j]
        tail = max(0.0, 1 - fraction) ** power
        step = 1 - (tail + (1 - tail) * rng.random()) ** (1 / power)
        child[j] += direction * step * widths[j]
    return problem.project(child)


def _deletion_candidates(
    objectives: FloatArray,
    constraints: ConstraintValues,
    options: HypervolumeEvolutionOptions,
    rng: Generator,
) -> tuple[IntArray, FloatArray | None, FloatArray | None]:
    """Return eligible indices, their exclusive volumes and the selection reference."""
    if not np.all(constraints.feasible()):
        with np.errstate(over="ignore"):
            excess = constraints.total_violation(None)
        if not np.all(np.isfinite(excess)):
            raise FloatingPointError("The sum of constraint violations exceeds float64 range.")
        return np.flatnonzero(excess == excess.max()), None, None

    ranks = _nondominated_ranks(objectives, 0.0)
    worst = np.flatnonzero(ranks == ranks.max())
    if worst.size == 1:
        return worst, None, None

    front = objectives[worst]
    reference = options.hypervolume_reference_point
    eligible = np.ones(len(worst), dtype=bool)
    if reference is None:
        if front.shape[1] == 2 and len(front) > 2:
            # At the two maxima the extreme boxes have zero area, and the
            # interior exclusive rectangles have their full neighbor gaps.
            eligible[front.argmin(axis=0)] = False
            if np.count_nonzero(eligible) == 1:
                return worst[eligible], None, None
            reference = front.max(axis=0)
        else:
            maxima = objectives.max(axis=0)
            reference = maxima + 1.0
            if np.any(reference <= maxima):
                raise FloatingPointError("The unit reference margin is unavailable in float64.")

    volumes = hypervolume_contributions(
        front,
        reference,
        monte_carlo_samples=options.monte_carlo_samples,
        rng=rng if options.monte_carlo_samples is not None else None,
    )
    if volumes is None or not np.all(np.isfinite(volumes)):
        raise FloatingPointError("Exclusive hypervolume contributions are unavailable.")
    return worst[eligible], volumes[eligible], reference


def _archive(
    designs: FloatArray, objectives: FloatArray, constraints: ConstraintValues
) -> tuple[BoolArray, FloatArray, FloatArray]:
    """Keep distinct feasible nondominated observations in survivor order."""
    mask = constraints.feasible()
    mask[mask] = nondominated_mask(objectives[mask])
    indices = np.flatnonzero(mask)
    observations = np.hstack((designs[indices], objectives[indices]))
    _, first = np.unique(observations, axis=0, return_index=True)
    keep = indices[np.sort(first)]
    return mask, designs[keep], objectives[keep]


@account_evaluations
def _hypervolume_evolution(
    problem: OptimizationProblem, *, options: HypervolumeEvolutionOptions
) -> MultiobjectiveOptimizationResult:
    """Evolve under the effective callback budget and recheck the final archive."""
    start = perf_counter()
    rng = np.random.default_rng(options.rng)
    initial_state = deepcopy(rng.bit_generator.state)
    population = _initial_population(problem, options.population_size, rng)
    try:
        objectives = _objective_values(problem, population)
        if objectives.shape[1] < 2:
            raise ValueError("hypervolume_evolution requires at least two objective columns.")
        reference = options.hypervolume_reference_point
        if reference is not None and reference.size != objectives.shape[1]:
            raise ValueError("hypervolume_reference_point requires one value per objective.")
        constraints = problem.evaluate_constraints(population)
    except EvaluationBudgetExceededError as error:
        return MultiobjectiveOptimizationResult(
            problem=problem,
            pareto_designs=np.empty((0, problem.bounds.dimension)),
            pareto_objectives=np.empty((0, 0)),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message=f"The budget denied the initial {error.callback_kind} batch.",
            n_iterations=0,
            counts=EvaluationCounts(),
            final_population=population,
            final_population_objectives=np.empty((len(population), 0)),
            final_population_constraints=None,
            qualification_available=False,
            initial_feasible_design=problem.initial_design,
            initial_rng_state=initial_state,
        )

    _, designs, front = _archive(population, objectives, constraints)
    history: list[HypervolumeEvolutionIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum generations reached."
    callbacks = problem.constraints.callback_count if problem.constraints is not None else 0
    stall = 0
    for iteration in range(1, options.max_iterations + 1):
        child = _child(problem, population, options, rng)
        try:
            values = _objective_values(problem, child)
            if values.shape[1] != objectives.shape[1]:
                raise ValueError("objective column count changed between evaluations.")
            residuals = problem.evaluate_constraints(child)
        except EvaluationBudgetExceededError as error:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = f"The budget denied the child's {error.callback_kind} evaluation."
            break

        combined = np.vstack((population, child))
        combined_values = np.vstack((objectives, values))
        combined_constraints = ConstraintValues(
            np.vstack((constraints.inequality, residuals.inequality)),
            np.vstack((constraints.equality, residuals.equality)),
            constraints.inequality_tolerance,
            constraints.equality_tolerance,
        )
        try:
            candidates, volumes, reference = _deletion_candidates(
                combined_values, combined_constraints, options, rng
            )
        except FloatingPointError as error:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = str(error)
            break
        # Remove the latest tied row, preserving an equally good parent.
        tied = candidates if volumes is None else candidates[volumes == volumes.min()]
        removed = int(tied[-1])
        keep = np.arange(len(combined)) != removed
        population = combined[keep]
        objectives = combined_values[keep]
        constraints = ConstraintValues(
            combined_constraints.inequality[keep],
            combined_constraints.equality[keep],
            constraints.inequality_tolerance,
            constraints.equality_tolerance,
        )

        previous = front
        mask, designs, front = _archive(population, objectives, constraints)
        change = _front_change(previous, front)
        stall = stall + 1 if change == 0 else 0
        rows = options.population_size + iteration
        history.append(
            HypervolumeEvolutionIteration(
                iteration=iteration,
                offspring=child,
                offspring_objectives=values,
                front_change=change,
                stall_iterations=stall,
                population=population,
                population_objectives=objectives,
                population_violations=constraints.total_violation(None),
                nondominated=mask,
                pareto_designs=designs,
                pareto_objectives=front,
                candidate_indices=candidates,
                contributions=volumes,
                reference_point=reference,
                removed_index=removed,
                counts=EvaluationCounts(
                    objective=rows,
                    constraints=rows * callbacks,
                    objective_batches=1 + iteration,
                    constraint_batches=(1 + iteration) * callbacks,
                ),
                elapsed_seconds=perf_counter() - start,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break

    solver_status = status
    qualified = True
    violation = None
    if len(designs):
        try:
            check = problem.evaluate_constraints(designs)
        except EvaluationBudgetExceededError:
            qualified = False
            status = OptimizationStatus.MAX_EVALUATIONS
            message += " The budget denied the final archive check."
        else:
            valid = check.feasible() & problem.domain_contains(designs)
            if np.any(valid):
                raw = np.maximum(check.violation(), _domain_excess(problem, designs))
                violation = float(raw[valid].max())
            designs, front = designs[valid], front[valid]

    return MultiobjectiveOptimizationResult(
        problem=problem,
        pareto_designs=designs,
        pareto_objectives=front,
        status=status,
        solver_status=solver_status,
        success=False,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(),
        final_population=population,
        final_population_objectives=objectives,
        final_population_constraints=constraints,
        qualification_available=qualified,
        initial_feasible_design=problem.initial_design,
        history=tuple(history),
        constraint_violation=violation,
        initial_rng_state=initial_state,
    )
