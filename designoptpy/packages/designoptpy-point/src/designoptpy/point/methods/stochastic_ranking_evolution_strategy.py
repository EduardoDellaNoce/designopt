# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stochastic ranking evolution strategy (SRES) and its improved variant (ISRES).

Runarsson and Yao (2000, doi:10.1109/4235.873238) separate two decisions.
The best feasible observation is the solution to keep. Infeasible designs with
promising objective values can still become parents for the next generation.

Feasible-first selection always prefers a feasible design. Scalar-merit selection
compares a single score that can include a constraint penalty. Stochastic ranking
instead shuffles the population and compares neighbors in successive bubble sort
passes. Two feasible neighbors compete on objective. Otherwise a fresh random draw
selects objective or constraint violation. The violation is the Euclidean norm of
the excesses beyond the column tolerances. It gives the same order as the sum of
squares. Constraint scaling still matters. Objectives must exist outside the
feasible region.

In the (mu, lambda) strategy, the first mu ranked designs produce lambda offspring.
Only offspring compete for parenthood in the next generation. Each design carries
a Gaussian step size per coordinate, initially the box width divided by the square
root of the free dimension. A log-normal multiplier combines a shared normal draw
with independent coordinate draws. Selection thus adapts both designs and scales.

SRES averages each step size with that of a random parent before mutation.
ISRES (Runarsson and Yao, 2005, doi:10.1109/TSMCC.2004.841906) smooths step sizes
along each lineage. It also gives each parent except the last a differential trial.
The direction from the next parent to the first ranked parent can follow a slanted
feasible region. Outside the box, a coordinate gets fresh Gaussian trials, then
falls back to its parent. Fixed coordinates never move.

Neither the ranking nor the best observation certifies a global minimum.

Examples
--------
>>> from designoptpy.point import NonlinearConstraints, OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: x[:, 0] ** 2, [1.0], [-2.0], [2.0],
...     constraints=NonlinearConstraints(inequality=lambda x: 0.5 - x[:, 0]),
... )
>>> options = StochasticRankingEvolutionStrategyOptions(
...     population_size=40, max_iterations=30, rng=3,
... )
>>> result = stochastic_ranking_evolution_strategy(problem, options=options)
>>> result.feasible and bool(abs(result.point[0] - 0.5) < 0.01)
True
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import (
    _best_index,
    _denied_initial_population_result,
    _evaluate_batch,
    _initialize_population,
    _population_result,
)
from designoptpy.point.options import _validate_constraint_selection, _validate_rng
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class StochasticRankingEvolutionStrategyOptions(ImmutableArrayRecord):
    """Controls for :func:`stochastic_ranking_evolution_strategy`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    variant : {"isres", "sres"}, default="isres"
        Improved strategy with differential variation or original strategy.
    population_size : int, default=200
        Number of offspring (lambda), at least 3.
    parent_count : int | None, default=None
        Number of selected parents (mu), at least 2 and below population_size.
        None uses max(2, floor(lambda / 7)). Only finite objectives can supply parents.
    objective_probability : float, default=0.45
        Probability in [0, 1] of comparing objectives when either neighbor is infeasible.
        Values below one half favor lower violation.
    max_iterations : int, default=200
        Maximum number of generations after initialization, at least 0.
    max_evaluations : int | None, default=None
        Cap on objective and nonlinear constraint rows together, at least 0.
        None applies only the problem budget. Each generation uses full population batches.
    history_stride : int, default=1
        Keep the first, the latest and every nth generation, n at least 1.
    history_limit : int | None, default=None
        Maximum number of recent records, at least 1. None keeps all selected records.
    retain_evaluations : bool, default=False
        Store the objective decomposition for each retained observation.
        Tradeoff: this uses more memory and computes the penalty terms for each row.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization. Constraint merit terms are incompatible with this ranking.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative seed, or None for operating-system entropy.
    stop_callback : StopCallback | None, default=None
        Called after each complete generation. True requests an early stop.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type, value or combination.
    """

    variant: Literal["isres", "sres"] = "isres"
    population_size: int = 200
    parent_count: int | None = None
    objective_probability: float = 0.45
    max_iterations: int = 200
    max_evaluations: int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields and canonicalize the variant name."""
        _normalize_real_fields(self)
        validate_integer(self.population_size, "population_size", minimum=3)
        if self.parent_count is not None:
            validate_integer(self.parent_count, "parent_count", minimum=2)
            if self.parent_count >= self.population_size:
                raise ValueError("parent_count must be smaller than population_size.")
        if not 0.0 <= self.objective_probability <= 1.0:
            raise ValueError("objective_probability must lie in [0, 1].")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        object.__setattr__(
            self, "variant", parse_choice(self.variant, ("isres", "sres"), name="variant")
        )
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        try:
            _validate_constraint_selection("feasible-first", self.evaluation)
        except ValueError as error:
            raise ValueError(
                "Stochastic ranking requires evaluation without merit terms."
            ) from error
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StochasticRankingEvolutionStrategyIteration(PopulationIteration):
    """Selected parents and the offspring they produced.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    selected_indices : IntArray
        Rows of ``starting_population`` in rank order, one per parent.
    step_sizes : FloatArray
        Inherited step sizes after adaptation, same shape and units as ``population``.
    ranking_violation : FloatArray
        Euclidean norm of the constraint excesses for each offspring.
    """

    selected_indices: IntArray
    step_sizes: FloatArray
    ranking_violation: FloatArray


def _rank(
    values: FloatArray, violation: FloatArray, probability: float, rng: Generator
) -> IntArray:
    """Rank available rows by stochastic bubble sort, with at most one pass per row."""
    order = rng.permutation(np.flatnonzero(np.isfinite(values)))
    if probability == 1.0 or not np.any(violation[order]):
        return order[np.argsort(values[order], kind="stable")]

    # Lists avoid NumPy scalar conversions inside the quadratic comparison loop.
    indices = order.tolist()
    objective = values.tolist()
    excess = violation.tolist()
    for _ in range(len(indices)):
        swapped = False
        for j, draw in enumerate(rng.random(len(indices) - 1).tolist()):
            left, right = indices[j], indices[j + 1]
            both_feasible = excess[left] == excess[right] == 0.0
            scores = objective if both_feasible or draw < probability else excess
            if scores[left] > scores[right]:
                indices[j], indices[j + 1] = right, left
                swapped = True
        if not swapped:
            break
    return np.asarray(indices, dtype=np.int64)


def _offspring(
    problem: OptimizationProblem,
    population: FloatArray,
    scales: FloatArray,
    selected: IntArray,
    maximum: FloatArray,
    variant: Literal["sres", "isres"],
    rng: Generator,
) -> tuple[FloatArray, FloatArray]:
    """Replicate parents cyclically, adapt step sizes and retry out-of-box coordinates."""
    parents = selected[np.arange(len(population)) % len(selected)]
    origins = population[parents]
    inherited = scales[parents]
    differential = len(selected) - 1 if variant == "isres" else 0
    base = inherited[differential:]
    if variant == "sres":
        partners = rng.choice(selected, size=base.shape)
        other = scales[partners, np.arange(base.shape[1])]
        base = base + 0.5 * (other - base)

    dimension = int(np.count_nonzero(problem.bounds.lower < problem.bounds.upper))
    shared = rng.standard_normal((len(base), 1)) / np.sqrt(2 * dimension)
    local = rng.standard_normal(base.shape) / np.sqrt(2 * np.sqrt(dimension))
    with np.errstate(over="ignore"):
        trial = inherited.copy()
        trial[differential:] = np.minimum(base * np.exp(shared + local), maximum)
        children = origins.copy()
        children[differential:] += trial[differential:] * rng.standard_normal(base.shape)
        if variant == "isres":
            children[:differential] += 0.85 * (origins[0] - origins[1 : differential + 1])

        for _ in range(10):
            outside = (children < problem.bounds.lower) | (children > problem.bounds.upper)
            if not np.any(outside):
                break
            children[outside] = origins[outside] + trial[outside] * rng.standard_normal(
                np.count_nonzero(outside)
            )
        else:
            outside = (children < problem.bounds.lower) | (children > problem.bounds.upper)
            children[outside] = origins[outside]
    # Smoothing affects future generations. Differential trials keep their parent scales.
    if variant == "isres":
        trial[differential:] = base + 0.2 * (trial[differential:] - base)
    return children, trial


def _violations(constraints: ConstraintValues) -> tuple[FloatArray, FloatArray]:
    """Return the norm for ranking and the largest excess for population diagnostics."""
    with np.errstate(over="ignore"):
        excess = np.concatenate(constraints._excesses(None), axis=1)
        # hypot avoids overflow from squaring large, representable excesses.
        norm = np.hypot.reduce(excess, axis=1, initial=0.0)
    if not np.all(np.isfinite(norm)):
        raise ValueError("The constraint violation norm must fit in float64.")
    return np.asarray(norm, dtype=np.float64), np.max(excess, axis=1, initial=0.0)


def stochastic_ranking_evolution_strategy(
    problem: OptimizationProblem,
    *,
    options: StochasticRankingEvolutionStrategyOptions | None = None,
) -> PopulationOptimizationResult:
    """Minimize a constrained objective in a finite continuous box by stochastic ranking.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with finite bounds and widths. The initial designs seed
        the population. Uniform draws fill the remaining rows.
    options : StochasticRankingEvolutionStrategyOptions | None, default=None
        Search controls. None uses the defaults.

    Returns
    -------
    PopulationOptimizationResult
        Best finite feasible observation or, before feasibility, the least violation
        with objective as tie breaker. The result keeps its constraint witness.
        A fixed box gives EVALUATIONS_COMPLETED if its one observation finishes below
        the row cap, or MAX_EVALUATIONS at the cap. A generation without a finite objective
        gives NO_FINITE_CANDIDATE. Otherwise a limit or the callback ends the run.

    Raises
    ------
    ValueError
        Integer variables, nonfinite bounds or widths, too many initial rows,
        invalid callback data or a violation norm outside the float64 range.
    """
    options = StochasticRankingEvolutionStrategyOptions() if options is None else options
    if options.max_evaluations is None:
        return _run(problem, options=options)
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_run(capped, options=options), problem=problem)


@account_evaluations
def _run(
    problem: OptimizationProblem, *, options: StochasticRankingEvolutionStrategyOptions
) -> PopulationOptimizationResult:
    """Keep the incumbent and its observation apart from parent selection."""
    problem.require_continuous("stochastic_ranking_evolution_strategy")
    with np.errstate(over="ignore"):
        width = problem.bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("Stochastic ranking requires finite bounds and widths.")
    if len(problem.initial_design) > options.population_size:
        raise ValueError("The initial population cannot exceed population_size.")
    dimension = int(np.count_nonzero(width))
    rng = np.random.default_rng(options.rng)
    state = copy.deepcopy(rng.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    initial = (
        _initialize_population(problem, options.population_size, rng, None, {})
        if dimension
        else problem.bounds.lower[None, :]
    )
    try:
        initial_values, constraints, initial_records = _evaluate_batch(
            evaluator,
            initial,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )
    except EvaluationBudgetExceededError as error:
        return _denied_initial_population_result(problem, initial, error, evaluator, state)

    population, values = initial, initial_values
    violation, _ = _violations(constraints)
    best = _best_index(values, np.where(np.isfinite(values), violation, np.inf))
    best_point = initial[best]
    best_value = float(values[best])
    best_violation = float(violation[best])
    witness = constraints.row(best)
    record = None if initial_records is None else initial_records[best]
    history: list[StochasticRankingEvolutionStrategyIteration] = []
    count = options.parent_count or max(2, options.population_size // 7)
    maximum = width / np.sqrt(max(1, dimension))
    sizes = np.broadcast_to(maximum, initial.shape)
    status: OptimizationStatus | None = None
    budget = problem.evaluation_budget
    used = evaluator.objective_evaluations + evaluator.constraint_evaluations
    if not dimension and budget is not None and used == budget.total:
        status = OptimizationStatus.MAX_EVALUATIONS
    elif not np.isfinite(best_value):
        status = OptimizationStatus.NO_FINITE_CANDIDATE
    elif not dimension:
        status = OptimizationStatus.EVALUATIONS_COMPLETED
    for iteration in range(1, options.max_iterations + 1):
        if status is not None:
            break
        selected = _rank(values, violation, options.objective_probability, rng)[:count]
        offspring, sizes = _offspring(
            problem, population, sizes, selected, maximum, options.variant, rng
        )
        try:
            values, constraints, records = _evaluate_batch(
                evaluator,
                offspring,
                skip_infeasible_objectives=False,
                retain_evaluations=options.retain_evaluations,
            )
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        violation, excess = _violations(constraints)
        candidate = _best_index(values, np.where(np.isfinite(values), violation, np.inf))
        if np.isfinite(values[candidate]) and (violation[candidate], values[candidate]) < (
            best_violation,
            best_value,
        ):
            best_point = offspring[candidate]
            best_value = float(values[candidate])
            best_violation = float(violation[candidate])
            witness = constraints.row(candidate)
            record = None if records is None else records[candidate]
        history.append(
            StochasticRankingEvolutionStrategyIteration(
                iteration=iteration,
                point=best_point,
                objective_value=best_value,
                evaluation=record,
                starting_population=population,
                population=offspring,
                population_objectives=values,
                population_constraint_excess=excess,
                population_evaluations=None if records is None else tuple(records),
                selected_indices=selected,
                step_sizes=sizes,
                ranking_violation=violation,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        population = offspring
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if not np.isfinite(values[candidate]):
            status = OptimizationStatus.NO_FINITE_CANDIDATE
            break

    result = _population_result(
        problem,
        best_point,
        best_value,
        status or OptimizationStatus.MAX_ITERATIONS,
        evaluator,
        initial[best],
        float(initial_values[best]),
        history,
        initial,
        initial_values,
        population,
        values,
        state,
        initial_population_evaluations=initial_records,
        final_evaluation=record,
    )
    if not dimension and status is OptimizationStatus.MAX_EVALUATIONS:
        return replace(
            result, final_constraints=witness, message="The only design used the remaining rows."
        )
    if status is OptimizationStatus.NO_FINITE_CANDIDATE:
        return replace(
            result,
            final_constraints=witness,
            message="No current population member has a finite objective for ranking.",
        )
    return replace(result, final_constraints=witness)
