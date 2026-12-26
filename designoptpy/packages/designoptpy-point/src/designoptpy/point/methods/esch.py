# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evolutionary strategy with Cauchy distribution (ESCH) for a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

ESCH searches without derivatives. Supplied designs seed the population.
Independent Cauchy draws fill its remaining rows. Each coordinate distribution
has its center at the interval midpoint and is truncated to that interval.
The Cauchy tails allow draws far from the center. Integer intervals use their
first and last admissible integers as endpoints. Draws round to the nearest
integer there, with ties to even.

Each offspring draws two parents uniformly with replacement. Single-point
recombination copies a nonempty prefix from the first and the rest from the
second. A cut at the end copies the first parent. Mutation replaces a random
free coordinate of a random offspring with a fresh bounded Cauchy draw.
Every offspring is eligible. Repeated draws can overwrite a previous mutation.
This replacement can introduce values that no parent carries.

Elitist selection keeps the best rows from the parents and evaluated offspring
together. Finite merits rank ahead of rejected observations. Feasible-first
selection minimizes the largest tolerance-adjusted constraint excess, then
the objective. Scalar-merit selection uses only the configured merit and can
prefer an infeasible design. Ties keep earlier rows, with parents first.
The best observation gives no stationarity or global optimality certificate.

References
----------
Arnoud, Guvenen and Kleineberg (2022), Benchmarking Global Optimizers,
Appendix A.3, describes the strategy of da Silva Santos and coauthors.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 2)**2, [[0], [4]], [0], [4], integer_variables=[0])
>>> options = EschOptions(population_size=2, mutation_count=20, max_iterations=1, rng=3)
>>> result = esch(problem, options=options)
>>> result.point.tolist()
[2.0]
>>> result.history[0].mutation_indices.shape
(20, 2)
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import (
    _denied_initial_population_result,
    _evaluate_batch,
    _population_result,
    _selection_excess,
)
from designoptpy.point.options import (
    ConstraintSelection,
    _validate_constraint_selection,
    _validate_rng,
)
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class EschOptions(ImmutableArrayRecord):
    """Controls for :func:`esch`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    population_size : int, default=40
        Parents retained per generation, at least 2 and enough for all supplied designs.
        Tradeoff: fewer parents cost less to initialize but can lose diversity.
    offspring_count : int, default=60
        Offspring per generation, at least 1.
        Tradeoff: fewer offspring cost less to evaluate but explore fewer combinations.
    mutation_count : int | None, default=None
        Replacement draws per generation, at least 0. None uses
        ``ceil(offspring_count * d / 10)`` for d free coordinates.
        Zero restricts the search to combinations of initial coordinate values.
    cauchy_scale : float, default=0.1
        Finite positive Cauchy scale as a fraction of each admissible interval width.
        A smaller scale concentrates draws near the midpoint.
    max_iterations : int, default=200
        Maximum generations after initialization, at least 0.
    max_evaluations : int, default=100000
        Combined objective and nonlinear constraint row limit, at least 0.
        The last batch uses only the prefix that fits complete observations.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Ranking rule described in the module.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization. Constraint merit terms require scalar-merit selection.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative seed, or None for fresh entropy.
    history_stride : int, default=1
        Keep the first, latest and every nth generation, with n at least 1.
    history_limit : int | None, default=None
        Positive limit on recent retained records. None keeps all selected records.
    retain_evaluations : bool, default=False
        Keep merit decompositions for the initial population and survivors.
        Tradeoff: this uses more memory and evaluates diagnostic merit terms.
    stop_callback : StopCallback | None, default=None
        Receives each selection, including a partial generation. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    population_size: int = 40
    offspring_count: int = 60
    mutation_count: int | None = None
    cauchy_scale: float = 0.1
    max_iterations: int = 200
    max_evaluations: int = 100_000
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check field domains and normalize the selection rule."""
        _normalize_real_fields(self)
        validate_integer(self.population_size, "population_size", minimum=2)
        validate_integer(self.offspring_count, "offspring_count", minimum=1)
        if self.mutation_count is not None:
            validate_integer(self.mutation_count, "mutation_count", minimum=0)
        if not 0.0 < self.cauchy_scale < np.inf:
            raise ValueError("cauchy_scale must be finite and positive.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        _validate_rng(self.rng)
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class EschIteration(PopulationIteration):
    """One generation from parent selection through survival.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    All indices are zero-based. The record covers only the m evaluated offspring,
    even when the row cap cuts a generation short.

    Attributes
    ----------
    parent_indices : IntArray, shape (m, 2)
        Pairs of row indices into ``starting_population``.
    crossover_points : IntArray, shape (m,)
        Number of leading coordinates copied from each first parent.
    offspring : FloatArray, shape (m, n_variables)
        Designs after crossover and before mutation.
    mutation_indices : IntArray, shape (k, 2)
        Offspring row and coordinate of each replacement, in draw order.
    mutation_values : FloatArray, shape (k,)
        Replacement values after integer projection. The last draw at each pair wins.
    mutated : FloatArray, shape (m, n_variables)
        Evaluated designs after all replacements.
    offspring_objectives, offspring_constraint_excess : FloatArray, shape (m,)
        Merit and selection excess of each row of ``mutated``.
    survivor_indices : IntArray, shape (population_size,)
        Rows of ``vstack((starting_population, mutated))`` kept in rank order.
    """

    parent_indices: IntArray
    crossover_points: IntArray
    offspring: FloatArray
    mutation_indices: IntArray
    mutation_values: FloatArray
    mutated: FloatArray
    offspring_objectives: FloatArray
    offspring_constraint_excess: FloatArray
    survivor_indices: IntArray


def _bounded_cauchy(rng: Generator, scale: float, shape: tuple[int, ...]) -> FloatArray:
    """Invert the truncated Cauchy distribution on the unit interval."""
    # A Cauchy variable is the tangent of a uniform angle. Restricting that
    # angle avoids rejection sampling and puts no excess mass at either bound.
    limit = np.arctan2(0.5, scale)
    angle = (2 * rng.random(shape) - 1) * limit
    return np.asarray(np.clip(0.5 + scale * np.tan(angle), 0.0, 1.0), dtype=np.float64)


def esch(
    problem: OptimizationProblem, *, options: EschOptions | None = None
) -> PopulationOptimizationResult:
    """Minimize a scalar objective with single-point crossover and Cauchy mutation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Box with finite bounds and widths. Integer variables and constraints are optional.
        Supplied designs fill the first parent rows.
    options : EschOptions | None
        None uses ``EschOptions()``.

    Returns
    -------
    PopulationOptimizationResult
        Best observation and its constraint witness. Each selection counts as a generation.
        The run stops at a budget limit, a callback request or an initial population
        without a finite merit. A fixed domain gives EVALUATIONS_COMPLETED if its
        finite observation finishes below the row cap. No stop certifies optimality.

    Raises
    ------
    ValueError
        A bound or width is nonfinite, the initial designs exceed ``population_size``,
        or a callback violates its contract.
    """
    controls = EschOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_run(capped, options=controls), problem=problem)


@account_evaluations
def _run(problem: OptimizationProblem, *, options: EschOptions) -> PopulationOptimizationResult:
    """Preserve the accepted observation through each parent-plus-offspring selection."""
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(problem.bounds.width)):
            raise ValueError("ESCH requires finite bounds and widths.")
    if len(problem.initial_design) > options.population_size:
        raise ValueError("The initial population cannot exceed population_size.")
    lower = problem.project(problem.bounds.lower)[0]
    upper = problem.project(problem.bounds.upper)[0]
    width = upper - lower
    free = np.flatnonzero(width)
    dimension = len(lower)
    integer = np.zeros(dimension, dtype=bool)
    if problem.has_integer_variables:
        integer[problem.integer_variables] = True
    rng = np.random.default_rng(options.rng)
    initial_state = deepcopy(rng.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    cost = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    remaining = budget.total // cost

    # Even a denied first observation identifies the planned starting design.
    size = min(options.population_size, max(1, remaining)) if len(free) else 1
    supplied = problem.initial_design[:size]
    unit = _bounded_cauchy(rng, options.cauchy_scale, (size - len(supplied), dimension))
    initial = problem.project(np.vstack((supplied, lower + width * unit)))
    status: OptimizationStatus | None = None
    if remaining == 0:
        initial_values = np.array([np.nan])
        initial_records = None
        excess = np.zeros(1)
        best, witness = 0, None
        status = OptimizationStatus.MAX_EVALUATIONS
    else:
        try:
            initial_values, constraints, initial_records = _evaluate_batch(
                evaluator,
                initial,
                skip_infeasible_objectives=False,
                retain_evaluations=options.retain_evaluations,
            )
        except EvaluationBudgetExceededError as error:
            return _denied_initial_population_result(
                problem, initial, error, evaluator, initial_state
            )
        remaining -= size
        excess = _selection_excess(constraints, options.constraint_selection)
        best = int(np.lexsort((initial_values, excess, ~np.isfinite(initial_values)))[0])
        witness = constraints.row(best)
        if not remaining and (len(free) or budget.total == cost):
            status = OptimizationStatus.MAX_EVALUATIONS
        elif not np.isfinite(initial_values[best]):
            status = OptimizationStatus.NO_FINITE_CANDIDATE
        elif not len(free):
            status = OptimizationStatus.EVALUATIONS_COMPLETED
    population, values, records = initial, initial_values, initial_records
    initial_best = best
    history: list[EschIteration] = []

    count = options.offspring_count
    mutations = options.mutation_count
    if mutations is None:
        mutations = (count * len(free) + 9) // 10
    for iteration in range(1, options.max_iterations + 1):
        if status is not None:
            break
        # Draw the complete plan before taking its affordable prefix. A smaller
        # row cap then preserves the same trials for the same random stream.
        admitted = min(count, remaining)
        parents = rng.integers(size, size=(count, 2))[:admitted]
        cuts = rng.integers(1, dimension + 1, size=count)[:admitted]
        offspring = np.where(
            np.arange(dimension) < cuts[:, None],
            population[parents[:, 0]],
            population[parents[:, 1]],
        )
        rows = rng.integers(count, size=mutations)
        columns = rng.choice(free, size=mutations)
        draws = _bounded_cauchy(rng, options.cauchy_scale, (mutations,))
        keep = rows < admitted
        rows, columns = rows[keep], columns[keep]
        replacements = lower[columns] + width[columns] * draws[keep]
        replacements = np.clip(replacements, lower[columns], upper[columns])
        replacements[integer[columns]] = np.rint(replacements[integer[columns]])
        mutated = offspring.copy()
        # Repeated coordinates take the last draw in the recorded order.
        for row, column, value in zip(rows, columns, replacements, strict=True):
            mutated[row, column] = value
        try:
            child_values, constraints, child_records = _evaluate_batch(
                evaluator,
                mutated,
                skip_infeasible_objectives=False,
                retain_evaluations=options.retain_evaluations,
            )
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        remaining -= admitted
        child_excess = _selection_excess(constraints, options.constraint_selection)
        starting = population
        combined_values = np.concatenate((values, child_values))
        combined_excess = np.concatenate((excess, child_excess))
        rejected = ~np.isfinite(combined_values)
        survivors = np.lexsort((combined_values, combined_excess, rejected))[:size]
        population = np.vstack((starting, mutated))[survivors]
        values, excess = combined_values[survivors], combined_excess[survivors]
        if records is not None and child_records is not None:
            combined_records = records + child_records
            records = [combined_records[i] for i in survivors]
        best = 0
        if survivors[best] >= size:
            witness = constraints.row(int(survivors[best]) - size)
        history.append(
            EschIteration(
                iteration=iteration,
                point=population[best],
                objective_value=float(values[best]),
                evaluation=None if records is None else records[best],
                starting_population=starting,
                population=population,
                population_objectives=values,
                population_constraint_excess=excess,
                population_evaluations=None if records is None else tuple(records),
                parent_indices=parents,
                crossover_points=cuts,
                offspring=offspring,
                mutation_indices=np.column_stack((rows, columns)),
                mutation_values=replacements,
                mutated=mutated,
                offspring_objectives=child_values,
                offspring_constraint_excess=child_excess,
                survivor_indices=survivors,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
        elif not remaining:
            status = OptimizationStatus.MAX_EVALUATIONS

    result = _population_result(
        problem,
        population[best],
        float(values[best]),
        status or OptimizationStatus.MAX_ITERATIONS,
        evaluator,
        initial[initial_best],
        float(initial_values[initial_best]),
        history,
        initial,
        initial_values,
        population,
        values,
        initial_state,
        initial_population_evaluations=initial_records,
        final_evaluation=None if records is None else records[best],
    )
    message = result.message
    if status is OptimizationStatus.MAX_EVALUATIONS:
        message = "The remaining callback rows cannot cover another complete observation."
    elif status is OptimizationStatus.NO_FINITE_CANDIDATE:
        message = "No initial design has a finite merit."
    return replace(result, final_constraints=witness, message=message)
