# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Artificial bee colony search for a scalar minimum in a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

A food source is a design. The colony alternates between improving all sources,
spending extra trials on promising sources, and exploring new regions.

1. Each employed bee proposes a neighbor of its source i. It picks a different
   source k and a free coordinate j uniformly. The new coordinate is
   ``x[i,j] + phi * (x[i,j] - x[k,j])``, with phi uniform on [-1, 1].
   The difference sets the step scale. Projection clips the trial to the bounds
   and rounds integer variables. An unchanged trial still costs an evaluation.
2. Onlookers sample sources with replacement and propose neighbors by the same
   rule. Each phase uses one snapshot of the population for its batch of trials.
   Trials compete in draw order, so several onlookers can improve the same source.
3. A strict improvement resets the source's failure count. Every other trial adds
   one failure. If the largest count reaches the limit, one scout replaces that
   source with a projected uniform draw. The best observation survives separately.

Feasible-first selection compares the largest tolerance-adjusted constraint excess,
then the objective. Scalar-merit selection compares only the evaluator's merit.
For merit f, fitness is 1/(1+f) for nonnegative f and 1-f otherwise. With no
positive selection excess, onlooker probabilities are proportional to fitness.
For a mixed population, feasible sources get weight 1 plus their share of feasible
fitness. Infeasible sources get 1 minus their share of total excess. This adapts
Karaboga and Akay's feasibility rule to the shared population comparison.
An unavailable merit receives no weight.

The search needs no derivatives. Coordinate moves can stall on a narrow feasible
region or when sources coincide. A scout can restore diversity. The best observed
value gives no certificate of stationarity or global optimality.

References
----------
D. Karaboga and B. Basturk, A powerful and efficient algorithm for numerical
function optimization, Journal of Global Optimization 39 (2007), 459-471.
D. Karaboga and B. Akay, A modified artificial bee colony (ABC) algorithm for
constrained optimization problems, Applied Soft Computing 11 (2011), 3021-3031.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> from designoptpy.point import ArtificialBeeColonyOptions, artificial_bee_colony
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda x: (x[:, 0] - 0.25)**2,
...     initial_design=[1.0], lower=[-1.0], upper=[1.0],
... )
>>> result = artificial_bee_colony(
...     problem, options=ArtificialBeeColonyOptions(max_iterations=20, rng=3)
... )
>>> result.objective_value < 1e-5
True
>>> result.n_iterations
20
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import (
    EvaluationRecords,
    _best_index,
    _denied_initial_population_result,
    _evaluate_batch,
    _initialize_population,
    _selection_excess,
)
from designoptpy.point.options import (
    ConstraintSelection,
    _validate_constraint_selection,
    _validate_rng,
)
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ArtificialBeeColonyOptions(ImmutableArrayRecord):
    """Controls for :func:`artificial_bee_colony`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    population_size : int, default=20
        Number of sources, at least 2. Each cycle has this many employed bees
        and the same number of onlookers.
    limit : int | None, default=None
        Consecutive failures before a scout can replace a source, at least 1.
        None uses the population size times the number of free coordinates.
    max_iterations : int, default=100
        Maximum number of cycles, at least 0.
    max_evaluations : int, default=100000
        Maximum total objective and nonlinear constraint rows, at least 0.
        A smaller problem budget takes precedence.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Ranking rule for source replacement and onlooker selection.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization. Penalties and other merit terms require scalar-merit selection.
    rng : Generator | int | None, default=None
        Generator, nonnegative seed for repeatable runs, or None for fresh entropy.
    stop_callback : StopCallback | None, default=None
        Receives every completed cycle. True stops the run.
    history_stride : int, default=1
        Keep the first, latest and every nth cycle, n at least 1.
    history_limit : int | None, default=None
        Maximum records after thinning, at least 1. None keeps all retained records.
    retain_evaluations : bool, default=False
        Keep merit decompositions of initial sources, retained populations and the best design.
        This adds storage and evaluates penalty policies even at zero penalty weight.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    population_size: int = 20
    limit: int | None = None
    max_iterations: int = 100
    max_evaluations: int = 100_000
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False

    def __post_init__(self) -> None:
        """Check the controls before the first random draw or callback."""
        _normalize_real_fields(self)
        validate_integer(self.population_size, "population_size", minimum=2)
        if self.limit is not None:
            validate_integer(self.limit, "limit", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ArtificialBeeColonyIteration(PopulationIteration):
    """One completed cycle with the source choices and replacement decisions.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    employed_trials, onlooker_trials : FloatArray
        Projected neighbors in evaluation order, shape (population_size, n_variables).
    employed_accepted, onlooker_accepted : BoolArray
        Strict improvements in each batch, one flag per trial.
    onlooker_probabilities : FloatArray
        Probability per source after employed bee selection.
    onlooker_sources : IntArray
        Zero-based source index per onlooker, in draw order.
    scout_source : int | None
        Index of the source replaced by the scout, or None if no replacement occurred.
    failures : IntArray
        Consecutive failures per source after the scout phase.
    """

    employed_trials: FloatArray
    employed_accepted: BoolArray
    onlooker_probabilities: FloatArray
    onlooker_sources: IntArray
    onlooker_trials: FloatArray
    onlooker_accepted: BoolArray
    scout_source: int | None
    failures: IntArray


def _onlooker_probabilities(values: FloatArray, excess: FloatArray) -> FloatArray:
    """Normalize onlooker weights after scaling each sum to prevent overflow."""
    feasible = (excess == 0.0) & np.isfinite(values)
    infeasible = (excess > 0.0) & np.isfinite(values)
    weights = np.zeros_like(values)
    if np.any(feasible):
        fitness = values[feasible].copy()
        positive = fitness >= 0.0
        fitness[positive] = 1.0 / (1.0 + fitness[positive])
        fitness[~positive] = 1.0 - fitness[~positive]
        fitness /= np.max(fitness)
        weights[feasible] = fitness / np.sum(fitness)
    if np.any(infeasible):
        weights[feasible] += 1.0
        violation = excess[infeasible] / np.max(excess[infeasible])
        weights[infeasible] = 1.0 - violation / np.sum(violation)
    # A sole finite, infeasible source accounts for all excess. It gets every draw.
    if not np.any(weights):
        weights[np.isfinite(values)] = 1.0
    return weights / np.sum(weights)


def _neighbors(
    problem: OptimizationProblem,
    population: FloatArray,
    sources: IntArray,
    free: IntArray,
    rng: Generator,
) -> FloatArray:
    """Draw one free coordinate and one distinct partner for each source."""
    partners = rng.integers(len(population) - 1, size=len(sources))
    partners += partners >= sources
    columns = rng.choice(free, size=len(sources))
    phi = rng.uniform(-1.0, 1.0, size=len(sources))
    current = population[sources, columns]
    direction = current - population[partners, columns]
    trials = population[sources].copy()
    # Finite widths keep the differences finite. An extrapolation can exceed float64.
    with np.errstate(over="ignore"):
        trials[np.arange(len(sources)), columns] = np.clip(
            current + phi * direction, problem.bounds.lower[columns], problem.bounds.upper[columns]
        )
    return problem.project(trials)


def artificial_bee_colony(
    problem: OptimizationProblem, *, options: ArtificialBeeColonyOptions | None = None
) -> PopulationOptimizationResult:
    """Search a bounded domain with employed bees, onlookers and a scout.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Scalar objective with optional constraints and integer variables. Bounds and widths
        must be finite. Uniform draws fill missing initial sources.
    options : ArtificialBeeColonyOptions | None
        None uses ``ArtificialBeeColonyOptions()``.

    Returns
    -------
    PopulationOptimizationResult
        Best observation and its constraint values. History contains complete cycles.
        A denied batch preserves earlier updates in the final population.
        A fixed domain needs one evaluation and gives EVALUATIONS_COMPLETED below the row cap.
        The search reports no convergence or optimality certificate.

    Raises
    ------
    TypeError
        The options have the wrong type.
    ValueError
        A bound or width is infinite, the initial designs exceed the population size,
        or an evaluation violates its contract.
    """
    options = ArtificialBeeColonyOptions() if options is None else options
    if not isinstance(options, ArtificialBeeColonyOptions):
        raise TypeError("options must be ArtificialBeeColonyOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    result = _search(capped, options=options)
    return replace(result, problem=problem)


@account_evaluations
def _search(
    problem: OptimizationProblem, *, options: ArtificialBeeColonyOptions
) -> PopulationOptimizationResult:
    """Run the colony under the smaller of the problem and method row limits."""
    lower, upper = problem.bounds.lower, problem.bounds.upper
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(problem.bounds.width)):
            raise ValueError("artificial_bee_colony requires finite bounds and widths.")
    size = options.population_size
    if len(problem.initial_design) > size:
        raise ValueError("the initial population cannot exceed population_size.")
    free = np.flatnonzero(problem.project(lower)[0] < problem.project(upper)[0])
    limit = size * len(free) if options.limit is None else options.limit
    rng = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(rng.bit_generator.state)
    initial_population = (
        _initialize_population(problem, size, rng, None, {})
        if len(free)
        else problem.project(lower)
    )
    evaluator = ObjectiveEvaluator(problem, options.evaluation)

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
        """Retain the same observation for selection and final qualification."""
        return _evaluate_batch(
            evaluator,
            designs,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )

    try:
        initial_values, constraints, initial_records = evaluate(initial_population)
    except EvaluationBudgetExceededError as error:
        return _denied_initial_population_result(
            problem, initial_population, error, evaluator, initial_rng_state
        )
    population = initial_population.copy()
    values = initial_values.copy()
    records = None if initial_records is None else initial_records.copy()
    excess = _selection_excess(constraints, options.constraint_selection)
    failures = np.zeros(len(population), dtype=np.int64)
    # An unavailable merit cannot outrank any finite one by feasibility alone.
    initial = _best_index(values, np.where(np.isfinite(values), excess, np.inf))
    best_point = population[initial].copy()
    best_value = float(values[initial])
    best_excess = float(excess[initial])
    best_constraints = constraints.row(initial)
    best_record = None if records is None else records[initial]

    def visit(sources: IntArray, trials: FloatArray, *, scout: bool = False) -> BoolArray:
        """Evaluate one batch, then compare repeated visits in draw order."""
        nonlocal best_point, best_value, best_excess, best_constraints, best_record
        trial_values, observed, trial_records = evaluate(trials)
        trial_excess = _selection_excess(observed, options.constraint_selection)
        accepted = np.zeros(len(sources), dtype=bool)
        for row, source in enumerate(sources):
            value, violation = float(trial_values[row]), float(trial_excess[row])
            improves = np.isfinite(value) and (
                not np.isfinite(values[source])
                or (violation, value) < (excess[source], values[source])
            )
            if not scout and not improves:
                failures[source] += 1
                continue
            accepted[row] = True
            failures[source] = 0
            population[source] = trials[row]
            values[source], excess[source] = value, violation
            if records is not None and trial_records is not None:
                records[source] = trial_records[row]
            if np.isfinite(value) and (
                not np.isfinite(best_value) or (violation, value) < (best_excess, best_value)
            ):
                best_point = trials[row].copy()
                best_value, best_excess = value, violation
                best_constraints = observed.row(row)
                best_record = None if trial_records is None else trial_records[row]
        return accepted

    budget = problem.evaluation_budget
    cap = options.max_evaluations if budget is None or budget.total is None else budget.total
    history: list[ArtificialBeeColonyIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    if evaluator.objective_evaluations + evaluator.constraint_evaluations >= cap:
        status = OptimizationStatus.MAX_EVALUATIONS
    elif not np.isfinite(best_value):
        status = OptimizationStatus.NO_FINITE_CANDIDATE
    elif not len(free):
        status = OptimizationStatus.EVALUATIONS_COMPLETED
    else:
        employed = np.arange(size, dtype=np.int64)
        for iteration in range(1, options.max_iterations + 1):
            starting_population = population.copy()
            try:
                # Employed bees visit each source once.
                employed_trials = _neighbors(problem, population, employed, free, rng)
                employed_accepted = visit(employed, employed_trials)

                # Onlookers see the sources after employed bee selection.
                probabilities = _onlooker_probabilities(values, excess)
                onlookers = rng.choice(size, size=size, p=probabilities)
                onlooker_trials = _neighbors(problem, population, onlookers, free, rng)
                onlooker_accepted = visit(onlookers, onlooker_trials)

                # Replace at most one source, even if several reach the limit.
                scout_source = None
                stalled = int(np.argmax(failures))
                if failures[stalled] >= limit:
                    scout_source = stalled
                    new_source = problem.project(rng.uniform(lower, upper))
                    visit(np.array([stalled]), new_source, scout=True)
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                break

            history.append(
                ArtificialBeeColonyIteration(
                    iteration=iteration,
                    point=best_point,
                    objective_value=best_value,
                    evaluation=best_record,
                    starting_population=starting_population,
                    population=population,
                    population_objectives=values,
                    population_constraint_excess=excess,
                    population_evaluations=None if records is None else tuple(records),
                    employed_trials=employed_trials,
                    employed_accepted=employed_accepted,
                    onlooker_probabilities=probabilities,
                    onlooker_sources=onlookers,
                    onlooker_trials=onlooker_trials,
                    onlooker_accepted=onlooker_accepted,
                    scout_source=scout_source,
                    failures=failures,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                break
            if evaluator.objective_evaluations + evaluator.constraint_evaluations >= cap:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if not np.any(np.isfinite(values)):
                status = OptimizationStatus.NO_FINITE_CANDIDATE
                break

    messages = {
        OptimizationStatus.MAX_ITERATIONS: "The colony reached its cycle limit.",
        OptimizationStatus.MAX_EVALUATIONS: "The colony reached its evaluation budget.",
        OptimizationStatus.STOPPED: "Stopped by callback.",
        OptimizationStatus.NO_FINITE_CANDIDATE: "No source has a finite merit.",
        OptimizationStatus.EVALUATIONS_COMPLETED: "The colony evaluated the only design.",
    }
    return PopulationOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_value,
        final_constraints=best_constraints,
        final_evaluation=best_record,
        status=status,
        success=False,
        message=messages[status],
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(),
        initial_point=initial_population[initial],
        initial_objective_value=float(initial_values[initial]),
        history=tuple(history),
        initial_population=initial_population,
        initial_population_objectives=initial_values,
        initial_population_evaluations=None if initial_records is None else tuple(initial_records),
        final_population=population,
        final_population_objectives=values,
        initial_rng_state=initial_rng_state,
    )
