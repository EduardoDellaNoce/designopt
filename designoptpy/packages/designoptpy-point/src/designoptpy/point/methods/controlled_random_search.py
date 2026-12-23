# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Controlled random search with local mutation (CRS2-LM) in a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Controlled random search (Price, 1977, 1983) improves a population by replacing its worst member.
Uniform samples fill the rows after the supplied designs. In n dimensions, each iteration
forms a simplex from the best member and n other distinct rows drawn at random.
The method reflects the last vertex v through the centroid c of the other vertices.
The trial c + (c - v) explores the opposite side of the face that contains the best member.

If the reflection r fails to improve on the worst member, the method tries local mutation
(Kaelo and Ali, 2006). For each coordinate, it draws an independent uniform u in [0, 1)
and tries b + u * (b - r), where b is the best member. The step thus changes direction
and contracts as the population concentrates. Only strict improvement replaces the worst row.

Each trial is clipped to the box and integer coordinates are rounded before evaluation.
Projection can collapse different trials to the same design. Finite merits rank ahead of
rejected trials. Among finite observations the rules of :mod:`designoptpy.point.methods.population`
apply. The best member keeps its constraint witness.
The method uses no derivatives. A concentrated population can miss a better region and
provides no evidence of stationarity or global optimality.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 0.3)**2, [0.8], [0.0], [1.0])
>>> result = controlled_random_search(
...     problem, options=ControlledRandomSearchOptions(max_iterations=100, rng=3))
>>> bool(result.objective_value < 1e-4)
True
>>> result.history[0].simplex_indices.size
2
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.population import (
    EvaluationRecords,
    _evaluate_batch,
    _initialize_population,
    _population_result,
    _ranks_before,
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
class ControlledRandomSearchOptions(ImmutableArrayRecord):
    """Controls for :func:`controlled_random_search`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    population_size : int | None, default=None
        Number of members, at least n + 1 for n variables. None uses 10 * (n + 1).
        Tradeoff: a smaller population costs fewer initial evaluations but can miss a basin.
    max_iterations : int, default=1000
        Maximum number of simplex reflections, at least 0.
    max_evaluations : int, default=100000
        Maximum combined objective and nonlinear constraint rows, at least 0.
        Each design costs one objective row and one row per nonlinear constraint callback.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Compare the largest tolerance-adjusted constraint excess before the objective,
        or compare only the merit of ``evaluation``.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization and merit terms. Merit terms require ``"scalar-merit"``.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative integer seed, or None for operating-system entropy.
    history_stride : int, default=1
        Keep the first, latest and every such iteration. At least 1.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least 1. None keeps all retained records.
    retain_evaluations : bool, default=False
        Keep merit decompositions of the initial and surviving members.
        Tradeoff: this uses more memory and runs merit policies even with zero penalty.
    stop_callback : StopCallback | None, default=None
        Receives each completed iteration, including those omitted from history.
        True requests a stop.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or violates a domain or combination above.
    """

    population_size: int | None = None
    max_iterations: int = 1000
    max_evaluations: int = 100_000
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check field domains and compatibility of the comparison and merit policies."""
        _normalize_real_fields(self)
        if self.population_size is not None:
            validate_integer(self.population_size, "population_size", minimum=2)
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
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ControlledRandomSearchIteration(PopulationIteration):
    """One random simplex and its trials in physical coordinates.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    simplex_indices : IntArray
        Row indices in ``starting_population``, best first and reflected vertex last.
    worst_index : int
        Index of the member that both trials must beat.
    trials : FloatArray
        Projected reflection followed by the local mutation if needed, one design per row.
    trial_objectives, trial_constraint_excess : FloatArray
        Merits and selection excesses in trial order.
    accepted : bool
        True when the last trial replaced the worst member.
    """

    simplex_indices: IntArray
    worst_index: int
    trials: FloatArray
    trial_objectives: FloatArray
    trial_constraint_excess: FloatArray
    accepted: bool


def controlled_random_search(
    problem: OptimizationProblem, *, options: ControlledRandomSearchOptions | None = None
) -> PopulationOptimizationResult:
    """Minimize a scalar objective by controlled random search with local mutation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Finite box with finite widths and up to ``population_size`` initial rows.
        Integer variables and constraints are optional. Callbacks return one output row
        per design.
    options : ControlledRandomSearchOptions | None
        None uses ``ControlledRandomSearchOptions()``.

    Returns
    -------
    PopulationOptimizationResult
        Best observation and its constraint witness. Only a budget or the callback stops
        the run. A short budget evaluates the initial rows that fit, in order.
        If no observation fits, the first planned row has a NaN objective.
        A denied mutation leaves the iteration incomplete.

    Raises
    ------
    ValueError
        A bound or width is nonfinite, the population cannot hold the simplex or the
        initial rows, or an evaluation violates its contract.
    """
    controls = ControlledRandomSearchOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_bounded_search(capped, options=controls), problem=problem)


@account_evaluations
def _bounded_search(
    problem: OptimizationProblem, *, options: ControlledRandomSearchOptions
) -> PopulationOptimizationResult:
    """Run the population updates with the combined callback row limit."""
    dimension = problem.bounds.dimension
    size = options.population_size or 10 * (dimension + 1)
    if size < dimension + 1:
        raise ValueError("population_size must be at least the number of variables plus one.")
    if len(problem.initial_design) > size:
        raise ValueError("the initial population cannot exceed population_size.")
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(problem.bounds.width)):
            raise ValueError("controlled_random_search requires finite bounds and widths.")

    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    cost = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    capacity = budget.total // cost

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
        """Evaluate complete observations so each merit retains its constraint witness."""
        return _evaluate_batch(
            evaluator,
            designs,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )

    def project(trial: FloatArray) -> FloatArray:
        """Clip overflow at a finite box face before the domain check and integer rounding."""
        if not np.all(np.isfinite(trial)):
            trial = np.clip(trial, problem.bounds.lower, problem.bounds.upper)
        projected: FloatArray = problem.project(trial)[0]
        return projected

    # Do not draw the full population if the budget admits only a prefix.
    count = max(1, min(size, capacity))
    if count <= len(problem.initial_design):
        initial = problem.project(problem.initial_design[:count])
    else:
        initial = _initialize_population(problem, count, generator, None, {})
    try:
        batch = evaluate(initial) if capacity else None
    except EvaluationBudgetExceededError:
        batch = None
    if batch is None:
        unavailable = np.full(count, np.nan)
        return PopulationOptimizationResult(
            problem=problem,
            point=initial[0],
            objective_value=float("nan"),
            status=OptimizationStatus.MAX_EVALUATIONS,
            success=False,
            message="The evaluation budget denied the initial observations.",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=initial[0],
            initial_objective_value=float("nan"),
            initial_population=initial,
            initial_population_objectives=unavailable,
            final_population=initial,
            final_population_objectives=unavailable,
            initial_rng_state=initial_rng_state,
        )
    initial_values, constraints, initial_records = batch
    population = initial.copy()
    values = initial_values.copy()
    records = None if initial_records is None else initial_records.copy()
    excess = _selection_excess(constraints, options.constraint_selection)
    order = np.lexsort((values, excess, ~np.isfinite(values)))
    best = initial_best = int(order[0])
    witness = constraints.row(best)
    history: list[ControlledRandomSearchIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    if len(initial) < size:
        status = OptimizationStatus.MAX_EVALUATIONS

    for iteration in range(1, options.max_iterations + 1):
        if evaluator.objective_evaluations >= capacity:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        # Skip the best index when drawing the other vertices without replacement.
        others = generator.choice(size - 1, size=dimension, replace=False)
        simplex = np.concatenate(([best], others + (others >= best)))
        worst = int(order[-1])
        face = population[simplex[:-1]]
        vertex = population[simplex[-1]]
        with np.errstate(over="ignore"):
            center = np.mean(face, axis=0)
            if not np.all(np.isfinite(center)):
                # The sum can overflow even though every coordinate of the mean fits.
                scale = np.maximum(np.max(np.abs(face), axis=0), 1.0)
                center = scale * np.mean(face / scale, axis=0)
            reflected = center + (center - vertex)
        reflection = project(reflected)
        trials = [reflection]
        trial_values: list[float] = []
        trial_excess: list[float] = []
        while True:
            trial = trials[-1]
            try:
                merits, observed, decompositions = evaluate(trial[None, :])
            except EvaluationBudgetExceededError:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            value = float(merits[0])
            violation = float(_selection_excess(observed, options.constraint_selection)[0])
            trial_values.append(value)
            trial_excess.append(violation)
            accepted = bool(
                np.isfinite(value)
                and (
                    not np.isfinite(values[worst])
                    or _ranks_before(value, violation, values[worst], excess[worst])
                )
            )
            if accepted or len(trials) == 2:
                break
            if evaluator.objective_evaluations >= capacity:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            # Local mutation reflects the failed trial through the best point.
            best_point = population[best]
            with np.errstate(over="ignore"):
                mutated = best_point + generator.random(dimension) * (best_point - reflection)
            trials.append(project(mutated))

        if status is OptimizationStatus.MAX_EVALUATIONS:
            break
        starting_population = history[-1].population if history else initial
        if accepted:
            population[worst] = trial
            values[worst] = value
            excess[worst] = violation
            if records is not None and decompositions is not None:
                records[worst] = decompositions[0]
            order = np.lexsort((values, excess, ~np.isfinite(values)))
            best = int(order[0])
            if best == worst:
                witness = observed
        history.append(
            ControlledRandomSearchIteration(
                iteration=iteration,
                point=population[best],
                objective_value=float(values[best]),
                evaluation=None if records is None else records[best],
                starting_population=starting_population,
                population=population,
                population_objectives=values,
                population_constraint_excess=excess,
                population_evaluations=None if records is None else tuple(records),
                simplex_indices=simplex,
                worst_index=worst,
                trials=np.asarray(trials),
                trial_objectives=np.asarray(trial_values),
                trial_constraint_excess=np.asarray(trial_excess),
                accepted=accepted,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break

    result = _population_result(
        problem,
        population[best],
        float(values[best]),
        status,
        evaluator,
        initial[initial_best],
        float(initial_values[initial_best]),
        history,
        initial,
        initial_values,
        population,
        values,
        initial_rng_state,
        initial_population_evaluations=initial_records,
        final_evaluation=None if records is None else records[best],
    )
    return replace(result, final_constraints=witness)
