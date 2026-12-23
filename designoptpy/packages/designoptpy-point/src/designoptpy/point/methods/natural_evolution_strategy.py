# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Natural evolution strategies (NES) for a continuous, finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

NES adapts a Gaussian search distribution from the ranks of sampled designs.
Its natural gradient measures a step by the change in the distribution, using
the Fisher information metric. This information-geometric view explains why
a given mean step in standard deviations travels farther along a wide axis.
Covariance matrix adaptation evolution strategy (CMA-ES) also learns useful
directions from ranks. Its rank-based covariance update is closely related
to the first-order expansion of the exponential update below. NES uses the
current generation alone, without the evolution paths of CMA-ES.

In normalized free coordinates the sample is ``mean + sigma * B @ z``, where
z is standard normal. A utility is the weight of a rank. The best ranks get
positive weights and the weights sum to zero. Tied ranks share their weights.
The utility-weighted sums of z and ``z z.T - I`` give the natural gradients
of the mean and covariance in these coordinates. Exponential NES (xNES)
uses the average diagonal of the covariance gradient for the log scale and
the remaining trace-free matrix for shape. The matrix exponential preserves
positive definite covariance in exact arithmetic. Separable NES (SNES) uses
only the diagonal and updates each standard deviation independently.

Fixed coordinates stay out of the Gaussian. Reflection at the box faces maps
samples to physical designs for evaluation. The original z drives the update,
so the search acts on the objective extended by reflection. The distribution
mean can lie outside the box. Feasible-first selection sorts by the largest
tolerance-adjusted constraint excess, then by objective. Scalar-merit selection
uses only the evaluation policy and can favor an infeasible design.
Both policies rank finite merits ahead of rejected trials.
The best observation gives no stationarity or global optimality certificate.

References
----------
Wierstra et al. (2014), Natural Evolution Strategies, Journal of Machine
Learning Research 15, 949-980, Algorithms 5 and 6 and Table 1.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> from designoptpy.point.benchmarks import sphere
>>> problem = OptimizationProblem.from_bounds(sphere, [1, -1], [-2, -2], [2, 2])
>>> result = natural_evolution_strategy(problem, options=NaturalEvolutionStrategyOptions(rng=5))
>>> bool(result.objective_value < 1e-8)
True
>>> result.success
False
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
    EvaluationRecords,
    _evaluate_batch,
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
class NaturalEvolutionStrategyOptions(ImmutableArrayRecord):
    """Controls for :func:`natural_evolution_strategy`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    covariance : {"full", "separable"}, default="full"
        Full learns correlations with xNES. Separable uses SNES. For d free
        coordinates, SNES uses the scale rate ``(3 + ln(d)) / (5 * sqrt(d))``.
        Both xNES scale and shape rates are ``3 / d`` times this rate.
        Both methods use a unit mean rate.
        Tradeoff: SNES takes linear work per sample but can miss narrow rotated valleys.
    initial_step_size : float, default=0.2
        Initial standard deviation as a fraction of each free width, finite and positive.
    population_size : int | None, default=None
        Samples per generation, at least 2. None uses ``4 + floor(3 * ln(d))``
        for d free coordinates.
        Tradeoff: fewer samples reduce the cost but increase gradient noise.
    max_iterations : int, default=300
        Maximum number of generations, at least 0.
    max_evaluations : int, default=100000
        Maximum objective and nonlinear constraint rows together, at least 0.
        The initial design counts. Each generation must fit in full.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Ranking rule described in the module.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization. Constraint merit terms require scalar-merit selection.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative seed, or None for operating-system entropy.
    history_stride : int, default=1
        Keep the first, latest and every nth generation, with n at least 1.
    history_limit : int | None, default=None
        Keep this many recent retained records, at least 1. None keeps all.
    retain_evaluations : bool, default=False
        Keep merit decompositions for the initial design, incumbents and populations.
        Tradeoff: this uses more memory and evaluates diagnostic merit terms.
    stop_callback : StopCallback | None, default=None
        Receives every completed generation. True stops the search.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    covariance: Literal["full", "separable"] = "full"
    initial_step_size: float = 0.2
    population_size: int | None = None
    max_iterations: int = 300
    max_evaluations: int = 100_000
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check field domains and normalize the selection rules."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.population_size is not None:
            validate_integer(self.population_size, "population_size", minimum=2)
        if not np.isfinite(self.initial_step_size) or self.initial_step_size <= 0.0:
            raise ValueError("initial_step_size must be finite and positive.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        _validate_rng(self.rng)
        object.__setattr__(
            self,
            "covariance",
            parse_choice(self.covariance, ("full", "separable"), name="covariance"),
        )
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NaturalEvolutionStrategyIteration(PopulationIteration):
    """One generation and its Gaussian distribution before and after the update.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The distribution uses normalized free coordinates. The population and
    best observed point use physical coordinates.

    Attributes
    ----------
    free_indices : IntArray
        Indices of the d free coordinates in each design.
    natural_samples : FloatArray
        Standard normal draws before transformation, shape (population_size, d).
    utilities : FloatArray
        Rank weights in population row order, shape (population_size,).
    starting_mean, mean : FloatArray
        Gaussian mean before and after adaptation, shape (d,).
    starting_step_size, step_size : float
        Geometric mean of the principal standard deviations before and after adaptation.
    starting_shape_factor, shape_factor : FloatArray
        Unit-determinant factor B before and after adaptation, shape (d, d).
        SNES stores only its diagonal, shape (d,).
    """

    free_indices: IntArray
    natural_samples: FloatArray
    utilities: FloatArray
    starting_mean: FloatArray
    mean: FloatArray
    starting_step_size: float
    step_size: float
    starting_shape_factor: FloatArray
    shape_factor: FloatArray


def _rank_utilities(order: IntArray, values: FloatArray, excess: FloatArray) -> FloatArray:
    """Assign centered logarithmic weights and share the weights of each tied group."""
    size = len(order)
    weights = np.maximum(0.0, np.log(size / 2 + 1) - np.log(np.arange(1, size + 1)))
    weights = weights / np.sum(weights) - 1 / size
    left, right = order[:-1], order[1:]
    different = (values[left] != values[right]) | (excess[left] != excess[right])
    if not np.any(different):
        return np.zeros(size)
    starts = np.r_[0, np.flatnonzero(different) + 1]
    counts = np.diff(np.r_[starts, size])
    utilities = np.empty(size)
    utilities[order] = np.repeat(np.add.reduceat(weights, starts) / counts, counts)
    return utilities


def natural_evolution_strategy(
    problem: OptimizationProblem, *, options: NaturalEvolutionStrategyOptions | None = None
) -> PopulationOptimizationResult:
    """Minimize a scalar objective with a natural evolution strategy.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design in a box with finite bounds and widths.
        Linear and nonlinear constraints are optional.
    options : NaturalEvolutionStrategyOptions | None
        None uses ``NaturalEvolutionStrategyOptions()``.

    Returns
    -------
    PopulationOptimizationResult
        The best observation and its constraint witness. The initial population
        holds the initial mean alone. A denied start has a NaN objective.
        Search ends at a budget limit, a callback request or a numerical failure.
        A fixed box gives MAX_EVALUATIONS when its sole evaluation exhausts the cap.
        With rows left it gives EVALUATIONS_COMPLETED for finite merit and
        NO_FINITE_CANDIDATE otherwise. A generation with no finite merit also
        gives NO_FINITE_CANDIDATE. No stop implies optimality.

    Raises
    ------
    ValueError
        The box has nonfinite bounds or widths, the problem has integer variables,
        or the number of initial designs differs from one.
    """
    controls = NaturalEvolutionStrategyOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    result = _natural_evolution_strategy(capped, options=controls)
    return replace(result, problem=problem)


@account_evaluations
def _natural_evolution_strategy(
    problem: OptimizationProblem, *, options: NaturalEvolutionStrategyOptions
) -> PopulationOptimizationResult:
    """Run the search with the combined row cap and counted callbacks."""
    problem.require_continuous("natural_evolution_strategy")
    if len(problem.initial_design) != 1:
        raise ValueError("natural_evolution_strategy requires exactly one initial design.")
    lower, upper = problem.bounds.lower, problem.bounds.upper
    with np.errstate(over="ignore"):
        width = problem.bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("natural_evolution_strategy requires finite bounds and widths.")
    free = np.flatnonzero(width > 0)
    dimension = len(free)
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    rows_per_design = 1 + (0 if problem.constraints is None else problem.constraints.callback_count)

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, EvaluationRecords | None]:
        """Evaluate merit and constraints together to preserve the observation."""
        return _evaluate_batch(
            evaluator,
            designs,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )

    initial = problem.initial_design
    initial_values = np.array([np.nan])
    initial_records: EvaluationRecords | None = None
    witness: ConstraintValues | None = None
    status = OptimizationStatus.MAX_EVALUATIONS
    message = "The initial design exceeds the available callback rows."
    if rows_per_design <= budget.total:
        try:
            initial_values, witness, initial_records = evaluate(initial)
        except EvaluationBudgetExceededError as error:
            message = f"The budget denied the initial {error.callback_kind} batch."
    best_point, best_value = initial[0], float(initial_values[0])
    best_record = None if initial_records is None else initial_records[0]
    population, values = initial, initial_values
    history: list[NaturalEvolutionStrategyIteration] = []
    if witness is not None and dimension == 0:
        if rows_per_design == budget.total:
            message = "The only design used the remaining callback rows."
        elif not np.isfinite(best_value):
            status = OptimizationStatus.NO_FINITE_CANDIDATE
            message = "The only design has no finite merit."
        else:
            status = OptimizationStatus.EVALUATIONS_COMPLETED
            message = "All coordinates are fixed. The only design was evaluated."
    elif witness is not None:
        best_excess = float(_selection_excess(witness, options.constraint_selection)[0])
        size = options.population_size or 4 + int(3 * np.log(dimension))
        separable = options.covariance == "separable"
        rate = (3 + np.log(dimension)) / (5 * np.sqrt(dimension))
        if not separable:
            rate *= 3 / dimension
        mean = (initial[0, free] - lower[free]) / width[free]
        sigma = options.initial_step_size
        status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum generations reached."
        for iteration in range(1, options.max_iterations + 1):
            used = evaluator.objective_evaluations + evaluator.constraint_evaluations
            if used + size * rows_per_design > budget.total:
                status = OptimizationStatus.MAX_EVALUATIONS
                message = "The next generation exceeds the available callback rows."
                break
            if iteration == 1:
                # The dense factor can be large. Allocate it only for an admitted generation.
                shape = np.ones(dimension) if separable else np.eye(dimension)
            draws = generator.standard_normal((size, dimension))
            with np.errstate(over="ignore", invalid="ignore"):
                steps = draws * shape if separable else draws @ shape.T
                samples = mean + sigma * steps
            if not np.all(np.isfinite(samples)):
                status, message = OptimizationStatus.NUMERICAL_ERROR, "Sampling overflowed."
                break
            # Reflect for evaluation only. The gradient uses the original normal draws.
            folded = np.remainder(samples, 2.0)
            unit = np.minimum(folded, 2.0 - folded)
            offspring = np.tile(initial, (size, 1))
            offspring[:, free] = np.clip(lower[free] + width[free] * unit, lower[free], upper[free])
            try:
                values, constraints, records = evaluate(offspring)
            except EvaluationBudgetExceededError as error:
                status = OptimizationStatus.MAX_EVALUATIONS
                message = f"The budget denied a generation's {error.callback_kind} batch."
                break
            population = offspring
            if not np.any(np.isfinite(values)):
                status = OptimizationStatus.NO_FINITE_CANDIDATE
                message = "No offspring has a finite merit."
                break
            excess = _selection_excess(constraints, options.constraint_selection)
            order = np.lexsort((values, excess, ~np.isfinite(values)))
            winner = int(order[0])
            if not np.isfinite(best_value) or _ranks_before(
                values[winner], excess[winner], best_value, best_excess
            ):
                best_point, best_value = population[winner], float(values[winner])
                best_excess = float(excess[winner])
                witness = constraints.row(winner)
                best_record = None if records is None else records[winner]
            utilities = _rank_utilities(order, values, excess)
            starting_mean, starting_sigma, starting_shape = mean, sigma, shape
            try:
                with np.errstate(over="raise", invalid="raise"):
                    mean = mean + sigma * (utilities @ steps)
                    if separable:
                        # Splitting off the average log scale gives exactly the
                        # independent SNES updates of sigma * shape.
                        diagonal = utilities @ (draws**2 - 1.0)
                        scale_gradient = float(np.mean(diagonal))
                        shape = shape * np.exp(0.5 * rate * (diagonal - scale_gradient))
                    else:
                        gradient = draws.T @ (utilities[:, None] * draws)
                        gradient -= np.sum(utilities) * np.eye(dimension)
                        scale_gradient = float(np.trace(gradient) / dimension)
                        shape_gradient = gradient - scale_gradient * np.eye(dimension)
                        # Exponentiate the symmetric gradient in its principal axes.
                        eigenvalues, axes = np.linalg.eigh(shape_gradient)
                        transform = (axes * np.exp(0.5 * rate * eigenvalues)) @ axes.T
                        shape = shape @ transform
                    sigma *= float(np.exp(0.5 * rate * scale_gradient))
            except (FloatingPointError, np.linalg.LinAlgError):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The Gaussian update failed."
                break
            if (
                not 0 < sigma < np.inf
                or not np.all(np.isfinite(mean))
                or not np.all(np.isfinite(shape))
                or (separable and np.any(shape <= 0))
            ):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The Gaussian parameters left the floating-point range."
                break
            history.append(
                NaturalEvolutionStrategyIteration(
                    iteration=iteration,
                    point=best_point,
                    objective_value=best_value,
                    evaluation=best_record,
                    population=population,
                    population_objectives=values,
                    population_constraint_excess=excess,
                    population_evaluations=None if records is None else tuple(records),
                    free_indices=free,
                    natural_samples=draws,
                    utilities=utilities,
                    starting_mean=starting_mean,
                    mean=mean,
                    starting_step_size=starting_sigma,
                    step_size=sigma,
                    starting_shape_factor=starting_shape,
                    shape_factor=shape,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break

    return PopulationOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_value,
        status=status,
        success=False,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial[0],
        initial_objective_value=float(initial_values[0]),
        history=tuple(history),
        initial_population=initial,
        initial_population_objectives=initial_values,
        initial_population_evaluations=None if initial_records is None else tuple(initial_records),
        final_population=population,
        final_population_objectives=values,
        final_evaluation=best_record,
        final_constraints=witness,
        initial_rng_state=initial_rng_state,
    )
