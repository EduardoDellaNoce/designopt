# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Genetic algorithm: fitness-weighted selection, crossover, mutation, and survivor selection.

A genetic algorithm changes a population of designs by operators that imitate inheritance. The
shared population rules (comparison of designs, convergence, objective skip, and exact-design
reuse) are in :mod:`designoptpy.point.methods.population`, and the result signals in
:class:`~designoptpy.point.PopulationOptimizationResult`. Each generation runs these steps:

1. Fitness: ``fitness_function`` converts the objectives into nonnegative selection weights.
   While a member is infeasible, the default fitness is replaced by rank weights: the best of n
   members weighs n and the worst weighs 1. Rank weights need no penalty factor, which would mix
   constraint and objective units.
2. Selection: ``selection_function`` draws parent couples from the weights.
3. Crossover: each couple produces two children with probability ``crossover_rate``. Couple k
   writes its children into population rows 2k and 2k + 1. A row without a child keeps its
   member.
4. Mutation: each row mutates with probability ``mutation_rate``. The algorithm clips each stage
   to the box. By default, it rounds integer coordinates to the nearest integer at each stage.
5. Survivor selection: the row after crossover and mutation (the proposal) replaces the member
   of its row when it ranks strictly before that member, or when the member is older than
   ``maximum_population_age``.

The mixed-integer Laplace crossover and power mutation algorithm (MI-LXPM) supplies two
optional operators. See Deep et al. (2009, doi:10.1016/j.amc.2009.02.044, sections 2 and 4).
Laplace crossover adds the same displacement to both parents.
Its scale shrinks with their separation, so similar parents produce nearby children.
Power mutation moves each coordinate a random fraction of its distance to a bound.
Larger exponents favor shorter steps. The direction depends on the ratio of distances to the
lower and upper bounds. The lower bound is selected when this ratio is below a uniform draw.
Thus coordinates in the upper half move only toward the upper bound.

MI-LXPM truncation rounds a fractional integer coordinate up or down with equal probability.
Even a small step can then reach a neighboring integer. Together the two operators defer
truncation until after mutation. Used alone, each truncates its own output.
The genetic algorithm keeps its own selection and survivor rules.

Age rule. Every member age grows by one in each generation. A replacement by a new proposal resets
the age to one; a replacement by an unchanged row keeps the grown age. An expired member therefore
stays expired and accepts its next new proposal, whatever its objective. Age alone cannot replace
a feasible member with an infeasible proposal. The age limit lets a worse proposal replace a
member that stayed unchanged for too long, so the population keeps changing. The incumbent (best
design so far) is tracked separately, so an age replacement cannot lose it.

Value reuse. A new proposal (a crossover or mutation row) that exactly repeats a current member
takes the known value of that member. An example is the unmutated copy of the better parent after
heuristic crossover. This assumes a deterministic objective. It then changes no design, value,
or random draw and lowers the objective row count. A noisy objective gets no new sample for an
exact copy. Equal proposals of one
generation and designs of earlier generations are evaluated again, unless
``reuse_evaluated_designs`` is set.

Positive infinity marks a design that a barrier rejected. The default fitness gives it zero weight
and normalizes only the finite values, so a rejected value cannot distort the other weights.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[[0.0], [0.5], [1.5], [2.0]], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import genetic_algorithm, GeneticAlgorithmOptions
>>> result = genetic_algorithm(problem, options=GeneticAlgorithmOptions(
...     population_size=4, max_iterations=3, rng=7,
... ))
>>> bool(result.objective_value <= 0.25 + 1e-12)
True
>>> first_generation = result.history[0]
>>> bool(np.all(problem.bounds.contains(first_generation.population)))
True
>>> mixed = OptimizationProblem.from_bounds(
...     lambda rows: np.sum(rows**2, axis=1), [[0.2, 1]], [-1, -2], [1, 2],
...     integer_variables=[1],
... )
>>> options = GeneticAlgorithmOptions(crossover="laplace", mutation="power", rng=7)
>>> result = genetic_algorithm(mixed, options=options)
>>> bool(np.all(mixed.domain_contains(result.final_population)))
True
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods.population import (
    IndexArray,
    PopulationConvergence,
    PopulationSampler,
    _best_index,
    _denied_initial_population_result,
    _DesignObservationStore,
    _fixed_domain_status,
    _initialize_population,
    _objective_threshold_reached,
    _population_has_converged,
    _population_result,
    _ranks_before,
    _validate_skipped_objectives,
    _values_and_excess,
)
from designoptpy.point.options import PopulationOptions
from designoptpy.point.problem import OptimizationProblem, _as_real_scalar, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class GeneticAlgorithmOptions(PopulationOptions):
    """Options of :func:`genetic_algorithm`.

    The class inherits the fields of :class:`~designoptpy.point.PopulationOptions`. The rates set
    how often a variation is attempted; rank and age comparisons decide which rows survive.

    Attributes
    ----------
    crossover_rate : float, default=1.0
        Probability in [0, 1] that a selected couple produces two crossover children.
    mutation_rate : float, default=0.5
        Probability in [0, 1] that a row is mutated after crossover.
    maximum_population_age : int, default=10
        Largest number of generations that a member survives unchanged, at least 0.
        The module docstring states the age rule.
    crossover : {"heuristic", "laplace"}, default="heuristic"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Select :func:`heuristic_crossover` or :func:`laplace_crossover`.
    mutation : {"uniform", "power"}, default="uniform"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Select :func:`uniform_mutation` or :func:`power_mutation`.
    """

    crossover_rate: float = 1.0
    mutation_rate: float = 0.5
    maximum_population_age: int = 10
    crossover: Literal["heuristic", "laplace"] = "heuristic"
    mutation: Literal["uniform", "power"] = "uniform"

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        PopulationOptions.__post_init__(self)
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must lie in [0, 1].")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must lie in [0, 1].")
        validate_integer(self.maximum_population_age, "maximum_population_age", minimum=0)
        object.__setattr__(
            self,
            "crossover",
            parse_choice(self.crossover, ("heuristic", "laplace"), name="crossover"),
        )
        object.__setattr__(
            self, "mutation", parse_choice(self.mutation, ("uniform", "power"), name="mutation")
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GeneticIteration(PopulationIteration):
    """One generation of the genetic algorithm, stage by stage.

    The fields follow the stages of a generation, so they do not describe one population state.
    ``fitness`` and ``parent_indices`` refer to ``starting_population``. ``population`` and
    ``population_age`` hold the survivors. ``point`` is the best design of the whole run.

    Attributes
    ----------
    fitness : FloatArray
        Fitness of the starting population, shape (n_population,).
    parent_indices : IntArray
        Rows of the starting population, one couple per row, shape (n_couples, 2).
    crossover_factors : FloatArray
        Uniform draws compared with ``crossover_rate``, one per couple.
    crossover_is_offspring : BoolArray
        Rows produced by crossover, shape (n_population,).
    offspring : FloatArray
        Designs after crossover and before mutation, shape (n_population, n_variables).
        With Laplace crossover and power mutation together, these box-clipped designs can still
        have fractional integer coordinates. Otherwise they are projected to the domain.
    mutation_factors : FloatArray
        Uniform draws compared with ``mutation_rate``, one per row.
    mutation_is_mutated : BoolArray
        Rows selected for mutation, shape (n_population,).
    mutated : FloatArray
        Projected proposals after mutation, before survivor selection.
    evaluation_is_reused : BoolArray
        New crossover or mutation rows that took a known value instead of a new evaluation. By
        default such a row exactly repeats a current member. With ``reuse_evaluated_designs=True``
        it repeats any design that the run evaluated before, also an earlier row of this generation.
    survivor_is_new : BoolArray
        Rows whose proposal replaced the member, age replacements included.
    population_age : IntArray
        Survivor ages. A member replaced by a new crossover or mutation row has age one; every other
        member keeps its age grown by one.
    evaluation_origin : IntArray | None
        With ``reuse_evaluated_designs=True``: generation and row of the observation of each new
        crossover or mutation row, shape (n_population, 2). Generation 0 is the initial population;
        in a later generation the row indexes ``mutated``. A row evaluated in this generation names
        this generation and its own row. An unchanged row holds (-1, -1). None without the store.
    """

    fitness: FloatArray
    parent_indices: IntArray
    crossover_factors: FloatArray
    crossover_is_offspring: BoolArray
    offspring: FloatArray
    mutation_factors: FloatArray
    mutation_is_mutated: BoolArray
    mutated: FloatArray
    evaluation_is_reused: BoolArray
    survivor_is_new: BoolArray
    population_age: IntArray
    evaluation_origin: IntArray | None = None


FitnessFunction = Callable[..., FloatArray]


SelectionFunction = Callable[..., IndexArray]


CrossoverFunction = Callable[..., tuple[FloatArray, FloatArray]]


MutationFunction = Callable[..., FloatArray]


def normalized_fitness(objectives: ArrayLike, *, exponent: float = 1.0) -> FloatArray:
    """Convert minimization objectives to selection weights in [0, 1].

    The function divides the finite values by their largest magnitude, then returns
    ``(1 - (f - f_min) / (f_max - f_min)) ** exponent``. The best finite objective maps to one and
    the worst to zero; equal finite values all map to one. Positive infinity, the mark of a
    barrier-rejected design, maps to zero.

    Parameters
    ----------
    objectives : array_like
        Objective values, flattened to one value per individual: finite or positive infinity. At
        least one value must be finite.
    exponent : float
        Power of the normalized fitness, finite and at least 0, default 1. Values above one increase
        the selection pressure toward lower objectives, values between zero and one flatten it, and
        zero gives equal weights to the finite values.

    Returns
    -------
    FloatArray
        Fitness in [0, 1], shape (n_individuals,).

    Raises
    ------
    ValueError
        A value is NaN or negative infinity, no value is finite, or ``exponent`` is negative or not
        finite.

    Notes
    -----
    The first division keeps ``f_max - f_min`` inside the float64 range. The weights depend on the
    current population range, so a new candidate can change the fitness of the others.
    """

    values = as_float_array(objectives, name="objectives").reshape(-1)
    exponent = _as_real_scalar(exponent, name="exponent")
    if np.any(np.isnan(values)) or np.any(np.isneginf(values)):
        raise ValueError("objectives must be finite values or positive infinity.")
    if not np.isfinite(exponent) or exponent < 0.0:
        raise ValueError("exponent must be finite and nonnegative.")
    accepted = np.isfinite(values)
    if not np.any(accepted):
        raise ValueError("objectives must contain at least one finite value for selection.")
    fitness = np.zeros_like(values)
    finite = values[accepted]
    scale = float(np.max(np.abs(finite)))
    if scale > 0.0:
        finite = finite / scale
    maximum, minimum = float(np.max(finite)), float(np.min(finite))
    if maximum == minimum:
        fitness[accepted] = 1.0
    else:
        fitness[accepted] = (1.0 - (finite - minimum) / (maximum - minimum)) ** exponent
    return fitness


def roulette_wheel_selection(
    fitness: FloatArray,
    rng: Generator,
    *,
    number_of_couples: int | float | None = None,
) -> IndexArray:
    """Draw fitness-weighted parent couples with two distinct members in each couple.

    The first member of a couple is drawn with probability proportional to its weight. The second is
    drawn the same way from the other members, or uniformly when their weights sum to zero.
    Different couples can repeat members. The weights are divided by their largest value first, so
    the sum cannot overflow and a common positive scaling keeps the probabilities.

    Parameters
    ----------
    fitness : FloatArray
        Selection weights, one per individual: a finite real vector, at least 0, with at least one
        positive weight.
    rng : Generator
        Random generator of the run. A seed is not accepted: the algorithm calls the operator once
        per generation, and a seed would repeat the same draws in every generation.
    number_of_couples : int | float | None
        Number of couples, finite and at least 0, rounded down. None uses half the population size,
        rounded down.

    Returns
    -------
    IndexArray
        Zero-based parent indices, shape (number_of_couples, 2).

    Raises
    ------
    ValueError
        ``fitness`` is not a finite real vector at least 0 with a positive weight,
        ``number_of_couples`` is invalid, or a couple is requested from fewer than two individuals.
    """

    raw_values = np.asarray(fitness)
    is_vector = raw_values.ndim <= 1 or (raw_values.ndim == 2 and 1 in raw_values.shape)
    if (
        not np.issubdtype(raw_values.dtype, np.number)
        or np.issubdtype(raw_values.dtype, np.complexfloating)
        or not is_vector
    ):
        raise ValueError("fitness must be a finite real numeric vector.")
    values = as_float_array(raw_values, name="fitness").reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("fitness must be a finite real numeric vector.")
    if np.any(values < 0.0):
        raise ValueError("fitness values must be nonnegative.")
    maximum_fitness = float(np.max(values, initial=0.0))
    if maximum_fitness <= 0.0:
        raise ValueError("the sum of fitness values must be positive.")
    scaled_fitness = values / maximum_fitness
    total_fitness = float(np.sum(scaled_fitness))
    couples = (
        values.size // 2 if number_of_couples is None else _number_of_couples(number_of_couples)
    )
    if couples > 0 and values.size < 2:
        raise ValueError("at least two individuals are required to form a pair.")

    probabilities = scaled_fitness / total_fitness
    first_parents = rng.choice(values.size, size=couples, replace=True, p=probabilities)
    pairs = np.empty((couples, 2), dtype=np.int64)
    pairs[:, 0] = first_parents
    # The second parent of each couple has the weights without its first parent, one row per
    # couple. A row whose remaining weights sum to zero becomes uniform over the other members.
    couple_rows = np.arange(couples)
    second_probabilities = np.tile(probabilities, (couples, 1))
    second_probabilities[couple_rows, first_parents] = 0.0
    second_totals = np.sum(second_probabilities, axis=1)
    empty = second_totals <= 0.0
    second_probabilities[empty] = 1.0
    second_probabilities[couple_rows[empty], first_parents[empty]] = 0.0
    second_totals[empty] = np.sum(second_probabilities[empty], axis=1)
    # Inverse-CDF draw: the parent is the number of cumulative weights at or below one uniform
    # value. Dividing by the last cumulative weight makes it exactly one, so the index stays in
    # range. These are the steps of numpy.random.Generator.choice with weights, which draws one
    # uniform value per call, so the draws equal one choice call per couple.
    cumulative = np.cumsum(second_probabilities / second_totals[:, None], axis=1)
    cumulative /= cumulative[:, -1:]
    uniform = rng.random(couples)
    pairs[:, 1] = np.count_nonzero(cumulative <= uniform[:, None], axis=1)
    return pairs


def heuristic_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    rng: Generator,
    *,
    fitness_one: FloatArray,
    fitness_two: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Copy the fitter parent and extrapolate a second child away from the worse parent.

    The second child is ``better + r * (better - worse)`` with one uniform factor r in [0, 1) per
    couple. On equal fitness, ``parent_two`` is the better parent. The extrapolated child can leave
    the box; the optimizer projects it.

    Parameters
    ----------
    parent_one, parent_two : FloatArray
        Parent matrices of equal shape (n_pairs, n_variables), finite; row i of each forms couple i.
    rng : Generator
        Random generator of the extrapolation factors.
    fitness_one, fitness_two : FloatArray
        Finite fitness of each parent, shape (n_pairs,).

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Copies of the fitter parents and the extrapolated children, each of shape (n_pairs,
        n_variables), in couple order.

    Raises
    ------
    ValueError
        The parent matrices differ in shape or hold a non-finite value, or a fitness vector has
        another shape or a non-finite value.
    """

    parent_one, parent_two = _paired_parents(parent_one, parent_two)
    first_fitness = as_float_array(fitness_one, name="fitness_one")
    second_fitness = as_float_array(fitness_two, name="fitness_two")
    if (
        first_fitness.shape != (parent_one.shape[0],)
        or second_fitness.shape != first_fitness.shape
        or not np.all(np.isfinite(first_fitness))
        or not np.all(np.isfinite(second_fitness))
    ):
        raise ValueError(
            "fitness_one and fitness_two must be finite vectors with one value per pair"
        )
    two_better = second_fitness[:, None] >= first_fitness[:, None]
    better = np.where(two_better, parent_two, parent_one)
    worse = np.where(two_better, parent_one, parent_two)
    factor = rng.random((parent_one.shape[0], 1))
    child_one = better.copy()
    child_two = better + factor * (better - worse)
    return child_one, child_two


def uniform_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, rng: Generator
) -> FloatArray:
    """Replace one random coordinate of each row with a uniform value inside its bounds.

    Parameters
    ----------
    parents : FloatArray
        Rows to mutate, shape (n_parents, n_variables). The input is not changed.
    lower, upper : FloatArray
        Bounds of each variable, shape (n_variables,).
    rng : Generator
        Random generator of the coordinate and value draws.

    Returns
    -------
    FloatArray
        Mutated copy with the shape and row order of ``parents``. An empty matrix is returned
        unchanged.
    """

    children = as_float_array(parents, name="parents").copy()
    lower = as_float_array(lower, name="lower")
    upper = as_float_array(upper, name="upper")
    if children.shape[0] == 0:
        return children
    indices = rng.integers(0, children.shape[1], size=children.shape[0])
    rows = np.arange(children.shape[0])
    children[rows, indices] = rng.uniform(lower[indices], upper[indices])
    return children


@account_evaluations
def genetic_algorithm(
    problem: OptimizationProblem,
    *,
    options: GeneticAlgorithmOptions | None = None,
    fitness_function: FitnessFunction = normalized_fitness,
    selection_function: SelectionFunction = roulette_wheel_selection,
    crossover_function: CrossoverFunction = heuristic_crossover,
    mutation_function: MutationFunction = uniform_mutation,
    fitness_options: Mapping[str, object] | None = None,
    selection_options: Mapping[str, object] | None = None,
    crossover_options: Mapping[str, object] | None = None,
    mutation_options: Mapping[str, object] | None = None,
    sampling_function: PopulationSampler | None = None,
    sampling_options: Mapping[str, object] | None = None,
    convergence_function: PopulationConvergence | None = None,
    convergence_options: Mapping[str, object] | None = None,
) -> PopulationOptimizationResult:
    """Minimize a bounded scalar objective with a genetic algorithm.

    The module docstring explains the generation steps and their limits.

    Parameters
    ----------
    problem : OptimizationProblem
        Objective, optional constraints, finite bounds, and at most ``population_size`` initial
        designs. An initial matrix of shape (0, n_variables) requests a fully sampled population.
    options : GeneticAlgorithmOptions | None
        None uses ``GeneticAlgorithmOptions()``.
    fitness_function : FitnessFunction
        ``fitness_function(objectives, **fitness_options)`` returns one finite weight per member.
        The default :func:`normalized_fitness` gives way to rank weights, and ignores
        ``fitness_options``, while a member is infeasible. A supplied function always applies.
        ``options.skip_infeasible_objectives`` requires the default, because a supplied function
        would receive unavailable values.
    selection_function : SelectionFunction
        ``selection_function(fitness, rng, **selection_options)`` returns zero-based parent couples,
        shape (n_couples, 2).
    crossover_function : CrossoverFunction
        ``crossover_function(parent_one, parent_two, rng, **keywords)`` returns two child matrices
        of the parent shape. The keywords are ``fitness_one`` and ``fitness_two``, the fitness of
        the parents, and ``crossover_options``. The function must accept the two fitness vectors,
        also when it ignores them. It is called only when at least one couple is selected.
        A custom function requires the default ``options.crossover``.
    mutation_function : MutationFunction
        ``mutation_function(rows, lower, upper, rng, **mutation_options)`` returns the mutated rows.
        It is called only when at least one row is selected for mutation.
        A custom function requires the default ``options.mutation``.
    fitness_options, selection_options : Mapping[str, object] | None
        Keyword arguments of ``fitness_function`` and ``selection_function``, with string keys. None
        passes none.
    crossover_options, mutation_options : Mapping[str, object] | None
        Keyword arguments of ``crossover_function`` and ``mutation_function``, with string keys.
        None passes none. The names ``fitness_one`` and ``fitness_two`` are reserved in
        ``crossover_options``. For :func:`laplace_crossover` and :func:`power_mutation`, the solver
        sets ``integer_variables`` from the problem and controls truncation.
    sampling_function : PopulationSampler | None
        ``sampling_function(problem, n_missing, rng, sampling_options)`` returns finite rows for the
        missing initial designs, shape (n_missing, n_variables). None draws uniform rows inside the
        bounds. It is not called when no row is missing.
    sampling_options : Mapping[str, object] | None
        Fourth argument of ``sampling_function``. None passes an empty mapping.
    convergence_function : PopulationConvergence | None
        ``convergence_function(state, **convergence_options)`` returns True to request convergence
        after a generation; ``state`` is a :class:`PopulationState`. None uses the default criterion
        of :mod:`designoptpy.point.methods.population`. With ``options.skip_infeasible_objectives``,
        only the default, :func:`population_objective_range`, and :func:`best_objective_change` are
        accepted.
    convergence_options : Mapping[str, object] | None
        Keyword arguments of the criterion. The default criterion accepts only ``tolerance``, which
        replaces ``population_tolerance`` (and the best-objective-change tolerance of one member).

    Returns
    -------
    PopulationOptimizationResult
        The incumbent, the initial and final populations, the counts, and the generation records.
        :class:`~designoptpy.point.PopulationOptimizationResult` states the result signals.
        NO_FINITE_CANDIDATE names a stop reason only: no evaluated member had a finite objective, so
        no selection weight existed. An age replacement can make every member infinite after a
        finite incumbent was found; the result then keeps that finite incumbent. The status is also
        NO_FINITE_CANDIDATE whenever the incumbent has no finite objective, for example with
        ``max_iterations=0``, unless ``skip_infeasible_objectives`` skipped its objective. A denied
        generation has no record, and the final population is the last evaluated one.

    Raises
    ------
    TypeError
        An operator options argument is not a mapping with string keys, or the default criterion
        receives another option than ``tolerance``.
    ValueError
        A bound is infinite, the initial designs exceed ``population_size``, an option combination
        is not supported, an operator or the sampler returns another shape or a non-finite value,
        or ``selection_function`` returns indices outside the population.

    Notes
    -----
    The attribute ``supports_infinite_objective = True`` lets :func:`penalty_barrier` use this
    solver in barrier mode. A barrier subproblem has no constraints, so survivor selection compares
    a proposal value with its member value, and an infinite proposal never replaces a finite member
    by objective. A custom ``fitness_function`` must accept positive infinity to keep this
    capability.
    """

    options = GeneticAlgorithmOptions() if options is None else options
    _validate_skipped_objectives(options, convergence_function)
    if options.skip_infeasible_objectives and fitness_function is not normalized_fitness:
        # A custom fitness function receives the stored values, also the unavailable ones.
        raise ValueError("skip_infeasible_objectives requires the default normalized_fitness.")
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    fitness_arguments = _callback_arguments(fitness_options, "fitness_options")
    selection_arguments = _callback_arguments(selection_options, "selection_options")
    crossover_arguments = _callback_arguments(crossover_options, "crossover_options")
    if {"fitness_one", "fitness_two"} & crossover_arguments.keys():
        raise ValueError("crossover_options cannot override fitness_one or fitness_two.")
    mutation_arguments = _callback_arguments(mutation_options, "mutation_options")
    if options.crossover == "laplace":
        if (
            crossover_function is not heuristic_crossover
            and crossover_function is not laplace_crossover
        ):
            raise ValueError("crossover='laplace' conflicts with a custom crossover_function.")
        crossover_function = laplace_crossover
    if options.mutation == "power":
        if mutation_function is not uniform_mutation and mutation_function is not power_mutation:
            raise ValueError("mutation='power' conflicts with a custom mutation_function.")
        mutation_function = power_mutation
    paired = crossover_function is laplace_crossover and mutation_function is power_mutation
    if crossover_function is laplace_crossover:
        if {"integer_variables", "truncate"} & crossover_arguments.keys():
            raise ValueError("crossover_options cannot override integer_variables or truncate.")
        crossover_arguments.update(integer_variables=problem.integer_variables, truncate=not paired)
    if mutation_function is power_mutation:
        if "integer_variables" in mutation_arguments:
            raise ValueError("mutation_options cannot override integer_variables.")
        mutation_arguments["integer_variables"] = problem.integer_variables
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    population = _initialize_population(
        problem,
        options.population_size,
        generator,
        sampling_function,
        {} if sampling_options is None else sampling_options,
    )
    initial_population = population.copy()
    # The optional exact-design store serves repeated rows from their first observation.
    store = _DesignObservationStore(options) if options.reuse_evaluated_designs else None
    try:
        if store is None:
            values, excess, violation, records = _values_and_excess(evaluator, population, options)
        else:
            values, excess, violation, _, _, records = store.evaluate(evaluator, population, 0)
    except EvaluationBudgetExceededError as error:
        return _denied_initial_population_result(
            problem, initial_population, error, evaluator, initial_rng_state
        )
    initial_values = values.copy()
    # With retain_evaluations, each member carries the record of the observation of its value.
    initial_records = None if records is None else list(records)
    ages = np.ones(options.population_size, dtype=np.int64)
    best_index = _best_index(values, excess)
    best_point = population[best_index].copy()
    best_objective_value = float(values[best_index])
    best_excess = float(excess[best_index])
    # The tolerance-adjusted excess of the incumbent, kept with best_point for the threshold test.
    best_violation = float(violation[best_index])
    best_record = None if records is None else records[best_index]
    initial_point = best_point.copy()
    initial_objective_value = best_objective_value
    history: list[GeneticIteration] = []
    # No generation can change a design of a fixed domain.
    fixed_status = _fixed_domain_status(
        problem,
        best_objective_value,
        objective_skipped=options.skip_infeasible_objectives and best_excess > 0.0,
    )
    status = OptimizationStatus.MAX_ITERATIONS if fixed_status is None else fixed_status
    generations = options.max_iterations if fixed_status is None else 0
    if fixed_status is None and _objective_threshold_reached(
        best_objective_value, best_violation, options
    ):
        # A feasible initial best member already reaches the threshold: no generation runs.
        status, generations = OptimizationStatus.OBJECTIVE_THRESHOLD, 0
    for iteration in range(1, generations + 1):
        # A fully rejected population cannot supply finite selection weights. The status names
        # this stop reason; the incumbent can still hold a finite value of an earlier generation.
        # The test reads only evaluated rows: with skip_infeasible_objectives an infeasible row
        # has no value, and a population without a feasible row continues and ranks by excess.
        evaluated = np.ones(excess.shape, dtype=bool)
        if options.skip_infeasible_objectives:
            evaluated = excess == 0.0
        if np.any(evaluated) and not np.any(np.isfinite(values[evaluated])):
            status = OptimizationStatus.NO_FINITE_CANDIDATE
            break
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_objective_value = best_objective_value
        # While a member is infeasible, rank weights replace the default fitness. They need no
        # penalty factor, which would mix constraint and objective units. A supplied fitness
        # function always applies.
        if fitness_function is normalized_fitness and np.any(excess > 0.0):
            fitness = np.empty(options.population_size)
            fitness[np.lexsort((values, excess))] = np.arange(options.population_size, 0, -1)
        else:
            fitness = as_float_array(
                fitness_function(values, **fitness_arguments), name="fitness_function"
            )
        if fitness.shape != (options.population_size,) or not np.all(np.isfinite(fitness)):
            raise ValueError("fitness_function must return one finite value per population row.")
        raw_parent_indices = as_float_array(
            selection_function(fitness, generator, **selection_arguments), name="selection_function"
        )
        if (
            raw_parent_indices.ndim != 2
            or raw_parent_indices.shape[1] != 2
            or not np.all(np.isfinite(raw_parent_indices))
            or np.any(raw_parent_indices != np.floor(raw_parent_indices))
            or np.any(raw_parent_indices < 0)
            or np.any(raw_parent_indices >= options.population_size)
        ):
            raise ValueError(
                "selection_function must return integer parent pairs in population range."
            )
        parent_indices = raw_parent_indices.astype(np.int64)
        crossover_factors = generator.random((parent_indices.shape[0],))
        perform = crossover_factors < options.crossover_rate
        offspring = population.copy()
        changed = np.zeros(options.population_size, dtype=bool)
        if np.any(perform):
            selected = parent_indices[perform]
            child_one, child_two = crossover_function(
                population[selected[:, 0]],
                population[selected[:, 1]],
                generator,
                fitness_one=fitness[selected[:, 0]],
                fitness_two=fitness[selected[:, 1]],
                **crossover_arguments,
            )
            child_rows = np.flatnonzero(np.repeat(perform, 2))
            combined = np.empty((2 * np.count_nonzero(perform), population.shape[1]))
            for rows, child in ((slice(0, None, 2), child_one), (slice(1, None, 2), child_two)):
                child = as_float_array(child, name="crossover_function")
                if child.shape != (selected.shape[0], population.shape[1]) or not np.all(
                    np.isfinite(child)
                ):
                    raise ValueError(
                        "crossover_function must return finite child matrices per pair."
                    )
                combined[rows] = child
            child_rows = child_rows[child_rows < options.population_size]
            offspring[child_rows] = combined[: child_rows.size]
            changed[child_rows] = True
        is_offspring = changed.copy()
        offspring = problem.bounds.clip(offspring) if paired else problem.project(offspring)
        mutation_factors = generator.random((options.population_size,))
        mutate = mutation_factors < options.mutation_rate
        mutated = offspring.copy()
        # Call the mutation operator only for selected rows, as for crossover, so a custom
        # operator never receives an empty matrix.
        if np.any(mutate):
            mutation = as_float_array(
                mutation_function(
                    offspring[mutate],
                    problem.bounds.lower,
                    problem.bounds.upper,
                    generator,
                    **mutation_arguments,
                ),
                name="mutation_function",
            )
            if mutation.shape != offspring[mutate].shape or not np.all(np.isfinite(mutation)):
                raise ValueError(
                    "mutation_function must return a finite matrix matching selected rows."
                )
            mutated[mutate] = mutation
        if paired and problem.has_integer_variables:
            # Power mutation already truncated its rows. Only unmutated children can be fractional.
            _truncate_integers(mutated, np.asarray(problem.integer_variables), generator)
        mutated = problem.project(mutated)
        changed |= mutate

        # Evaluate only new crossover or mutation rows (deterministic-objective assumption).
        candidate_values = values.copy()
        candidate_excess = excess.copy()
        candidate_violation = violation.copy()
        # An unchanged row keeps the record of its member, and a reused row takes the record of
        # the known row.
        candidate_records = None if records is None else list(records)
        # Store diagnostics: an unchanged row requests no observation.
        is_reused = np.zeros(options.population_size, dtype=bool)
        origins = np.full((options.population_size, 2), -1, dtype=np.int64)
        if store is None:
            # Default rule: a new row that exactly repeats a current population row reuses that
            # row's known value. The exact match matrix (proposal, member) accumulates one
            # coordinate at a time, so no proposal x member x variable array is stored.
            matches = np.ones((mutated.shape[0], population.shape[0]), dtype=bool)
            for column in range(mutated.shape[1]):
                matches &= mutated[:, column, None] == population[None, :, column]
            is_known = np.any(matches, axis=1)
            known_row = np.argmax(matches, axis=1)
            is_reused = changed & is_known
            is_evaluated = changed & ~is_known
            candidate_values[is_reused] = values[known_row[is_reused]]
            candidate_excess[is_reused] = excess[known_row[is_reused]]
            candidate_violation[is_reused] = violation[known_row[is_reused]]
            if records is not None and candidate_records is not None:
                for row in np.flatnonzero(is_reused):
                    candidate_records[row] = records[known_row[row]]
        else:
            # Wider rule: the store serves every new row that repeats a design of the run.
            is_evaluated = changed
        if np.any(is_evaluated):
            try:
                if store is None:
                    (
                        candidate_values[is_evaluated],
                        candidate_excess[is_evaluated],
                        candidate_violation[is_evaluated],
                        new_records,
                    ) = _values_and_excess(evaluator, mutated[is_evaluated], options)
                else:
                    (
                        candidate_values[is_evaluated],
                        candidate_excess[is_evaluated],
                        candidate_violation[is_evaluated],
                        is_reused[is_evaluated],
                        origins[is_evaluated],
                        new_records,
                    ) = store.evaluate(
                        evaluator, mutated[is_evaluated], iteration, np.flatnonzero(is_evaluated)
                    )
            except EvaluationBudgetExceededError:
                # The denied generation leaves the evaluated population unchanged.
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if candidate_records is not None and new_records is not None:
                for row, record in zip(np.flatnonzero(is_evaluated), new_records, strict=True):
                    candidate_records[row] = record

        # Age rule: every age grows by one. A new row would start at age one; an unchanged row
        # keeps its grown age. Replace a member when its proposal ranks before it or its age
        # exceeds maximum_population_age. Age alone cannot replace a feasible member with an
        # infeasible proposal.
        ages += 1
        proposed_ages = np.where(changed, 1, ages)
        age_replacement = (ages > options.maximum_population_age) & (
            (candidate_excess == 0.0) | (excess > 0.0)
        )
        use_new = (
            _ranks_before(candidate_values, candidate_excess, values, excess) | age_replacement
        )
        population[use_new] = mutated[use_new]
        values[use_new] = candidate_values[use_new]
        excess[use_new] = candidate_excess[use_new]
        violation[use_new] = candidate_violation[use_new]
        ages[use_new] = proposed_ages[use_new]
        if records is not None and candidate_records is not None:
            for row in np.flatnonzero(use_new):
                records[row] = candidate_records[row]
        generation_best = _best_index(values, excess)
        if _ranks_before(
            values[generation_best], excess[generation_best], best_objective_value, best_excess
        ):
            best_objective_value = float(values[generation_best])
            best_excess = float(excess[generation_best])
            best_violation = float(violation[generation_best])
            best_point = population[generation_best].copy()
            best_record = None if records is None else records[generation_best]
        history.append(
            GeneticIteration(
                starting_population=previous_population,
                iteration=iteration,
                point=best_point,
                objective_value=best_objective_value,
                fitness=np.asarray(fitness, dtype=np.float64),
                parent_indices=parent_indices,
                crossover_factors=crossover_factors,
                crossover_is_offspring=is_offspring,
                offspring=offspring,
                mutation_factors=mutation_factors,
                mutation_is_mutated=mutate,
                mutated=mutated,
                evaluation_is_reused=is_reused,
                survivor_is_new=use_new,
                population_age=ages,
                evaluation_origin=None if store is None else origins,
                population=population,
                population_objectives=values,
                population_constraint_excess=excess,
                evaluation=best_record,
                population_evaluations=None if records is None else tuple(records),
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _objective_threshold_reached(best_objective_value, best_violation, options):
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
        if _population_has_converged(
            values,
            options.population_tolerance,
            iteration,
            convergence_function,
            {} if convergence_options is None else convergence_options,
            optimum_candidate=best_point,
            optimum_candidate_previous=previous_best_point,
            optimum_objective_value=best_objective_value,
            optimum_objective_value_previous=previous_best_objective_value,
            population=population,
            population_previous=previous_population,
            objective_value_population_previous=previous_values,
            constraint_excess=excess,
            skip_infeasible_objectives=options.skip_infeasible_objectives,
        ):
            status = OptimizationStatus.CONVERGED
            break
    # An incumbent without a finite objective is no usable candidate, whatever ended the loop.
    # An infeasible incumbent with a skipped objective keeps the stop reason of the loop.
    objective_skipped = options.skip_infeasible_objectives and best_excess > 0.0
    if not np.isfinite(best_objective_value) and not objective_skipped:
        status = OptimizationStatus.NO_FINITE_CANDIDATE
    return _population_result(
        problem,
        best_point,
        best_objective_value,
        status,
        evaluator,
        initial_point,
        initial_objective_value,
        history,
        initial_population,
        initial_values,
        population,
        values,
        initial_rng_state,
        None if store is None else store.reused_rows,
        initial_population_evaluations=initial_records,
        final_evaluation=best_record,
    )


# Declare the barrier capability that penalty_barrier reads. See the Notes of the function.
genetic_algorithm.supports_infinite_objective = True  # type: ignore[attr-defined]


def inverse_fitness(objectives: ArrayLike) -> FloatArray:
    """Return the reciprocal fitness ``min(f) / f`` of strictly positive objectives.

    The best objective gets fitness one. Roulette selection depends only on the ratios of the
    weights, so the common factor ``min(f)`` keeps the probabilities of ``1 / f`` while it keeps the
    values in [0, 1] instead of overflowing for small objectives. A small enough ratio
    underflows to 0, for example for the objectives ``1e-300`` and ``1e300``.
    Zero and negative objectives have no meaningful reciprocal weight; use
    :func:`normalized_fitness` for them.

    Parameters
    ----------
    objectives : array_like
        Finite, strictly positive objective values, flattened to one value per individual.

    Returns
    -------
    FloatArray
        Fitness in [0, 1], shape (n_individuals,). An empty input gives an empty vector.

    Raises
    ------
    ValueError
        A value is not finite or not strictly positive.
    """

    values = as_float_array(objectives, name="objectives").reshape(-1)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("inverse_fitness requires finite strictly positive objective values.")
    if values.size == 0:
        return values
    return float(np.min(values)) / values


def arithmetic_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    rng: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return two complementary convex averages of each parent couple.

    With one uniform factor r in [0, 1) per couple, the children are ``r * a + (1 - r) * b`` and
    ``r * b + (1 - r) * a``. The weights are nonnegative and sum to one, so each child coordinate
    lies between the parent coordinates, and the child stays in the box of its parents.

    Parameters
    ----------
    parent_one, parent_two : FloatArray
        Parent matrices of equal shape (n_pairs, n_variables), finite.
    rng : Generator
        Random generator of the factors.
    fitness_one, fitness_two : FloatArray | None
        Ignored.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Two child matrices of the parent shape, in couple order.

    Raises
    ------
    ValueError
        The parent matrices differ in shape or hold a non-finite value.
    """

    del fitness_one, fitness_two
    parent_one, parent_two = _paired_parents(parent_one, parent_two)
    factor = rng.random((parent_one.shape[0], 1))
    return (
        factor * parent_one + (1.0 - factor) * parent_two,
        factor * parent_two + (1.0 - factor) * parent_one,
    )


def variable_exchange_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    rng: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return two children that exchange random coordinates of each parent couple.

    Each coordinate comes from either parent with probability one half, and the other child takes
    the other parent's value. Every child coordinate therefore keeps a parent value.

    Parameters
    ----------
    parent_one, parent_two : FloatArray
        Parent matrices of equal shape (n_pairs, n_variables), finite.
    rng : Generator
        Random generator of the coordinate decisions.
    fitness_one, fitness_two : FloatArray | None
        Ignored.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Two child matrices of the parent shape, in couple order.

    Raises
    ------
    ValueError
        The parent matrices differ in shape or hold a non-finite value.
    """

    del fitness_one, fitness_two
    parent_one, parent_two = _paired_parents(parent_one, parent_two)
    use_one = rng.random(parent_one.shape) < 0.5
    return np.where(use_one, parent_one, parent_two), np.where(use_one, parent_two, parent_one)


def boundary_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, rng: Generator
) -> FloatArray:
    """Move one random coordinate of each row to its lower or upper bound, with equal probability.

    Parameters
    ----------
    parents : FloatArray
        Rows to mutate, shape (n_parents, n_variables). The input is not changed.
    lower, upper : FloatArray
        Bounds of each variable, shape (n_variables,).
    rng : Generator
        Random generator of the coordinate and bound draws.

    Returns
    -------
    FloatArray
        Mutated copy with the shape and row order of ``parents``. An empty matrix is returned
        unchanged.
    """

    children = parents.copy()
    if children.shape[0] == 0:
        return children
    indices = rng.integers(0, children.shape[1], size=children.shape[0])
    rows = np.arange(children.shape[0])
    select_upper = rng.random(children.shape[0]) < 0.5
    children[rows, indices] = np.where(select_upper, upper[indices], lower[indices])
    return children


def laplace_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    rng: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
    location: float = 0.0,
    scale: float = 0.15,
    integer_scale: float = 0.35,
    integer_variables: ArrayLike | None = None,
    truncate: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Shift both parents by a Laplace draw times their absolute coordinate difference.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    parent_one, parent_two : FloatArray
        Finite parent matrices of equal shape (n_pairs, n_variables).
    rng : Generator
        Random generator for independent draws per pair and coordinate.
    fitness_one, fitness_two : FloatArray | None
        Not used by this operator.
    location : float, default=0.0
        Finite center of the Laplace distribution.
    scale, integer_scale : float, default=0.15, 0.35
        Positive finite Laplace scales for continuous and integer variables, respectively.
    integer_variables : array_like | None, default=None
        Vector of unique zero-based integer column indices. None means all columns are continuous.
    truncate : bool, default=True
        False keeps fractional integer coordinates for a subsequent power mutation.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Children of the parent shape. They can leave the box. The solver clips them.

    Raises
    ------
    TypeError, ValueError
        An argument is outside its domain or a child exceeds the float64 range.
    """
    del fitness_one, fitness_two
    first, second = _paired_parents(parent_one, parent_two)
    location = _as_real_scalar(location, name="location")
    if not np.isfinite(location):
        raise ValueError("location must be finite.")
    if not isinstance(truncate, bool):
        raise TypeError("truncate must be a boolean.")
    indices = _integer_columns(integer_variables, first.shape[1])
    scales = np.full(first.shape[1], _positive_parameter(scale, "scale"))
    scales[indices] = _positive_parameter(integer_scale, "integer_scale")
    with np.errstate(over="ignore", invalid="ignore"):
        shift = rng.laplace(location, scales, size=first.shape) * np.abs(first - second)
        child_one, child_two = first + shift, second + shift
    if not np.all(np.isfinite(child_one)) or not np.all(np.isfinite(child_two)):
        raise ValueError("Laplace crossover exceeded the float64 range.")
    if truncate:
        _truncate_integers(child_one, indices, rng)
        _truncate_integers(child_two, indices, rng)
    return child_one, child_two


def power_mutation(
    parents: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    rng: Generator,
    *,
    exponent: float = 10.0,
    integer_exponent: float = 4.0,
    integer_variables: ArrayLike | None = None,
) -> FloatArray:
    """Move each coordinate toward a bound by a uniform draw raised to a power.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    parents : FloatArray
        Finite rows inside the box, shape (n_parents, n_variables). Integer columns can still
        hold fractional values from crossover.
    lower, upper : FloatArray
        Finite bounds, shape (n_variables,). Each integer interval must contain an integer.
    rng : Generator
        Random generator for independent direction, step and truncation draws.
    exponent, integer_exponent : float, default=10.0, 4.0
        Positive finite powers for continuous and integer variables, respectively.
    integer_variables : array_like | None, default=None
        Vector of unique zero-based integer column indices. None means all columns are continuous.

    Returns
    -------
    FloatArray
        Children of the parent shape, inside the bounds after integer truncation.

    Raises
    ------
    TypeError, ValueError
        An argument is outside its domain or a distance to a bound exceeds the float64 range.
    """
    parents = as_samples(parents, name="parents")
    lower = as_float_array(lower, name="lower")
    upper = as_float_array(upper, name="upper")
    if (
        lower.shape != (parents.shape[1],)
        or upper.shape != lower.shape
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower > upper)
    ):
        raise ValueError("lower and upper must give finite ordered bounds for each column.")
    indices = _integer_columns(integer_variables, parents.shape[1])
    integer_lower, integer_upper = np.ceil(lower[indices]), np.floor(upper[indices])
    if np.any(integer_lower > integer_upper):
        raise ValueError("An integer variable has no integer inside its bounds.")
    powers = np.full(parents.shape[1], _positive_parameter(exponent, "exponent"))
    powers[indices] = _positive_parameter(integer_exponent, "integer_exponent")
    with np.errstate(over="ignore"):
        down, up = parents - lower, upper - parents
    if (
        np.any(down < 0)
        or np.any(up < 0)
        or not np.all(np.isfinite(down))
        or not np.all(np.isfinite(up))
    ):
        raise ValueError("parents must lie inside the bounds at finite distances from them.")

    fraction = rng.random(parents.shape) ** powers
    # Compare down / up with a uniform draw without division, also at a fixed coordinate.
    toward_lower = down < rng.random(parents.shape) * up
    children: FloatArray = np.clip(
        parents + fraction * np.where(toward_lower, -down, up), lower, upper
    )
    _truncate_integers(children, indices, rng)
    children[:, indices] = np.clip(children[:, indices], integer_lower, integer_upper)
    return children


def _integer_columns(integer_variables: ArrayLike | None, dimension: int) -> IntArray:
    """Return unique integer indices for the mixed-integer operators."""
    if integer_variables is None:
        return np.empty(0, dtype=np.int64)
    indices = as_integer_array(
        integer_variables, name="integer_variables", ndim=1, minimum=0, maximum=dimension - 1
    )
    if np.unique(indices).size != indices.size:
        raise ValueError("integer_variables must not contain duplicates.")
    return indices


def _positive_parameter(value: float, name: str) -> float:
    """Validate a Laplace scale or a mutation exponent."""
    value = _as_real_scalar(value, name=name)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def _truncate_integers(children: FloatArray, indices: IntArray, rng: Generator) -> None:
    """Choose floor or ceiling in place, drawing only for fractional integer coordinates."""
    if indices.size:
        values = children[:, indices]
        rows, columns = np.nonzero(values != np.floor(values))
        children[rows, indices[columns]] = np.floor(values[rows, columns]) + rng.integers(
            2, size=rows.size
        )


def _number_of_couples(value: int | float) -> int:
    """Return ``floor(value)`` of a finite real count at least 0; no partial couple exists.

    Raises
    ------
    ValueError
        The value is boolean, complex, not numeric, not finite, or negative.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, (complex, np.complexfloating))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("number_of_couples must be a finite nonnegative real scalar.")
    return int(np.floor(value))


def _paired_parents(parent_one: ArrayLike, parent_two: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return two finite parent matrices of equal two-dimensional shape.

    Broadcasting is rejected, so row i of each matrix is couple i.

    Raises
    ------
    ValueError
        A matrix is not two-dimensional, the shapes differ, or a value is not finite.
    """
    first = as_float_array(parent_one, name="parent_one")
    second = as_float_array(parent_two, name="parent_two")
    if (
        first.ndim != 2
        or second.shape != first.shape
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
    ):
        raise ValueError("parent_one and parent_two must be equal finite paired matrices")
    return first, second


def _callback_arguments(value: Mapping[str, object] | None, name: str) -> dict[str, object]:
    """Return a shallow copy of operator keyword options as a dictionary; None gives ``{}``.

    The copy protects the caller's mapping; nested values stay shared.

    Raises
    ------
    TypeError
        The value is not a mapping, or a key is not a string.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping when supplied.")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings.")
    return dict(value)
