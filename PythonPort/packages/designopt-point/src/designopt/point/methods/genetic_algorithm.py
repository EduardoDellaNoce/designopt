"""Minimize a bounded scalar objective with genetic selection, crossover,
mutation, and survivor selection.

Preserve valid initial population rows and sample missing rows.
An initial matrix with shape (0, n_variables) requests a fully generated population.
Return the best observed design, initial/final populations, counts, stopping
evidence, and generation history.
Default operators are normalized_fitness, roulette_wheel_selection,
heuristic_crossover, and uniform_mutation.
Project crossover offspring and mutated candidates to the design domain.
Evaluate only candidate rows selected for crossover or mutation.
The mutation callback receives the selected matrix on every generation,
including an empty matrix when no row is selected.

Fitness converts minimization objectives into selection weights.
Selection produces parent pairs, crossover combines parents, and mutation
changes selected coordinates.
A trial replaces its corresponding member if its objective improves or the
member exceeds maximum_population_age.
Track the best design separately so an age replacement cannot lose the reported
incumbent (best candidate so far).
The default criterion compares the current population's objective range.
Small population spread can occur before the relevant region is explored and
does not certify global optimality.

GeneticIteration separates parent fitness and indices, crossover offspring,
mutated candidates, and final survivors.
Design matrices have shape (population_size, n_variables).
Masks select individuals, and parent_indices contains one row per couple.
These fields describe successive stages rather than one simultaneous population
state.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[[0.0], [0.5], [1.5], [2.0]], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import genetic_algorithm, GeneticAlgorithmOptions
>>> result = genetic_algorithm(problem, options=GeneticAlgorithmOptions(
...     population_size=4, max_iterations=3, generator=np.random.default_rng(7),
... ))
>>> bool(result.objective_value <= 0.25 + 1e-12)
True
>>> first_generation = result.history[0]
>>> bool(np.all(problem.bounds.contains(first_generation.population)))
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import Parameter, signature

import numpy as np
from numpy.random import Generator

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._population import (
    IndexArray,
    PopulationConvergence,
    PopulationSampler,
    _generator,
    _initialize_population,
    _population_has_converged,
    _population_result,
)
from designopt.point.options import PopulationOptions, _validate_integer
from designopt.point.problem import (
    BoolArray,
    FloatArray,
    IntArray,
    OptimizationProblem,
    _as_real_array,
    _as_real_scalar,
    _normalize_real_fields,
)
from designopt.point.results import (
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class GeneticAlgorithmOptions(PopulationOptions):
    """Configure genetic variation and population replacement age.

    Default crossover_rate=1 applies crossover to every selected pair, and
    mutation_rate=0.5 selects individual rows for mutation.
    maximum_population_age=10 allows forced replacement after the member age
    exceeds ten.
    Inherited PopulationOptions supplies 40 members, 100 generations,
    population_tolerance=1e-5, evaluation policy, generator, and retention
    controls.
    Rates choose attempted variation; objective and age comparisons decide which
    candidates survive.

    Attributes
    ----------
    crossover_rate : float
        Probability that a pair of parents produces offspring by crossover
        rather than being copied through unchanged.
    mutation_rate : float
        Per-individual probability of random mutation applied to offspring.
    maximum_population_age : int
        Number of consecutive generations an individual may survive before
        it is forced out of the population.
    """

    crossover_rate: float = 1.0
    mutation_rate: float = 0.5
    maximum_population_age: int = 10

    def __post_init__(self) -> None:
        """Validate variation probabilities and the integer replacement-age limit.

        Check inherited population controls and freeze the configuration.
        Probability bounds define valid variation decisions.
        The age limit controls forced replacement.

        Raises
        ------
        TypeError, ValueError
            A population or genetic control has an unsupported type or value.
        """
        _normalize_real_fields(self)
        PopulationOptions.__post_init__(self)
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must lie in [0, 1].")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must lie in [0, 1].")
        _validate_integer(self.maximum_population_age, "maximum_population_age", 0)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GeneticIteration(PopulationIteration):
    """Record the genetic operators and replacement decisions for one generation.

    Fitness and parent indices describe the starting population.
    offspring and mutated contain projected intermediate designs.
    survivor_is_new selects replacements, including age-driven replacements that
    need not improve the objective.
    population and population_age describe the survivors.
    point remains the best design observed across the full run.

    Attributes
    ----------
    fitness : FloatArray
        Parent-population fitness before selection, shape (n_population,).
    parent_indices : IntArray
        Indices into the parent population, shape (n_couples, 2).
    crossover_factors : FloatArray
        Random crossover decision values, one per selected couple.
    crossover_is_offspring : BoolArray
        Per-individual mask identifying rows produced by crossover.
    offspring : FloatArray
        Projected designs after crossover and before mutation, shape (n_population, n_variables).
    mutation_factors : FloatArray
        Random mutation decision values, one per individual.
    mutation_is_mutated : BoolArray
        Per-individual mask selecting offspring for mutation.
    mutated : FloatArray
        Projected candidate designs after mutation, before survivor selection.
    survivor_is_new : BoolArray
        Per-individual mask of accepted replacements, including age replacements.
    population_age : IntArray
        Survivor ages after selection; newly accepted individuals have age one.
    """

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


FitnessFunction = Callable[..., FloatArray]


SelectionFunction = Callable[..., IndexArray]


CrossoverFunction = Callable[..., tuple[FloatArray, FloatArray]]


MutationFunction = Callable[..., FloatArray]


def normalized_fitness(objectives: object, *, exponent: float = 1.0) -> FloatArray:
    """Convert minimization objectives to nonnegative normalized selection weights.

    Flatten objective values and require a nonempty finite array and positive
    finite exponent.
    Rescale values before subtracting their extrema to reduce overflow risk.
    Map the best objective to one, the worst to zero, and a constant population to
    all ones.
    Raise normalized weights to exponent; larger exponents favor lower objectives
    more strongly.

    Parameters
    ----------
    objectives : object
        Finite objective values, flattened to one value per individual.
    exponent : float
        Finite positive power applied to the normalized fitness values. Values above
        one increase selection pressure toward lower objectives, while values
        between zero and one flatten nonzero fitness differences.

    Returns
    -------
    FloatArray
        Nonnegative fitness vector with shape ``(n_individuals,)``. The best
        minimization objective maps to one, the worst to zero, and a constant
        population maps entirely to one.
    """

    values = _as_real_array(objectives, name="objectives").reshape(-1)
    exponent = _as_real_scalar(exponent, name="exponent")
    if not np.all(np.isfinite(values)) or values.size == 0:
        raise ValueError("objectives must contain finite values.")
    if not np.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("exponent must be finite and positive.")
    if np.max(values) == np.min(values):
        return np.ones_like(values)
    scale = float(np.max(np.abs(values)))
    scaled = values / scale
    spread = float(np.max(scaled) - np.min(scaled))
    fitness = (np.max(scaled) - scaled) / spread
    return np.maximum(fitness, 0.0) ** exponent


def roulette_wheel_selection(
    fitness: FloatArray,
    generator: Generator,
    *,
    number_of_couples: int | float | None = None,
) -> IndexArray:
    """Draw fitness-weighted parent pairs with distinct members within each pair.

    Require finite nonnegative vector weights with a positive sum and a NumPy
    random Generator.
    Use half the population size, rounded down, when number_of_couples is omitted.
    Otherwise, round its finite nonnegative scalar down to an integer count.
    Draw the first member from all weights, then exclude it from the second draw.
    If remaining weights sum to zero, sample the other members uniformly.
    Different pairs can repeat the same members.
    Rescale by the largest weight before normalization to prevent sum overflow.
    Common positive weight scaling therefore preserves selection probabilities.

    Parameters
    ----------
    fitness : FloatArray
        One-dimensional, finite, nonnegative selection weights, one per
        individual. At least one weight must be positive.
    generator : Generator
        NumPy Generator supplying parent-selection draws; an integer seed is not accepted here.
    number_of_couples : int | float | None
        Finite nonnegative count rounded down to complete parent pairs.
        If omitted, use half the population size rounded down.

    Returns
    -------
    IndexArray
        Zero-based (first index is 0) parent indices with shape ``(number_of_couples, 2)``.
        Parents are distinct within each row; rows are sampled independently.
    """

    raw_values = np.asarray(fitness)
    is_vector = raw_values.ndim <= 1 or (raw_values.ndim == 2 and 1 in raw_values.shape)
    if (
        not np.issubdtype(raw_values.dtype, np.number)
        or np.issubdtype(raw_values.dtype, np.complexfloating)
        or not is_vector
    ):
        raise ValueError("fitness must be a finite real numeric vector.")
    values = _as_real_array(raw_values, name="fitness").reshape(-1)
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
    first_parents = generator.choice(values.size, size=couples, replace=True, p=probabilities)
    pairs = np.empty((couples, 2), dtype=np.int64)
    pairs[:, 0] = first_parents
    for row, first_parent in enumerate(first_parents):
        second_probabilities = probabilities.copy()
        second_probabilities[first_parent] = 0.0
        second_total = float(np.sum(second_probabilities))
        if second_total <= 0.0:
            second_probabilities = np.ones(values.size, dtype=np.float64)
            second_probabilities[first_parent] = 0.0
            second_total = float(np.sum(second_probabilities))
        pairs[row, 1] = generator.choice(
            values.size,
            p=second_probabilities / second_total,
        )
    return pairs


def heuristic_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    generator: Generator,
    *,
    fitness_one: FloatArray,
    fitness_two: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Copy the fitter parent and extrapolate a second child away from the worse
    parent.

    Require equal finite paired parent matrices and one finite fitness value per
    parent row.
    On equal fitness, select parent_two as the better parent.
    Draw one uniform extrapolation factor per pair.
    The extrapolated child can leave the parental box; the optimizer separately
    projects its candidate designs.

    Parameters
    ----------
    parent_one : FloatArray
        First parent matrix, shape ``(n_pairs, n_variables)``.
    parent_two : FloatArray
        Second parent matrix with the same shape and pair ordering.
    generator : Generator
        NumPy Generator supplying extrapolation factors.
    fitness_one : FloatArray
        Fitness vector for the first parents, shape ``(n_pairs,)``.
    fitness_two : FloatArray
        Fitness vector for the second parents, shape ``(n_pairs,)``.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Fitter-parent copies and extrapolated children, respectively, each
        with the same shape and pair ordering as the parent matrices.
    """

    parent_one, parent_two = _paired_parents(parent_one, parent_two)
    first_fitness = _as_real_array(fitness_one, name="fitness_one")
    second_fitness = _as_real_array(fitness_two, name="fitness_two")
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
    factor = generator.random((parent_one.shape[0], 1))
    child_one = better.copy()
    child_two = better + factor * (better - worse)
    return child_one, child_two


def uniform_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, generator: Generator
) -> FloatArray:
    """Replace one selected coordinate per parent row with a uniform bounded value.

    Copy the parent matrix and use the supplied NumPy Generator for coordinate and
    value draws.
    Return the same shape and row order; return an empty parent matrix unchanged.
    Uniform resampling explores a coordinate without using objective derivatives.

    Parameters
    ----------
    parents : FloatArray
        Parent matrix with one design per row with shape ``(n_parents, n_variables)``.
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    generator : Generator
        NumPy Generator supplying coordinate and bounded-value draws.

    Returns
    -------
    FloatArray
        Mutated copy with the same shape and row order as ``parents``. Exactly
        one randomly selected variable per nonempty row is resampled uniformly
        between its corresponding bounds.
    """

    children = _as_real_array(parents, name="parents").copy()
    lower = _as_real_array(lower, name="lower")
    upper = _as_real_array(upper, name="upper")
    if children.shape[0] == 0:
        return children
    indices = generator.integers(0, children.shape[1], size=children.shape[0])
    rows = np.arange(children.shape[0])
    children[rows, indices] = generator.uniform(lower[indices], upper[indices])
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
    """Minimize a bounded scalar with configurable genetic operators and retained
    global-best evidence.

    Use valid initial rows, sample only missing population rows, and project
    designs to the problem domain.
    Run fitness, parent selection, crossover, mutation, and age/objective survivor
    comparisons each generation.
    Call mutation_function with the selected matrix even when no row is selected.
    Return the best observed design, initial/final populations, counts, status, and
    generation history.
    Population-spread convergence measures agreement among current observations
    rather than global optimality.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : GeneticAlgorithmOptions | None
        Population and generation budgets, convergence tolerance, operator rates,
        age limit, evaluation policy, and generator. If omitted, use
        :class:`GeneticAlgorithmOptions` defaults.
    fitness_function : FitnessFunction
        Callback that converts the current objective vector into one fitness
        value per individual. It receives ``fitness_options`` as keywords.
    selection_function : SelectionFunction
        Callback that receives the fitness vector, random generator, and
        ``selection_options`` and returns zero-based (first index is 0) parent-index pairs.
    crossover_function : CrossoverFunction
        Callback that receives paired parent matrices, the random generator,
        and ``crossover_options`` and returns two child matrices. Parent
        fitness arrays are also supplied when the callback accepts them.
    mutation_function : MutationFunction
        Callback that receives selected offspring, the variable bounds, the
        random generator, and ``mutation_options`` and returns mutated designs.
    fitness_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``fitness_function``; omitted means no
        extra arguments.
    selection_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``selection_function``; omitted means
        no extra arguments.
    crossover_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``crossover_function``; omitted means
        no extra arguments.
    mutation_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``mutation_function``; omitted means no
        extra arguments.
    sampling_function : PopulationSampler | None
        Optional ``(problem, missing_count, generator, sampling_options) -> samples``
        callback. Keep supplied initial rows and request only missing rows.
        Return finite real samples with shape ``(missing_count, n_variables)``.
        The method projects all initial designs to box and integer restrictions.
        If no rows are missing, the sampler is not called.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as the sampling callback's fourth positional
        argument.
    convergence_function : PopulationConvergence | None
        Optional callback returning true to request convergence. The compact form
        is ``(values, tolerance, iteration, convergence_options) -> bool``.
        values contains current evaluator scalars; iteration starts at one.
        The full form receives eight positional arguments in this order:
        current best design, previous best design, current best scalar, previous
        best scalar, current population, previous population, current population
        scalars, and previous population scalars. Arrays are copies; unavailable
        previous states are None. Full-form options are expanded as keywords.
        Select the full form when the signature has at least eight positional
        parameters or a parameter named optimum_candidate. Otherwise, use the
        compact form. A convergence decision remains subject to final feasibility.
    convergence_options : Mapping[str, object] | None
        Dictionary-like setting names and values. For compact callbacks, pass this mapping
        as the fourth positional argument.
        For eight-state callbacks, expand this mapping into keyword arguments.

    Returns
    -------
    PopulationOptimizationResult
        Best design and objective, initial and final populations, and their objectives.
        Include termination status, evaluation counts, and retained generation records.
    """

    options = GeneticAlgorithmOptions() if options is None else options
    generator = _generator(options.generator)
    fitness_arguments = _callback_arguments(fitness_options, "fitness_options")
    selection_arguments = _callback_arguments(selection_options, "selection_options")
    crossover_arguments = _callback_arguments(crossover_options, "crossover_options")
    mutation_arguments = _callback_arguments(mutation_options, "mutation_options")
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    population = _initialize_population(
        problem,
        options.population_size,
        generator,
        sampling_function,
        {} if sampling_options is None else sampling_options,
    )
    initial_population = population.copy()
    values, initial_evaluations = evaluator.evaluate(population)
    evaluations = list(initial_evaluations)
    initial_values = values.copy()
    ages = np.ones(options.population_size, dtype=np.int64)
    best_index = int(np.argmin(values))
    best_point = population[best_index].copy()
    best_objective_value = float(values[best_index])
    initial_point = best_point.copy()
    initial_objective_value = best_objective_value
    history: list[GeneticIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    for iteration in range(1, options.max_iterations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_objective_value = best_objective_value
        fitness = _as_real_array(
            fitness_function(values, **fitness_arguments), name="fitness_function"
        )
        if fitness.shape != (options.population_size,) or not np.all(np.isfinite(fitness)):
            raise ValueError("fitness_function must return one finite value per population row.")
        raw_parent_indices = _as_real_array(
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
            child_one, child_two = _call_crossover(
                crossover_function,
                population[selected[:, 0]],
                fitness[selected[:, 0]],
                population[selected[:, 1]],
                fitness[selected[:, 1]],
                generator,
                crossover_arguments,
            )
            child_rows = np.flatnonzero(np.repeat(perform, 2))
            combined = np.empty((2 * np.count_nonzero(perform), population.shape[1]))
            for rows, child in ((slice(0, None, 2), child_one), (slice(1, None, 2), child_two)):
                child = _as_real_array(child, name="crossover_function")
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
        offspring = problem.project(offspring)
        mutation_factors = generator.random((options.population_size,))
        mutate = mutation_factors < options.mutation_rate
        mutated = offspring.copy()
        mutation = _as_real_array(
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
        mutated = problem.project(mutated)
        changed |= mutate
        candidate_values = values.copy()
        candidate_records = list(evaluations)
        if np.any(changed):
            new_values, new_records = evaluator.evaluate(mutated[changed])
            candidate_values[changed] = new_values
            for index, record in zip(np.flatnonzero(changed), new_records, strict=True):
                candidate_records[int(index)] = record
        ages += 1
        use_new = (candidate_values < values) | (ages > options.maximum_population_age)
        population[use_new] = mutated[use_new]
        values[use_new] = candidate_values[use_new]
        ages[use_new] = 1
        for index in np.flatnonzero(use_new):
            evaluations[int(index)] = candidate_records[int(index)]
        generation_best = int(np.argmin(values))
        if values[generation_best] < best_objective_value:
            best_objective_value = float(values[generation_best])
            best_point = population[generation_best].copy()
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
                survivor_is_new=use_new,
                population_age=ages,
                population=population,
                population_objectives=values,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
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
        ):
            status = OptimizationStatus.CONVERGED
            break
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
    )


def inverse_fitness(objectives: object) -> FloatArray:
    """Return the reciprocal of each flattened objective value.

    Use NumPy division directly without positivity, finiteness, or zero guards.
    Zero objectives can give infinity and negative objectives can give negative
    fitness.
    Weighted selection requires suitable positive objectives; this transform does
    not enforce that requirement.

    Parameters
    ----------
    objectives : object
        Objective values flattened to one value per individual.

    Returns
    -------
    FloatArray
        Reciprocal fitness vector with shape ``(n_individuals,)``. NumPy's
        division semantics apply to zero and signed objective values.
    """

    values = _as_real_array(objectives, name="objectives").reshape(-1)
    return 1.0 / values


def arithmetic_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    generator: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return two complementary convex parent averages per pair.

    Require matching finite paired parent matrices and draw one uniform factor per
    pair.
    Ignore the optional fitness arrays.
    Each offspring stays in the coordinate box containing its two parents because
    its weights sum to one.

    A convex average uses nonnegative weights that sum to one.
    This keeps each coordinate between the corresponding parental values. Each factor has one
    column, a singleton dimension. NumPy broadcasting reuses that factor across every coordinate
    in the paired row.

    Parameters
    ----------
    parent_one : FloatArray
        First parent matrix, shape ``(n_pairs, n_variables)``.
    parent_two : FloatArray
        Second parent matrix with the same shape and pair ordering.
    generator : Generator
        NumPy Generator supplying one convex weight per pair.
    fitness_one : FloatArray | None
        Unused first-parent fitness array, accepted for the crossover interface.
    fitness_two : FloatArray | None
        Unused second-parent fitness array, accepted for the crossover interface.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Two child matrices with the same shape and row ordering as the parent
        matrices. Each paired row uses complementary convex weights.
    """

    del fitness_one, fitness_two
    parent_one, parent_two = _paired_parents(parent_one, parent_two)
    factor = generator.random((parent_one.shape[0], 1))
    return (
        factor * parent_one + (1.0 - factor) * parent_two,
        factor * parent_two + (1.0 - factor) * parent_one,
    )


def variable_exchange_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    generator: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return paired children by randomly exchanging parent coordinates.

    Require matching finite parent matrices and ignore optional fitness arrays.
    Choose each coordinate source with probability one-half and give the other
    child the opposite parent's value.
    Every offspring coordinate therefore preserves one of the corresponding parent
    values.

    Parameters
    ----------
    parent_one : FloatArray
        First parent matrix, shape ``(n_pairs, n_variables)``.
    parent_two : FloatArray
        Second parent matrix with the same shape and pair ordering.
    generator : Generator
        NumPy Generator supplying coordinate-source decisions.
    fitness_one : FloatArray | None
        Unused first-parent fitness array, accepted for the crossover interface.
    fitness_two : FloatArray | None
        Unused second-parent fitness array, accepted for the crossover interface.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Two child matrices with the parent shape. At every element, one child
        receives parent one's value and the other receives parent two's value.
    """

    del fitness_one, fitness_two
    parent_one, parent_two = _paired_parents(parent_one, parent_two)
    use_one = generator.random(parent_one.shape) < 0.5
    return np.where(use_one, parent_one, parent_two), np.where(use_one, parent_two, parent_one)


def boundary_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, generator: Generator
) -> FloatArray:
    """Move one random coordinate per parent row to its lower or upper bound.

    Copy the parent matrix and use equal probability for the two endpoints.
    Return an empty parent matrix unchanged.
    Endpoint mutation explores boundary values without derivative information.

    Parameters
    ----------
    parents : FloatArray
        Parent matrix with one design per row with shape ``(n_parents, n_variables)``.
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    generator : Generator
        NumPy Generator supplying coordinate and endpoint decisions.

    Returns
    -------
    FloatArray
        Mutated copy with the same shape and row order as ``parents``. Exactly
        one randomly selected variable per nonempty row is set to either its
        lower or upper bound.
    """

    children = parents.copy()
    if children.shape[0] == 0:
        return children
    indices = generator.integers(0, children.shape[1], size=children.shape[0])
    rows = np.arange(children.shape[0])
    select_upper = generator.random(children.shape[0]) < 0.5
    children[rows, indices] = np.where(select_upper, upper[indices], lower[indices])
    return children


def _number_of_couples(value: int | float) -> int:
    """Return a nonnegative integer mating-pair count by rounding down.

    Require a finite real scalar, reject boolean values, and allow zero.
    Fractional counts specify no partial pair.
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


def _paired_parents(parent_one: object, parent_two: object) -> tuple[FloatArray, FloatArray]:
    """Return validated matching finite parent-row matrices.

    Require two-dimensional parent_one and the same shape for parent_two.
    Reject implicit broadcasting so every row identifies exactly one paired couple.
    """
    first = _as_real_array(parent_one, name="parent_one")
    second = _as_real_array(parent_two, name="parent_two")
    if (
        first.ndim != 2
        or second.shape != first.shape
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
    ):
        raise ValueError("parent_one and parent_two must be equal finite paired matrices")
    return first, second


def _callback_arguments(value: Mapping[str, object] | None, name: str) -> dict[str, object]:
    """Copy callback keyword options into a dictionary.

    If value is None, return an empty dictionary.
    Otherwise, require a mapping with string keys.
    Adding or replacing dictionary entries leaves the caller's mapping unchanged. Nested option
    objects remain shared. Copying entries while sharing nested objects is a shallow copy.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping when supplied.")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings.")
    return dict(value)


def _call_crossover(
    crossover_function: CrossoverFunction,
    parent_one: FloatArray,
    fitness_one: FloatArray,
    parent_two: FloatArray,
    fitness_two: FloatArray,
    generator: Generator,
    crossover_options: Mapping[str, object],
) -> tuple[FloatArray, FloatArray]:
    """Invoke crossover with parent rows, a generator, and supported fitness keywords.

    Copy crossover_options and reject attempts to override fitness_one or
    fitness_two.
    Supply a parent-fitness array only when parameter inspection finds that keyword
    or a general keyword parameter.
    Return the callback's paired offspring matrices for the optimizer to validate.
    """
    arguments = dict(crossover_options)
    for name, value in (("fitness_one", fitness_one), ("fitness_two", fitness_two)):
        if name in arguments:
            raise ValueError(f"crossover_options cannot override the reserved {name!r} value.")
        if _accepts_keyword(crossover_function, name):
            arguments[name] = value
    return crossover_function(parent_one, parent_two, generator, **arguments)


def _accepts_keyword(function: Callable[..., object], name: str) -> bool:
    """Check whether a callable accepts the named keyword.

    Return true for an explicit non-positional-only parameter or a variable-keyword
    parameter.
    If its parameter list cannot be inspected, return false without invoking the callable. This
    accepted parameter list is the callable signature.

    Positional-only parameters cannot receive arguments by name.
    A variable-keyword parameter accepts additional named arguments, as Python **kwargs does.
    """
    try:
        parameters = signature(function).parameters
    except (TypeError, ValueError):
        return False
    if any(parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    parameter = parameters.get(name)
    return parameter is not None and parameter.kind is not Parameter.POSITIONAL_ONLY
