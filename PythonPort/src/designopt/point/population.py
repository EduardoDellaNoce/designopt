"""Inspectable genetic, differential-evolution, and particle-swarm methods.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from inspect import Parameter, signature

import numpy as np
from numpy.random import Generator, default_rng
from numpy.typing import NDArray

from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.options import (
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    ParticleSwarmOptions,
)
from designopt.point.problem import FloatArray, OptimizationProblem
from designopt.point.results import (
    DifferentialEvolutionIteration,
    EvaluationCounts,
    GeneticIteration,
    IterationRecord,
    OptimizationStatus,
    ParticleSwarmIteration,
    PopulationOptimizationResult,
)

IndexArray = NDArray[np.int64]
FitnessFunction = Callable[..., FloatArray]
SelectionFunction = Callable[..., IndexArray]
CrossoverFunction = Callable[..., tuple[FloatArray, FloatArray]]
MutationFunction = Callable[..., FloatArray]
PopulationSampler = Callable[
    [OptimizationProblem, int, Generator, Mapping[str, object]], FloatArray
]
PopulationConvergence = Callable[..., bool]


def convergence_criterion_max_population_variance(
    optimum_candidate: object,
    optimum_candidate_previous: object | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: object,
    population_previous: object | None,
    objective_value_population: object,
    objective_value_population_previous: object | None,
    *,
    tolerance: float = 1e-5,
) -> bool:
    """Return whether the current population objective range is within tolerance.

    Parameters
    ----------
    optimum_candidate : object
        Best design in the current generation. Accepted for compatibility with
        the common population-convergence callback signature but not used by
        this criterion.
    optimum_candidate_previous : object | None
        Best design in the preceding generation, or ``None`` when unavailable.
        This criterion does not inspect the design.
    optimum_objective_value : float
        Best objective value in the current generation. This criterion instead
        examines the complete current objective-value population.
    optimum_objective_value_previous : float | None
        Best objective value in the preceding generation, or ``None`` when
        unavailable. This criterion does not compare successive best values.
    population : object
        Current sample-major population.
    population_previous : object | None
        Population recorded at the preceding generation.
    objective_value_population : object
        Objective values for the current population.
    objective_value_population_previous : object | None
        Objective values for the preceding population.
    tolerance : float
        Maximum permitted range between the largest and smallest current
        population objective values.

    Returns
    -------
    bool
        ``True`` when the current population objective range is no greater
        than ``tolerance``; otherwise ``False``.

    """

    del (
        optimum_candidate,
        optimum_candidate_previous,
        optimum_objective_value,
        optimum_objective_value_previous,
        population,
        population_previous,
        objective_value_population_previous,
    )
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    values = np.asarray(objective_value_population, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("objective_value_population must contain finite values.")
    return float(np.max(values) - np.min(values)) <= tolerance


def convergence_criterion_optimum_candidate_variance(
    optimum_candidate: object,
    optimum_candidate_previous: object | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: object,
    population_previous: object | None,
    objective_value_population: object,
    objective_value_population_previous: object | None,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Return whether successive best objective values differ by at most tolerance.

    Parameters
    ----------
    optimum_candidate : object
        Best design in the current generation. Accepted for compatibility with
        the common population-convergence callback signature but not used by
        this criterion.
    optimum_candidate_previous : object | None
        Best design in the preceding generation, or ``None`` when unavailable.
        Its presence determines whether a successive-generation comparison is
        possible, but the design values themselves are not inspected.
    optimum_objective_value : float
        Best objective value in the current generation.
    optimum_objective_value_previous : float | None
        Best objective value in the preceding generation, or ``None`` when
        unavailable.
    population : object
        Current sample-major population.
    population_previous : object | None
        Population recorded at the preceding generation.
    objective_value_population : object
        Objective values for the current population.
    objective_value_population_previous : object | None
        Objective values for the preceding population.
    tolerance : float
        Maximum permitted absolute change in the best objective value between
        successive generations.

    Returns
    -------
    bool
        ``True`` when a preceding best design and objective are available and
        the absolute change in best objective is no greater than ``tolerance``;
        otherwise ``False``.

    """

    del (
        optimum_candidate,
        population,
        population_previous,
        objective_value_population,
        objective_value_population_previous,
    )
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    if optimum_candidate_previous is None or optimum_objective_value_previous is None:
        return False
    return (
        abs(float(optimum_objective_value) - float(optimum_objective_value_previous)) <= tolerance
    )


def normalized_fitness(objectives: object, *, exponent: float = 1.0) -> FloatArray:
    """Map minimization objectives to nonnegative roulette-wheel fitness.

    Parameters
    ----------
    objectives : object
        Sample-major objective values, one objective per column.
    exponent : float
        Power applied to the linearly normalized fitness values. Values above
        one increase selection pressure toward lower objectives, while values
        between zero and one flatten nonzero fitness differences.

    Returns
    -------
    FloatArray
        Nonnegative fitness vector with shape ``(n_individuals,)``. The best
        minimization objective maps to one, the worst to zero, and a constant
        population maps entirely to one.

    """

    values = np.asarray(objectives, dtype=np.float64).reshape(-1)
    spread = float(np.max(values) - np.min(values))
    if spread <= np.finfo(np.float64).eps:
        return np.ones_like(values)
    fitness = (np.max(values) - values) / spread
    return np.maximum(fitness, 0.0) ** exponent


def inverse_fitness(objectives: object) -> FloatArray:
    """Return the reciprocal of each objective value.

    Parameters
    ----------
    objectives : object
        Sample-major objective values, one objective per column.

    Returns
    -------
    FloatArray
        Reciprocal fitness vector with shape ``(n_individuals,)``. NumPy's
        division semantics apply to zero and signed objective values.

    """

    values = np.asarray(objectives, dtype=np.float64).reshape(-1)
    return 1.0 / values


def roulette_wheel_selection(
    fitness: FloatArray,
    generator: Generator,
    *,
    number_of_couples: int | float | None = None,
) -> IndexArray:
    """Select fitness-weighted pairs with distinct parents within each pair.

    Parameters
    ----------
    fitness : FloatArray
        One-dimensional, finite, nonnegative selection weights, one per
        individual. At least one weight must be positive.
    generator : Generator
        Integer seed or NumPy generator controlling random operations.
    number_of_couples : int | float | None
        Number of parent pairs to draw. An integer-valued nonnegative number is
        required; when omitted, half the population size rounded down is used.

    Returns
    -------
    IndexArray
        Zero-based parent indices with shape ``(number_of_couples, 2)``.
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
    values = np.asarray(raw_values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("fitness must be a finite real numeric vector.")
    if np.any(values < 0.0):
        raise ValueError("fitness values must be nonnegative.")
    total_fitness = float(np.sum(values))
    if total_fitness <= 0.0:
        raise ValueError("the sum of fitness values must be positive.")
    couples = (
        values.size // 2 if number_of_couples is None else _number_of_couples(number_of_couples)
    )
    if couples > 0 and values.size < 2:
        raise ValueError("at least two individuals are required to form a pair.")

    probabilities = values / total_fitness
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


def arithmetic_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    generator: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Create two convex-combination children for every parent pair.

    Parameters
    ----------
    parent_one : FloatArray
        First parent design vector.
    parent_two : FloatArray
        Second parent design vector.
    generator : Generator
        Integer seed or NumPy generator controlling random operations.
    fitness_one : FloatArray | None
        Fitness associated with the first parent.
    fitness_two : FloatArray | None
        Fitness associated with the second parent.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Two child matrices with the same shape and row ordering as the parent
        matrices. Each paired row uses complementary convex weights.

    """

    del fitness_one, fitness_two
    factor = generator.random((parent_one.shape[0], 1))
    return (
        factor * parent_one + (1.0 - factor) * parent_two,
        factor * parent_two + (1.0 - factor) * parent_one,
    )


def heuristic_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    generator: Generator,
    *,
    fitness_one: FloatArray,
    fitness_two: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Preserve the fitter parent and extrapolate away from the worse parent.

    Parameters
    ----------
    parent_one : FloatArray
        First parent design vector.
    parent_two : FloatArray
        Second parent design vector.
    generator : Generator
        Integer seed or NumPy generator controlling random operations.
    fitness_one : FloatArray
        Fitness associated with the first parent.
    fitness_two : FloatArray
        Fitness associated with the second parent.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Fitter-parent copies and extrapolated children, respectively, each
        with the same shape and pair ordering as the parent matrices.

    """

    two_better = np.asarray(fitness_two).reshape(-1, 1) >= np.asarray(fitness_one).reshape(-1, 1)
    better = np.where(two_better, parent_two, parent_one)
    worse = np.where(two_better, parent_one, parent_two)
    factor = generator.random((parent_one.shape[0], 1))
    child_one = better.copy()
    child_two = better + factor * (better - worse)
    return child_one, child_two


def variable_exchange_crossover(
    parent_one: FloatArray,
    parent_two: FloatArray,
    generator: Generator,
    *,
    fitness_one: FloatArray | None = None,
    fitness_two: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Exchange randomly selected variables between paired parents.

    Parameters
    ----------
    parent_one : FloatArray
        First parent design vector.
    parent_two : FloatArray
        Second parent design vector.
    generator : Generator
        Integer seed or NumPy generator controlling random operations.
    fitness_one : FloatArray | None
        Fitness associated with the first parent.
    fitness_two : FloatArray | None
        Fitness associated with the second parent.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Two child matrices with the parent shape. At every element, one child
        receives parent one's value and the other receives parent two's value.

    """

    del fitness_one, fitness_two
    use_one = generator.random(parent_one.shape) < 0.5
    return np.where(use_one, parent_one, parent_two), np.where(use_one, parent_two, parent_one)


def uniform_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, generator: Generator
) -> FloatArray:
    """Replace one random variable in each parent by a uniform bounded value.

    Parameters
    ----------
    parents : FloatArray
        Sample-major parent matrix with shape ``(n_parents, n_variables)``.
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    generator : Generator
        Integer seed or NumPy generator controlling random operations.

    Returns
    -------
    FloatArray
        Mutated copy with the same shape and row order as ``parents``. Exactly
        one randomly selected variable per nonempty row is resampled uniformly
        between its corresponding bounds.

    """

    children = parents.copy()
    if children.shape[0] == 0:
        return children
    indices = generator.integers(0, children.shape[1], size=children.shape[0])
    rows = np.arange(children.shape[0])
    children[rows, indices] = generator.uniform(lower[indices], upper[indices])
    return children


def boundary_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, generator: Generator
) -> FloatArray:
    """Move one random variable of each parent to either bound.

    Parameters
    ----------
    parents : FloatArray
        Sample-major parent matrix with shape ``(n_parents, n_variables)``.
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    generator : Generator
        Integer seed or NumPy generator controlling random operations.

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
    """Minimize a bounded problem with an elitist, age-aware genetic algorithm.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : GeneticAlgorithmOptions | None
        Population/generation budgets, fitness tolerance, crossover/mutation
        rates, age limit, evaluation policy, and generator;
        :class:`GeneticAlgorithmOptions` defaults are used when omitted.
    fitness_function : FitnessFunction
        Callback that converts the current objective vector into one fitness
        value per individual. It receives ``fitness_options`` as keywords.
    selection_function : SelectionFunction
        Callback that receives the fitness vector, random generator, and
        ``selection_options`` and returns zero-based parent-index pairs.
    crossover_function : CrossoverFunction
        Callback that receives paired parent matrices, the random generator,
        and ``crossover_options`` and returns two child matrices. Parent
        fitness arrays are also supplied when the callback accepts them.
    mutation_function : MutationFunction
        Callback that receives selected offspring, the variable bounds, the
        random generator, and ``mutation_options`` and returns mutated designs.
    fitness_options : Mapping[str, object] | None
        Keyword arguments forwarded to ``fitness_function``; omitted means no
        extra arguments.
    selection_options : Mapping[str, object] | None
        Keyword arguments forwarded to ``selection_function``; omitted means
        no extra arguments.
    crossover_options : Mapping[str, object] | None
        Keyword arguments forwarded to ``crossover_function``; omitted means
        no extra arguments.
    mutation_options : Mapping[str, object] | None
        Keyword arguments forwarded to ``mutation_function``; omitted means no
        extra arguments.
    sampling_function : PopulationSampler | None
        Callback used to generate candidate design points.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded to the sampling callback.
    convergence_function : PopulationConvergence | None
        Optional callback implementing a custom convergence criterion.
    convergence_options : Mapping[str, object] | None
        Options forwarded to the convergence callback.

    Returns
    -------
    PopulationOptimizationResult
        Best design/objective, initial and final populations/objectives,
        termination status, evaluation counts, and generation history.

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
    best_x = population[best_index].copy()
    best_fun = float(values[best_index])
    initial_x = best_x.copy()
    initial_fun = best_fun
    history: list[GeneticIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    for iteration in range(1, options.max_iterations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_x = best_x.copy()
        previous_best_fun = best_fun
        fitness = np.asarray(
            fitness_function(values, **fitness_arguments), dtype=np.float64
        ).reshape(-1)
        parent_indices = np.asarray(
            selection_function(fitness, generator, **selection_arguments), dtype=np.int64
        )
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
            combined[0::2] = child_one
            combined[1::2] = child_two
            child_rows = child_rows[child_rows < options.population_size]
            offspring[child_rows] = combined[: child_rows.size]
            changed[child_rows] = True
        is_offspring = changed.copy()
        offspring = problem.project(offspring)
        mutation_factors = generator.random((options.population_size,))
        mutate = mutation_factors < options.mutation_rate
        mutated = offspring.copy()
        mutated[mutate] = mutation_function(
            offspring[mutate],
            problem.bounds.lower,
            problem.bounds.upper,
            generator,
            **mutation_arguments,
        )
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
        if values[generation_best] < best_fun:
            best_fun = float(values[generation_best])
            best_x = population[generation_best].copy()
        history.append(
            GeneticIteration(
                iteration=iteration,
                best_x=best_x.copy(),
                best_fun=best_fun,
                fitness=np.asarray(fitness, dtype=np.float64).copy(),
                parent_indices=parent_indices.copy(),
                crossover_factors=crossover_factors.copy(),
                crossover_is_offspring=is_offspring,
                offspring=offspring.copy(),
                mutation_factors=mutation_factors.copy(),
                mutation_is_mutated=mutate.copy(),
                mutated=mutated.copy(),
                survivor_is_new=use_new.copy(),
                population_age=ages.copy(),
                population=population.copy(),
                population_objectives=values.copy(),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _population_has_converged(
            values,
            options.population_tolerance,
            iteration,
            convergence_function,
            {} if convergence_options is None else convergence_options,
            optimum_candidate=best_x,
            optimum_candidate_previous=previous_best_x,
            optimum_objective_value=best_fun,
            optimum_objective_value_previous=previous_best_fun,
            population=population,
            population_previous=previous_population,
            objective_value_population_previous=previous_values,
        ):
            status = OptimizationStatus.CONVERGED
            break
    return _population_result(
        problem,
        best_x,
        best_fun,
        status,
        evaluator,
        initial_x,
        initial_fun,
        history,
        initial_population,
        initial_values,
        population,
        values,
    )


def differential_evolution(
    problem: OptimizationProblem,
    *,
    options: DifferentialEvolutionOptions | None = None,
    sampling_function: PopulationSampler | None = None,
    sampling_options: Mapping[str, object] | None = None,
    convergence_function: PopulationConvergence | None = None,
    convergence_options: Mapping[str, object] | None = None,
) -> PopulationOptimizationResult:
    """Minimize a bounded problem with differential evolution.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : DifferentialEvolutionOptions | None
        Population/generation budgets, fitness tolerance, mutation factor,
        crossover probability, evaluation policy, and generator;
        :class:`DifferentialEvolutionOptions` defaults are used when omitted.
    sampling_function : PopulationSampler | None
        Callback used to generate candidate design points.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded to the sampling callback.
    convergence_function : PopulationConvergence | None
        Optional callback implementing a custom convergence criterion.
    convergence_options : Mapping[str, object] | None
        Options forwarded to the convergence callback.

    Returns
    -------
    PopulationOptimizationResult
        Best design/objective, initial and final populations/objectives,
        termination status, evaluation counts, and differential-evolution
        generation history.

    """

    options = DifferentialEvolutionOptions() if options is None else options
    generator = _generator(options.generator)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    population = _initialize_population(
        problem,
        options.population_size,
        generator,
        sampling_function,
        {} if sampling_options is None else sampling_options,
    )
    initial_population = population.copy()
    values, _ = evaluator.evaluate(population)
    initial_values = values.copy()
    best_index = int(np.argmin(values))
    best_x, best_fun = population[best_index].copy(), float(values[best_index])
    initial_x, initial_fun = best_x.copy(), best_fun
    history: list[DifferentialEvolutionIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    for iteration in range(1, options.max_iterations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_x = best_x.copy()
        previous_best_fun = best_fun
        donor_indices = np.empty((options.population_size, 3), dtype=np.int64)
        for row in range(options.population_size):
            donor_indices[row] = generator.choice(options.population_size, size=3, replace=False)
        initial = population[donor_indices[:, 0]]
        direction = population[donor_indices[:, 1]] - population[donor_indices[:, 2]]
        maximum = problem.bounds.maximum_step(initial, direction)
        factors = np.minimum(maximum, options.mutation_factor)
        donors = problem.project(initial + factors[:, None] * direction)
        use_donor = generator.random(options.population_size) <= options.crossover_probability
        trials = np.where(use_donor[:, None], donors, population)
        trial_values = values.copy()
        if np.any(use_donor):
            trial_values[use_donor], _ = evaluator.evaluate(trials[use_donor])
        accepted = trial_values < values
        population[accepted] = trials[accepted]
        values[accepted] = trial_values[accepted]
        best_index = int(np.argmin(values))
        best_x, best_fun = population[best_index].copy(), float(values[best_index])
        history.append(
            DifferentialEvolutionIteration(
                iteration=iteration,
                best_x=best_x.copy(),
                best_fun=best_fun,
                population=population.copy(),
                population_objectives=values.copy(),
                donor_indices=donor_indices.copy(),
                donor_vectors=donors.copy(),
                trial_vectors=trials.copy(),
                recombination_mask=use_donor.copy(),
                accepted=accepted.copy(),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _population_has_converged(
            values,
            options.population_tolerance,
            iteration,
            convergence_function,
            {} if convergence_options is None else convergence_options,
            optimum_candidate=best_x,
            optimum_candidate_previous=previous_best_x,
            optimum_objective_value=best_fun,
            optimum_objective_value_previous=previous_best_fun,
            population=population,
            population_previous=previous_population,
            objective_value_population_previous=previous_values,
        ):
            status = OptimizationStatus.CONVERGED
            break
    return _population_result(
        problem,
        best_x,
        best_fun,
        status,
        evaluator,
        initial_x,
        initial_fun,
        history,
        initial_population,
        initial_values,
        population,
        values,
    )


def particle_swarm(
    problem: OptimizationProblem,
    *,
    options: ParticleSwarmOptions | None = None,
    sampling_function: PopulationSampler | None = None,
    sampling_options: Mapping[str, object] | None = None,
    convergence_function: PopulationConvergence | None = None,
    convergence_options: Mapping[str, object] | None = None,
) -> PopulationOptimizationResult:
    """Minimize a bounded problem using particle swarm optimization.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ParticleSwarmOptions | None
        Swarm/generation budgets, inertia and cognitive/social coefficients,
        velocity bounds, evaluation policy, and generator;
        :class:`ParticleSwarmOptions` defaults are used when omitted.
    sampling_function : PopulationSampler | None
        Callback used to generate candidate design points.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded to the sampling callback.
    convergence_function : PopulationConvergence | None
        Optional callback implementing a custom convergence criterion.
    convergence_options : Mapping[str, object] | None
        Options forwarded to the convergence callback.

    Returns
    -------
    PopulationOptimizationResult
        Global-best design/objective, initial and final swarm states,
        termination status, evaluation counts, and particle-best history.

    """

    options = ParticleSwarmOptions() if options is None else options
    generator = _generator(options.generator)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    population = _initialize_population(
        problem,
        options.population_size,
        generator,
        sampling_function,
        {} if sampling_options is None else sampling_options,
    )
    initial_population = population.copy()
    values, _ = evaluator.evaluate(population)
    initial_values = values.copy()
    personal_best = population.copy()
    personal_values = values.copy()
    best_index = int(np.argmin(personal_values))
    best_x, best_fun = personal_best[best_index].copy(), float(personal_values[best_index])
    initial_x, initial_fun = best_x.copy(), best_fun
    velocity_lower, velocity_upper = _velocity_bounds(options.velocity_bounds, problem)
    velocities = generator.uniform(velocity_lower, velocity_upper, size=population.shape)
    history: list[ParticleSwarmIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    for iteration in range(1, options.max_iterations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_x = best_x.copy()
        previous_best_fun = best_fun
        if options.randomize_coefficients:
            cognitive = generator.uniform(
                -options.cognitive, options.cognitive, (options.population_size, 1)
            )
            social = generator.uniform(
                -options.social, options.social, (options.population_size, 1)
            )
        else:
            cognitive = np.full((options.population_size, 1), options.cognitive)
            social = np.full((options.population_size, 1), options.social)
        inertia = np.full((options.population_size, 1), options.inertia)
        if options.normalize_coefficients:
            norm = np.sqrt(inertia**2 + cognitive**2 + social**2)
            norm[norm == 0.0] = 1.0
            inertia, cognitive, social = inertia / norm, cognitive / norm, social / norm
        velocities = (
            inertia * velocities
            + cognitive * (personal_best - population)
            + social * (best_x - population)
        )
        velocities = np.clip(velocities, velocity_lower, velocity_upper)
        maximum = problem.bounds.maximum_step(population, velocities)
        velocities *= np.minimum(maximum, 1.0)[:, None]
        population = problem.project(population + velocities)
        velocities = population - previous_population
        values, _ = evaluator.evaluate(population)
        improved = values < personal_values
        personal_best[improved] = population[improved]
        personal_values[improved] = values[improved]
        best_index = int(np.argmin(personal_values))
        best_x, best_fun = personal_best[best_index].copy(), float(personal_values[best_index])
        history.append(
            ParticleSwarmIteration(
                iteration=iteration,
                best_x=best_x.copy(),
                best_fun=best_fun,
                population=population.copy(),
                population_objectives=values.copy(),
                velocities=velocities.copy(),
                personal_best=personal_best.copy(),
                personal_best_objectives=personal_values.copy(),
                improved=improved.copy(),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _population_has_converged(
            values,
            options.population_tolerance,
            iteration,
            convergence_function,
            {} if convergence_options is None else convergence_options,
            optimum_candidate=best_x,
            optimum_candidate_previous=previous_best_x,
            optimum_objective_value=best_fun,
            optimum_objective_value_previous=previous_best_fun,
            population=population,
            population_previous=previous_population,
            objective_value_population_previous=previous_values,
        ):
            status = OptimizationStatus.CONVERGED
            break
    return _population_result(
        problem,
        best_x,
        best_fun,
        status,
        evaluator,
        initial_x,
        initial_fun,
        history,
        initial_population,
        initial_values,
        population,
        values,
    )


def _generator(value: Generator | None) -> Generator:
    """Normalize an integer seed or generator to a NumPy random generator."""
    return default_rng() if value is None else value


def _number_of_couples(value: int | float) -> int:
    """Resolve a positive mating-pair count from population options."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, (complex, np.complexfloating))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("number_of_couples must be a finite nonnegative real scalar.")
    return int(np.floor(value))


def _callback_arguments(value: Mapping[str, object] | None, name: str) -> dict[str, object]:
    """Return the positional arguments accepted by a callback signature."""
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
    """Invoke a crossover callback with compatible optional arguments."""
    arguments = dict(crossover_options)
    for name, value in (("fitness_one", fitness_one), ("fitness_two", fitness_two)):
        if name in arguments:
            raise ValueError(f"crossover_options cannot override the reserved {name!r} value.")
        if _accepts_keyword(crossover_function, name):
            arguments[name] = value
    return crossover_function(parent_one, parent_two, generator, **arguments)


def _accepts_keyword(function: Callable[..., object], name: str) -> bool:
    """Return whether a callable accepts a keyword directly or through kwargs."""
    try:
        parameters = signature(function).parameters
    except (TypeError, ValueError):
        return False
    if any(parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    parameter = parameters.get(name)
    return parameter is not None and parameter.kind is not Parameter.POSITIONAL_ONLY


def _initialize_population(
    problem: OptimizationProblem,
    population_size: int,
    generator: Generator,
    sampling_function: PopulationSampler | None,
    sampling_options: Mapping[str, object],
) -> FloatArray:
    """Build, project, and validate an initial population within problem bounds."""
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("population optimization requires finite bounds.")
    if problem.initial_design.shape[0] > population_size:
        raise ValueError("the initial population cannot exceed population_size.")
    if sampling_function is None:
        remaining = population_size - problem.initial_design.shape[0]
        random_points = generator.uniform(
            problem.bounds.lower,
            problem.bounds.upper,
            size=(remaining, problem.bounds.dimension),
        )
        population = np.vstack((problem.initial_design, random_points))
    else:
        population = np.asarray(
            sampling_function(problem, population_size, generator, sampling_options),
            dtype=np.float64,
        )
        if population.shape != (population_size, problem.bounds.dimension):
            raise ValueError(
                "sampling_function must return population_size rows and one column per variable."
            )
        if not np.all(np.isfinite(population)):
            raise ValueError("sampling_function returned non-finite values.")
    return problem.project(population)


def _population_converged(values: FloatArray, tolerance: float) -> bool:
    """Evaluate the configured population convergence callback."""
    return float(np.max(values) - np.min(values)) <= tolerance


def _population_has_converged(
    values: FloatArray,
    tolerance: float,
    iteration: int,
    convergence_function: PopulationConvergence | None,
    convergence_options: Mapping[str, object],
    *,
    optimum_candidate: FloatArray,
    optimum_candidate_previous: FloatArray | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: FloatArray,
    population_previous: FloatArray | None,
    objective_value_population_previous: FloatArray | None,
) -> bool:
    """Combine population convergence with objective-progress tolerances."""
    if convergence_function is None:
        return _population_converged(values, tolerance)
    if _accepts_full_convergence_state(convergence_function):
        return bool(
            convergence_function(
                optimum_candidate.copy(),
                None if optimum_candidate_previous is None else optimum_candidate_previous.copy(),
                optimum_objective_value,
                optimum_objective_value_previous,
                population.copy(),
                None if population_previous is None else population_previous.copy(),
                values.copy(),
                None
                if objective_value_population_previous is None
                else objective_value_population_previous.copy(),
                **dict(convergence_options),
            )
        )
    return bool(convergence_function(values.copy(), tolerance, iteration, convergence_options))


def _accepts_full_convergence_state(function: PopulationConvergence) -> bool:
    """Recognize eight-state convergence callbacks without invoking them twice."""

    try:
        parameters = tuple(signature(function).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = tuple(
        parameter
        for parameter in parameters
        if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    )
    return len(positional) >= 8 or any(
        parameter.name == "optimum_candidate" for parameter in parameters
    )


def _velocity_bounds(
    value: FloatArray | float, problem: OptimizationProblem
) -> tuple[FloatArray, FloatArray]:
    """Convert particle velocity limits to per-variable lower and upper arrays."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        magnitude = np.full(problem.bounds.dimension, abs(float(array)))
        return -magnitude, magnitude
    if array.shape == (problem.bounds.dimension,):
        magnitude = np.abs(array)
        return -magnitude, magnitude
    if array.shape == (2, problem.bounds.dimension) and np.all(array[0] <= array[1]):
        return array[0].copy(), array[1].copy()
    raise ValueError("velocity_bounds must be scalar, dimension-vector, or 2-by-dimension.")


def _population_result(
    problem: OptimizationProblem,
    best_x: FloatArray,
    best_fun: float,
    status: OptimizationStatus,
    evaluator: ObjectiveEvaluator,
    initial_x: FloatArray,
    initial_fun: float,
    history: Sequence[IterationRecord],
    initial_population: FloatArray,
    initial_values: FloatArray,
    final_population: FloatArray,
    final_values: FloatArray,
) -> PopulationOptimizationResult:
    """Assemble a population result with best-point and generation histories."""
    if problem.constraints is not None:
        feasible = bool(problem.constraints.evaluate(best_x).feasible()[0])
        evaluator.constraint_evaluations += 1
        if status is OptimizationStatus.CONVERGED and not feasible:
            status = OptimizationStatus.INFEASIBLE
    return PopulationOptimizationResult(
        problem=problem,
        x=best_x.copy(),
        fun=best_fun,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=(
            "Population objective range is within tolerance."
            if status is OptimizationStatus.CONVERGED
            else (
                "Stopped by callback."
                if status is OptimizationStatus.STOPPED
                else "Maximum iterations reached."
            )
        ),
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_x=initial_x,
        initial_fun=initial_fun,
        history=tuple(history),
        initial_population=initial_population.copy(),
        initial_population_objectives=initial_values.copy(),
        final_population=final_population.copy(),
        final_population_objectives=final_values.copy(),
    )
