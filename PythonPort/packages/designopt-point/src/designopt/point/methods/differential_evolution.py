"""Minimize a bounded scalar objective with population difference directions.

The solver fills the initial population, generates donor designs, and keeps strict scalar
improvements.
It returns the best design, initial and final populations, status, counts, and retained generations.
The default convergence test compares the largest and smallest current population objectives.

For each target, choose three distinct population rows a, b, c and form a
donor a + F*(b-c). Donor rows may include the target.
The difference between two designs supplies a direction and scale from the current population.
The solver reduces F when necessary to keep the donor inside the bounds, then projects the design
domain.
A Bernoulli decision selects either the complete donor vector or the complete target vector.
This implementation uses whole-vector crossover rather than component-wise binomial crossover.

Only selected donors need objective evaluations. Equal values leave the target unchanged.
Each retained DifferentialEvolutionIteration stores the source population, donor indices and
vectors, trial vectors, and selection masks.
Its population contains the designs after accepted replacements.

A Bernoulli decision is a random yes-or-no choice with the configured crossover probability.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[[0.0], [0.5], [1.5], [2.0]], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import differential_evolution, DifferentialEvolutionOptions
>>> result = differential_evolution(problem, options=DifferentialEvolutionOptions(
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

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._population import (
    PopulationConvergence,
    PopulationSampler,
    _generator,
    _initialize_population,
    _population_has_converged,
    _population_result,
)
from designopt.point.options import PopulationOptions
from designopt.point.problem import (
    BoolArray,
    FloatArray,
    IntArray,
    OptimizationProblem,
    _normalize_real_fields,
)
from designopt.point.results import (
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class DifferentialEvolutionOptions(PopulationOptions):
    """Differential evolution controls.

    These controls set donor displacement and the probability of selecting a whole donor row. The
    population must contain at least three designs to choose distinct donor sources. mutation_factor
    must lie strictly between zero and one.

    Attributes
    ----------
    mutation_factor : float
        Scale factor applied to the difference vector when generating mutants.
    crossover_probability : float
        Probability of selecting the complete donor row as one target trial.
        A selected trial replaces the target only after strict scalar improvement.
    """

    mutation_factor: float = 0.8
    crossover_probability: float = 0.5

    def __post_init__(self) -> None:
        """Validate population controls and whole-vector crossover parameters.

        Require at least three members for distinct donor sources.
        Bound mutation and crossover factors to preserve their search and probability meanings.
        Freeze the inherited evaluation and retention configuration.

        Raises
        ------
        TypeError, ValueError
            A population or variation control has an unsupported type or value.
        """
        _normalize_real_fields(self)
        PopulationOptions.__post_init__(self)
        if self.population_size < 3:
            raise ValueError("differential evolution requires at least three candidates.")
        if not 0.0 < self.mutation_factor < 1.0:
            raise ValueError("mutation_factor must lie in (0, 1).")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError("crossover_probability must lie in [0, 1].")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DifferentialEvolutionIteration(PopulationIteration):
    """Differential-evolution mutation and selection trace.

    The record describes one generation before and after selection. Source indices refer to
    starting_population. The recombination mask records a random selection decision that cannot be
    inferred from equal donor and target coordinates.

    Attributes
    ----------
    donor_indices : IntArray
        Three distinct source-row indices per target, shape (n_population, 3).
    donor_vectors : FloatArray
        Projected donor designs before crossover, shape (n_population, n_variables).
    trial_vectors : FloatArray
        Whole-row donor/target choices before acceptance, shape (n_population, n_variables).
    recombination_mask : BoolArray
        Mask recording whether each trial uses its donor (``True``) or target
        (``False``). Equal donor and target coordinates cannot reveal this
        selection decision, so the record stores the mask explicitly.
    accepted : BoolArray
        Per-target mask of strict scalar improvements accepted into the population.
    """

    donor_indices: IntArray
    donor_vectors: FloatArray
    trial_vectors: FloatArray
    recombination_mask: BoolArray
    accepted: BoolArray


@account_evaluations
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

    Use finite bounds and fill missing initial rows with the selected sampler. Three distinct source
    rows define each donor, and whole-vector crossover chooses which donors to evaluate. Strict
    improvement makes each target objective nonincreasing across accepted generations.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : DifferentialEvolutionOptions | None
        Population/generation budgets, fitness tolerance, mutation factor,
        crossover probability, evaluation policy, and generator;
        :class:`DifferentialEvolutionOptions` defaults are used when omitted.
    sampling_function : PopulationSampler | None
        Optional ``(problem, missing_count, generator, sampling_options) -> samples``
        callback. Keep supplied initial rows and request only missing rows.
        Return finite real samples with shape ``(missing_count, n_variables)``.
        The method projects all initial designs to box and integer restrictions.
        If no rows are missing, the sampler is not called.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as one argument to the sampling callback.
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
        Dictionary-like settings passed as the compact callback's fourth argument.
        Expand them as keywords for the eight-state callback. Omission uses an
        empty mapping. Neither callback receives the method's option record.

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
    best_point, best_objective_value = population[best_index].copy(), float(values[best_index])
    initial_point, initial_objective_value = best_point.copy(), best_objective_value
    history: list[DifferentialEvolutionIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    for iteration in range(1, options.max_iterations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_objective_value = best_objective_value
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
        best_point, best_objective_value = population[best_index].copy(), float(values[best_index])
        history.append(
            DifferentialEvolutionIteration(
                starting_population=previous_population,
                iteration=iteration,
                point=best_point,
                objective_value=best_objective_value,
                population=population,
                population_objectives=values,
                donor_indices=donor_indices,
                donor_vectors=donors,
                trial_vectors=trials,
                recombination_mask=use_donor,
                accepted=accepted,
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
