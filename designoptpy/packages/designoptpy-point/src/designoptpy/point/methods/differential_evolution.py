# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Differential evolution: population steps built from differences of members.

Differential evolution (DE) builds each new trial design from differences of population members.
The shared population rules (comparison of designs, convergence, objective skip, and
exact-design reuse) are in :mod:`designoptpy.point.methods.population`, and the result signals
in :class:`~designoptpy.point.PopulationOptimizationResult`. Each generation applies the
canonical DE/rand/1/bin scheme of Storn and Price to every population row i, the target x_i:

1. Mutation: the method chooses three distinct rows r1, r2, r3, all different from i, and forms
   the donor v_i = x_r1 + F*(x_r2 - x_r3) with the mutation factor F. It projects the donor to the
   domain: it clips each coordinate to its bounds and rounds each integer coordinate inside its
   bounds.
2. Binomial recombination: the method builds the trial u_i coordinate by coordinate. It takes
   u_ij = v_ij when a uniform draw in [0, 1) is below the crossover constant CR, or when j is the
   forced coordinate j_rand of row i. Otherwise it keeps u_ij = x_ij.
3. Evaluation: the method evaluates each trial that differs from its target. A trial equal to
   its target takes the known value of the target.
4. Selection: the trial replaces its target only when it ranks strictly before the target.

The difference x_r2 - x_r3 scales with the population spread, so the step size adapts as the
population contracts. Excluding the target from r1, r2, r3 keeps every donor independent of its
own target. The forced coordinate makes every trial take at least one donor coordinate. The strict
test draw < CR makes each other coordinate come from the donor with probability exactly CR.

Clipping each coordinate separately is the Euclidean projection onto the box, so a row on one
bound keeps moving in its other coordinates. The donor is projected before recombination, and
every target lies in the domain, so every trial lies in the domain. A trial can still equal its
target, for example when clipping returns a donor coordinate to the bound that the target holds.
Reusing the known value then saves a callback row and changes no deterministic result. Strict
improvement makes the rank of each row nonincreasing, and among feasible rows its objective
nonincreasing. Population agreement does not prove a
global minimum.

Reference: R. Storn and K. Price, Differential evolution - a simple and efficient heuristic for
global optimization over continuous spaces, Journal of Global Optimization 11 (1997) 341-359.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[[0.0], [0.5], [1.5], [2.0]], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import differential_evolution, DifferentialEvolutionOptions
>>> result = differential_evolution(problem, options=DifferentialEvolutionOptions(
...     population_size=4, max_iterations=3, rng=7,
... ))
>>> bool(result.objective_value <= 0.25 + 1e-12)
True
>>> first_generation = result.history[0]
>>> bool(np.all(problem.bounds.contains(first_generation.population)))
True
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods.population import (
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
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    ObjectiveEvaluation,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class DifferentialEvolutionOptions(PopulationOptions):
    """Options of :func:`differential_evolution`.

    The class inherits the fields of :class:`~designoptpy.point.PopulationOptions`. Each target
    needs three other distinct rows, so ``population_size`` must be at least 4.

    Attributes
    ----------
    mutation_factor : float, default=0.8
        Mutation factor F in (0, 2]. It scales the difference x_r2 - x_r3 of the donor.
        Values above one give steps longer than the population differences.
    crossover_probability : float, default=0.5
        Crossover constant CR in [0, 1]: the probability that a trial coordinate other
        than the forced coordinate comes from the donor. CR=0 takes only the forced coordinate from
        the donor, and CR=1 copies the whole donor.
    """

    mutation_factor: float = 0.8
    crossover_probability: float = 0.5

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        PopulationOptions.__post_init__(self)
        if self.population_size < 4:
            raise ValueError(
                "differential evolution requires at least four candidates: each target needs "
                "three other distinct rows."
            )
        if not 0.0 < self.mutation_factor <= 2.0:
            raise ValueError("mutation_factor must lie in (0, 2].")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError("crossover_probability must lie in [0, 1].")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DifferentialEvolutionIteration(PopulationIteration):
    """One generation of differential evolution: donors, recombination, and selection.

    Source indices refer to ``starting_population``, written ``x`` below. These identities hold bit
    for bit:

    - ``base_vectors == x[donor_indices[:, 0]]``;
    - ``difference_vectors == x[donor_indices[:, 1]] - x[donor_indices[:, 2]]``;
    - ``donor_vectors == problem.project(base_vectors + F * difference_vectors)``;
    - ``recombination_mask == (recombination_factors < CR)``, except at ``forced_coordinates[i]`` of
      each row i, where the mask is True.

    Attributes
    ----------
    donor_indices : IntArray
        Rows [r1, r2, r3] of each target, all different from the target row, shape (n_population,
        3).
    donor_vectors : FloatArray
        Projected donors before recombination, shape (n_population, n_variables).
    trial_vectors : FloatArray
        Trials before selection, shape (n_population, n_variables).
    recombination_factors : FloatArray
        Uniform draws in [0, 1) compared with CR, shape (n_population, n_variables). The forced
        coordinate also has a draw.
    recombination_mask : BoolArray
        True where the trial coordinate comes from the donor, shape (n_population, n_variables).
        Equal donor and target coordinates cannot reveal this decision, so the record stores it.
    forced_coordinates : IntArray
        Zero-based forced coordinate j_rand of each target, shape (n_population,).
    accepted : BoolArray
        Targets replaced by their trial, shape (n_population,).
    evaluation_is_reused : BoolArray | None
        With ``reuse_evaluated_designs=True``: trials that differ from their target and that the
        exact-design store served from an earlier observation. None without the store.
    evaluation_origin : IntArray | None
        With ``reuse_evaluated_designs=True``: generation and row of the observation of each trial,
        shape (n_population, 2). Generation 0 is the initial population; in a later generation the
        row indexes ``trial_vectors``. A trial evaluated in this generation names this generation
        and its own row. A trial equal to its target holds (-1, -1). None without the store.
    trial_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        With ``retain_evaluations=True``: the decomposition record behind each trial value. A trial
        equal to its target takes the record of its target, and a trial served by the
        exact-design store takes the stored record. A None entry marks an objective that
        ``skip_infeasible_objectives`` skipped. None when not retained.
    """

    donor_indices: IntArray
    donor_vectors: FloatArray
    trial_vectors: FloatArray
    recombination_factors: FloatArray
    recombination_mask: BoolArray
    forced_coordinates: IntArray
    accepted: BoolArray
    evaluation_is_reused: BoolArray | None = None
    evaluation_origin: IntArray | None = None
    trial_evaluations: tuple[ObjectiveEvaluation | None, ...] | None = None

    @property
    def base_vectors(self) -> FloatArray:
        """Base vectors x_r1 of the donors, ``starting_population[donor_indices[:, 0]]``.

        The property is computed on demand, so it costs no memory.

        Raises
        ------
        ValueError
            The record has no ``starting_population``. Differential evolution always sets it.
        """
        if self.starting_population is None:
            raise ValueError("this record has no starting_population.")
        return self.starting_population[self.donor_indices[:, 0]]

    @property
    def difference_vectors(self) -> FloatArray:
        """Differences x_r2 - x_r3 of the donors, before scaling by F and before projection.

        The property repeats the subtraction of the generation, so the values are bit-identical.

        Raises
        ------
        ValueError
            The record has no ``starting_population``. Differential evolution always sets it.
        """
        if self.starting_population is None:
            raise ValueError("this record has no starting_population.")
        return (
            self.starting_population[self.donor_indices[:, 1]]
            - self.starting_population[self.donor_indices[:, 2]]
        )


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
    """Minimize a bounded scalar objective with differential evolution (DE/rand/1/bin).

    The module docstring explains the steps of a generation and their limits.

    Parameters
    ----------
    problem : OptimizationProblem
        Objective, optional constraints, finite bounds, and at most ``population_size`` initial
        designs.
    options : DifferentialEvolutionOptions | None
        None uses ``DifferentialEvolutionOptions()``.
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
        replaces ``population_tolerance``.

    Returns
    -------
    PopulationOptimizationResult
        The best member, the initial and final populations, the counts, and the generation records.
        :class:`~designoptpy.point.PopulationOptimizationResult` states the result signals. A
        denied generation has no record, and the final population is the last evaluated one.

    Raises
    ------
    TypeError
        The default criterion receives another option than ``tolerance``.
    ValueError
        A bound is infinite, the initial designs exceed ``population_size``, an option combination
        is not supported, or the sampler returns another shape or a non-finite value.

    Notes
    -----
    The attribute ``supports_infinite_objective = True`` lets :func:`penalty_barrier` use this
    solver in barrier mode. A barrier subproblem has no constraints, so selection compares a trial
    value with its target value, and an infinite trial never replaces a finite target. The objective
    range is not finite while a member has an infinite value, so such a population does not converge
    by the default criterion.
    """

    options = DifferentialEvolutionOptions() if options is None else options
    _validate_skipped_objectives(options, convergence_function)
    # Convert the rng control once and keep the state before the first draw for replay.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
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
    # With retain_evaluations, each target carries the record of the observation of its value.
    initial_records = None if records is None else list(records)
    best_index = _best_index(values, excess)
    best_point, best_objective_value = population[best_index].copy(), float(values[best_index])
    initial_point, initial_objective_value = best_point.copy(), best_objective_value
    history: list[DifferentialEvolutionIteration] = []
    # No generation can change a design of a fixed domain.
    fixed_status = _fixed_domain_status(
        problem,
        best_objective_value,
        objective_skipped=options.skip_infeasible_objectives and excess[best_index] > 0.0,
    )
    status = OptimizationStatus.MAX_ITERATIONS if fixed_status is None else fixed_status
    generations = options.max_iterations if fixed_status is None else 0
    if fixed_status is None and _objective_threshold_reached(
        best_objective_value, float(violation[best_index]), options
    ):
        # A feasible initial best member already reaches the threshold: no generation runs.
        status, generations = OptimizationStatus.OBJECTIVE_THRESHOLD, 0
    # Declare the extents as int; ndarray.shape is typed as a tuple of Any.
    size: int
    dimension: int
    size, dimension = population.shape
    rows = np.arange(size)
    for iteration in range(1, generations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_objective_value = best_objective_value

        # Step 1: Mutation (DE/rand/1). Draw three distinct rows other than target i: sample
        # three of the other size-1 rows, then shift the indices at or above i by one.
        donor_indices = np.empty((size, 3), dtype=np.int64)
        for row in range(size):
            others = generator.choice(size - 1, size=3, replace=False)
            donor_indices[row] = others + (others >= row)
        base = population[donor_indices[:, 0]]
        difference = population[donor_indices[:, 1]] - population[donor_indices[:, 2]]
        # Project per coordinate: clip to the box and round integer coordinates.
        donors = problem.project(base + options.mutation_factor * difference)

        # Step 2: Binomial recombination. Coordinate j comes from the donor when its draw is
        # below CR or when j is the forced coordinate j_rand of the row.
        recombination_factors = generator.random((size, dimension))
        use_donor = recombination_factors < options.crossover_probability
        forced_coordinates = generator.integers(dimension, size=size)
        use_donor[rows, forced_coordinates] = True
        trials = np.where(use_donor, donors, population)

        # Step 3: Evaluation. A trial equal to its target keeps the known target value. The
        # optional store evaluates only the new distinct trials.
        is_new = np.any(trials != population, axis=1)
        trial_values = values.copy()
        trial_excess = excess.copy()
        trial_violation = violation.copy()
        # A trial equal to its target also keeps its target's record.
        trial_records = None if records is None else list(records)
        # Store diagnostics: a trial equal to its target requests no observation.
        reused = np.zeros(size, dtype=bool)
        origins = np.full((size, 2), -1, dtype=np.int64)
        if np.any(is_new):
            try:
                if store is None:
                    (
                        trial_values[is_new],
                        trial_excess[is_new],
                        trial_violation[is_new],
                        new_records,
                    ) = _values_and_excess(evaluator, trials[is_new], options)
                else:
                    (
                        trial_values[is_new],
                        trial_excess[is_new],
                        trial_violation[is_new],
                        reused[is_new],
                        origins[is_new],
                        new_records,
                    ) = store.evaluate(evaluator, trials[is_new], iteration, rows[is_new])
            except EvaluationBudgetExceededError:
                # The denied generation leaves the evaluated population unchanged.
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if trial_records is not None and new_records is not None:
                for trial_row, record in zip(np.flatnonzero(is_new), new_records, strict=True):
                    trial_records[trial_row] = record

        # Step 4: Selection. Replace a target only when its trial ranks strictly before it.
        accepted = _ranks_before(trial_values, trial_excess, values, excess)
        population[accepted] = trials[accepted]
        values[accepted] = trial_values[accepted]
        excess[accepted] = trial_excess[accepted]
        violation[accepted] = trial_violation[accepted]
        if records is not None and trial_records is not None:
            for target in np.flatnonzero(accepted):
                records[target] = trial_records[target]
        best_index = _best_index(values, excess)
        best_point, best_objective_value = population[best_index].copy(), float(values[best_index])
        history.append(
            DifferentialEvolutionIteration(
                starting_population=previous_population,
                iteration=iteration,
                point=best_point,
                objective_value=best_objective_value,
                population=population,
                population_objectives=values,
                population_constraint_excess=excess,
                donor_indices=donor_indices,
                donor_vectors=donors,
                trial_vectors=trials,
                recombination_factors=recombination_factors,
                recombination_mask=use_donor,
                forced_coordinates=forced_coordinates,
                accepted=accepted,
                evaluation_is_reused=None if store is None else reused,
                evaluation_origin=None if store is None else origins,
                evaluation=None if records is None else records[best_index],
                population_evaluations=None if records is None else tuple(records),
                trial_evaluations=None if trial_records is None else tuple(trial_records),
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if _objective_threshold_reached(
            best_objective_value, float(violation[best_index]), options
        ):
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
        final_evaluation=None if records is None else records[best_index],
    )


# Declare the barrier capability that penalty_barrier reads. See the Notes of the function.
differential_evolution.supports_infinite_objective = True  # type: ignore[attr-defined]
