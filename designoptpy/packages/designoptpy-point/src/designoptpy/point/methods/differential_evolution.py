# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with population difference directions.

The solver fills the initial population, generates one trial design per population row, and keeps
strict improvements. It returns the best design, initial and final populations, status,
counts, and retained generations. The default convergence test compares the largest and smallest
current population objectives; the population has at least four members, so this range is
meaningful. A population with an infeasible member does not converge. A fixed box stops after the
initial evaluation, with success and zero generations.

Selection compares designs by the default ``constraint_selection="feasible-first"`` rule of
:mod:`designoptpy.point.methods.population`, or by the scalar merit under ``"scalar-merit"``.

Each generation applies the canonical DE/rand/1/bin scheme of Storn and Price to every population
row i, called the target row x_i:

1. Mutation: the solver chooses three distinct rows r1, r2, r3, all different from i, and forms
   the donor vector v_i = x_r1 + F*(x_r2 - x_r3) with the mutation factor F. It projects the
   donor onto the design domain: it clips each coordinate that leaves the box to its nearest
   bound, and rounds each integer coordinate to an integer inside its bounds.
2. Binomial recombination: the solver builds the trial vector u_i coordinate by coordinate. It
   takes u_ij = v_ij when a uniform draw in [0, 1) is below the crossover constant CR, or when j
   is the one forced coordinate j_rand drawn for row i. Otherwise it keeps u_ij = x_ij.
3. Evaluation: the solver evaluates each trial that differs from its target. A trial equal to
   its target reuses the known target value. With ``reuse_evaluated_designs=True`` a trial that
   the run evaluated before also takes its first observation (see
   :mod:`designoptpy.point.methods.population`).
4. Selection: the solver replaces the target only when its trial ranks strictly before it. A
   feasible trial ranks before an infeasible target. Feasible pairs compare the objective.
   Infeasible pairs compare the largest constraint excess, then the objective.

Theory. The difference x_r2 - x_r3 scales with the population spread, so the step size adapts as
the population contracts. Excluding the target row from r1, r2, r3 keeps every donor independent
of its own target, as the canonical scheme requires.

Binomial crossover mixes target and donor per coordinate. The forced coordinate j_rand guarantees
that every trial takes at least one coordinate from its donor. The strict test draw < CR makes
each coordinate come from the donor with probability exactly CR, so CR=0 varies only the forced
coordinate and CR=1 copies the whole donor.

Per-coordinate clipping is the Euclidean projection onto the box: a row on one bound keeps moving
in its other coordinates. Rounding is the Euclidean projection onto the integers inside the
bounds. The donor is projected before crossover and every target already lies in the domain, so
every trial lies in the domain. A trial can still equal its target, for example when clipping
returns a donor coordinate to the bound that the target already holds. Reusing the known value
then saves a callback row and changes no deterministic result. Strict improvement makes the rank
of each row nonincreasing, and among feasible rows its objective nonincreasing. Population
differences do not prove a global minimum.

Each retained DifferentialEvolutionIteration stores the source population, donor indices and
vectors, the uniform recombination draws, the coordinate recombination mask with its forced
coordinates, trial vectors, and the selection mask. Its properties ``base_vectors`` and
``difference_vectors`` give the base vectors x_r1 and the unclipped differences x_r2 - x_r3, so
the record explains every mutation and recombination decision. Its population contains the
designs after accepted replacements.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Differential evolution controls.

    These controls set the donor displacement and the per-coordinate crossover constant. Each
    target needs three other distinct rows, so the population must contain at least four designs.
    The inherited ``population_size`` defaults to 40.

    Attributes
    ----------
    mutation_factor : float
        Mutation factor F in (0, 2], default 0.8. It scales the difference x_r2 - x_r3 that
        forms the donor vector v = x_r1 + F*(x_r2 - x_r3). Values above one give steps longer
        than the population differences.
    crossover_probability : float
        Crossover constant CR in [0, 1], default 0.5: the probability that one trial coordinate
        comes from the donor vector. The forced coordinate j_rand comes from the donor in every
        case, so CR=0 takes exactly one coordinate from the donor and CR=1 copies the whole
        donor. A trial replaces its target only when it ranks strictly before the target.
    """

    mutation_factor: float = 0.8
    crossover_probability: float = 0.5

    def __post_init__(self) -> None:
        """Validate population controls and binomial-crossover parameters.

        The method requires at least four members, so each target has three other distinct donor
        sources. It bounds the mutation factor to (0, 2] and the crossover constant to [0, 1], the
        domains of the canonical scheme. It freezes the inherited evaluation and retention
        configuration.

        No explicit inputs. The initialized fields are documented on
        :class:`DifferentialEvolutionOptions`.

        Returns
        -------
        None
            The method validates and initializes this DifferentialEvolutionOptions instance in
            place. It returns no value.

        Raises
        ------
        TypeError, ValueError
            A population or variation control has an unsupported type or value.
        """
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
    """Differential-evolution mutation, recombination, and selection trace.

    The record describes one generation before and after selection. Source indices refer to
    starting_population. The recombination draws and mask record random per-coordinate
    decisions that cannot be inferred from equal donor and target coordinates.

    The record explains every decision of the generation with these identities:

    - ``base_vectors == starting_population[donor_indices[:, 0]]`` (the base vectors x_r1);
    - ``difference_vectors == starting_population[donor_indices[:, 1]] -
      starting_population[donor_indices[:, 2]]`` (the differences x_r2 - x_r3, before scaling
      and clipping);
    - ``donor_vectors == problem.project(base_vectors + F * difference_vectors)``;
    - ``recombination_mask == (recombination_factors < CR)``, except at the forced coordinate
      ``forced_coordinates[i]`` of each row i, where the mask is True whatever the draw.

    The two vector properties compute the arrays from ``starting_population`` and
    ``donor_indices`` with the same float operations as the generation, so they cost no memory
    and agree with the generation bit for bit.

    Attributes
    ----------
    donor_indices : IntArray
        Rows [r1, r2, r3] of each target, all different from the target row, shape
        (n_population, 3).
    donor_vectors : FloatArray
        Projected donor designs x_r1 + F*(x_r2 - x_r3) before crossover, shape
        (n_population, n_variables).
    trial_vectors : FloatArray
        Binomial-crossover trials before selection, shape (n_population, n_variables).
    recombination_factors : FloatArray
        Uniform draws in [0, 1) that binomial crossover compared with the crossover constant
        CR, shape (n_population, n_variables). The forced coordinate also has a draw, but its
        mask entry is True regardless.
    recombination_mask : BoolArray
        Coordinate mask, shape (n_population, n_variables): ``True`` where the trial coordinate
        comes from the donor and ``False`` where it keeps the target coordinate. Equal donor and
        target coordinates cannot reveal this decision, so the record stores it.
    forced_coordinates : IntArray
        Zero-based forced coordinate j_rand of each target, shape (n_population,). The mask is
        ``True`` at this coordinate in every row.
    accepted : BoolArray
        Per-target mask of strict rank improvements accepted into the population.
    evaluation_is_reused : BoolArray | None
        With ``reuse_evaluated_designs=True``: per-target mask of trials that differ from their
        target and that the exact-design store served from an earlier observation instead of a
        new evaluation. None when the run kept no store (the default).
    evaluation_origin : IntArray | None
        With ``reuse_evaluated_designs=True``: generation and row of the observation of each
        trial, shape (n_population, 2). Generation 0 is the initial population; in a later
        generation the row indexes ``trial_vectors``. A trial evaluated in this generation names
        this generation and its own row. A trial equal to its target requests no observation and
        holds (-1, -1). None when the run kept no store.
    trial_evaluations : tuple[ObjectiveEvaluation | None, ...] | None
        With ``retain_evaluations=True``: one decomposition record per row of ``trial_vectors``,
        the record of the observation behind the trial value. A trial equal to its target takes
        its target's record, and a trial served by the exact-design store takes the stored
        record. A ``None`` entry marks an objective that ``skip_infeasible_objectives`` skipped.
        None when not retained (the default).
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
        """Base vectors x_r1 of the donors of this generation.

        No explicit inputs. The property reads ``starting_population`` and ``donor_indices``.

        Returns
        -------
        FloatArray
            ``starting_population[donor_indices[:, 0]]``, shape (n_population, n_variables).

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
        """Unclipped, unscaled difference vectors x_r2 - x_r3 of the donors of this generation.

        No explicit inputs. The property reads ``starting_population`` and ``donor_indices``.

        Returns
        -------
        FloatArray
            ``starting_population[donor_indices[:, 1]] - starting_population[donor_indices[:,
            2]]``, shape (n_population, n_variables). The values are bit-identical to the
            differences of the generation, which used the same subtraction before the scaling
            by the mutation factor and before the projection.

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
    """Minimize a bounded problem with differential evolution (DE/rand/1/bin).

    The function uses finite bounds and fills missing initial rows with the selected sampler.
    Three distinct rows other than the target define each donor. Binomial crossover with one forced
    coordinate builds each trial, and only trials that differ from their target are evaluated.
    Strict improvement makes each target rank nonincreasing across accepted generations. The
    module docstring lists the four steps of a generation and their theory.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : DifferentialEvolutionOptions | None
        Population/generation budgets, fitness tolerance, mutation factor,
        crossover probability, evaluation policy, and random generator ``rng``;
        :class:`DifferentialEvolutionOptions` defaults are used when omitted.
    sampling_function : PopulationSampler | None
        Optional ``(problem, missing_count, rng, sampling_options) -> samples``
        callback. The solver keeps supplied initial rows and requests only missing rows.
        The callback returns finite real samples with shape ``(missing_count, n_variables)``.
        The method projects all initial designs to box and integer restrictions.
        If no rows are missing, the sampler is not called.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as one argument to the sampling callback.
    convergence_function : PopulationConvergence | None
        Optional criterion called after each generation as
        ``convergence_function(state, **convergence_options) -> bool``. ``state`` is a
        read-only :class:`PopulationState` with the generation index, the current and
        previous best designs and scalars, and the current and previous populations and
        their scalars. The criterion returns true to request convergence. Under
        ``constraint_selection="feasible-first"``, a true value counts only when every member is
        feasible. A convergence decision remains subject to final feasibility. If omitted, the
        solver compares the objective range of the current population with
        ``options.population_tolerance``.
        With ``options.skip_infeasible_objectives``, only the default criterion,
        :func:`population_objective_range`, and :func:`best_objective_change` are accepted;
        another criterion raises ValueError before any evaluation.
    convergence_options : Mapping[str, object] | None
        Dictionary-like keyword arguments for ``convergence_function``. Omission passes no
        keywords. The criterion does not receive the method's option record. Without
        ``convergence_function``, the default criterion receives them. Its only
        option, ``tolerance``, replaces ``population_tolerance``, and another name raises
        TypeError.

    Returns
    -------
    PopulationOptimizationResult
        Best design/objective, initial and final populations/objectives,
        termination status, evaluation counts, and differential-evolution
        generation history. ``status`` follows the result signals of
        :mod:`designoptpy.point.methods.population`: CONVERGED requires the convergence test
        and a feasible returned design; OBJECTIVE_THRESHOLD (``objective_threshold``) gives
        success with a feasible returned design. When ``problem.evaluation_budget``
        denies a trial batch, the run
        stops with status MAX_EVALUATIONS and keeps the last evaluated population; the denied
        generation has no record. A denied initial population returns the first planned row
        with a NaN objective.

    Notes
    -----
    This function has the attribute ``supports_infinite_objective = True``.
    :func:`penalty_barrier` reads it to accept this solver in barrier mode.
    A barrier subproblem gives positive infinity for a design outside the feasible region.
    A barrier subproblem has no constraints, so selection only compares a trial value with its
    target value, and an infinite trial never replaces a finite target. The default objective
    range is not finite while a member has an infinite value, so such a population does not
    report convergence.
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
