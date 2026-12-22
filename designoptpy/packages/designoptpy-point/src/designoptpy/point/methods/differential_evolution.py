# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Differential evolution: population steps built from differences of members.

Differential evolution (DE) builds each new trial design from differences of population members.
The shared population rules (comparison of designs, convergence, objective skip, and
exact-design reuse) are in :mod:`designoptpy.point.methods.population`, and the result signals
in :class:`~designoptpy.point.PopulationOptimizationResult`. The DE/rand/1/bin scheme of
Storn and Price applies these steps to every population row i, the target x_i:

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
population contracts. Excluding the target from r1, r2, r3 keeps the target row out of this
mutation. The forced coordinate makes every trial take at least one donor coordinate. The strict
test draw < CR makes each other coordinate come from the donor with probability exactly CR.

Clipping each coordinate separately is the Euclidean projection onto the box, so a row on one
bound keeps moving in its other coordinates. The donor is projected before recombination, and
every target lies in the domain, so every trial lies in the domain. A trial can still equal its
target, for example when clipping returns a donor coordinate to the bound that the target holds.
Reusing the known value then saves a callback row and changes no deterministic result. Strict
improvement keeps each feasible member's objective from increasing. Population agreement does
not prove a global minimum.

Self-adapting control parameters (jDE). Each member carries its own F and CR. Before mutation,
the method independently proposes a new value for each parameter with probability 0.1.
It draws F uniformly from [0.1, 1) and CR uniformly from [0, 1). Only an accepted trial
passes its parameters to the next generation. This favors settings that produced improvements.

Strategy adaptation (SaDE). Each target uses a strategy selected by stochastic universal sampling.
This method places equally spaced points with a random offset on the cumulative probability
intervals. A shuffle assigns the selected strategies to targets. The strategies use distinct
random rows a, b, c, d, e from outside the target i. Write x for the target and y for the
best member at the start of the generation. The following formulas give the unprojected donors.

0. DE/rand/1/bin uses a + F*(b - c).
1. DE/rand-to-best/2/bin uses x + F*((y - x) + (a - b) + (c - d)), as in Qin et al.
2. DE/rand/2/bin uses a + F*((b - c) + (d - e)).
3. DE/current-to-rand/1 uses x + K*(a - x) + F*(b - c), with K uniform in [0, 1).
   The whole projected donor becomes the trial. There is no crossover.

SaDE draws F from a normal distribution with mean 0.5 and standard deviation 0.3.
Each binomial strategy draws CR from a normal distribution with standard deviation 0.1.
It repeats draws outside [0, 1]. Strategies start equally likely, with CR means of 0.5.
After the learning period, each generation uses the preceding period of results.
The probability of each strategy is proportional to its fraction of accepted trials plus
0.01. No attempts give a zero fraction. The offset keeps every strategy available.
Each CR mean becomes the median of successful draws for its strategy. An empty sample
keeps the previous mean. Both adaptive methods use the projection and strict selection above.

References
----------
Storn and Price (1997), Journal of Global Optimization 11, 341-359.
Brest et al. (2006), IEEE Transactions on Evolutionary Computation 10, 646-657, section V.
Qin, Huang and Suganthan (2009), IEEE Transactions on Evolutionary Computation 13, 398-417,
section IV and Table II.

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
>>> run = differential_evolution(problem, options=DifferentialEvolutionOptions(
...     control="sade", population_size=8, learning_period=2, max_iterations=3,
...     retain_adaptation=True, rng=7,
... ))
>>> run.history[0].adaptation.strategy_probabilities.tolist()
[0.25, 0.25, 0.25, 0.25]
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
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

    The class inherits the fields of :class:`~designoptpy.point.PopulationOptions`.
    Each target needs three other distinct rows, or five for strategy adaptation.
    The minimum ``population_size`` is therefore 4, or 6 for ``"sade"``.

    Attributes
    ----------
    mutation_factor : float, default=0.8
        Mutation factor F in (0, 2]. It scales the difference x_r2 - x_r3 of the donor.
        Values above one give steps longer than the population differences.
    crossover_probability : float, default=0.5
        Crossover constant CR in [0, 1]: the probability that a trial coordinate other
        than the forced coordinate comes from the donor. CR=0 takes only the forced coordinate from
        the donor, and CR=1 copies the whole donor.
    control : {"fixed", "jde", "sade"}, default="fixed"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        ``"fixed"`` uses the supplied F and CR throughout. ``"jde"`` uses them to initialize
        each member, then adapts them by selection. ``"sade"`` learns strategy probabilities
        and crossover rates. It requires the F and CR options to stay at their defaults.
    learning_period : int, default=50
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Positive number of generations in the SaDE memory. Only ``"sade"`` permits a change.
    retain_adaptation : bool, default=False
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Keep the trial controls and learning diagnostics in each generation record.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or violates a domain or combination above.
    """

    mutation_factor: float = 0.8
    crossover_probability: float = 0.5
    control: Literal["fixed", "jde", "sade"] = "fixed"
    learning_period: int = 50
    retain_adaptation: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        PopulationOptions.__post_init__(self)
        validate_integer(self.learning_period, "learning_period", minimum=1)
        if not isinstance(self.retain_adaptation, bool):
            raise TypeError("retain_adaptation must be a boolean.")
        object.__setattr__(
            self, "control", parse_choice(self.control, ("fixed", "jde", "sade"), name="control")
        )
        if self.control == "sade":
            if self.population_size < 6:
                raise ValueError("control='sade' requires population_size of at least 6.")
            if self.mutation_factor != 0.8 or self.crossover_probability != 0.5:
                raise ValueError(
                    "control='sade' requires default mutation_factor and crossover_probability."
                )
        elif self.learning_period != 50:
            raise ValueError("Changing learning_period requires control='sade'.")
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
class DifferentialEvolutionAdaptation(ImmutableArrayRecord):
    """Control parameters and learning history for one generation of differential evolution.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Each row corresponds to one target. Strategy columns follow the order in
    :class:`DifferentialEvolutionIteration`. Fields specific to another control mode are None.

    Attributes
    ----------
    mutation_factors : FloatArray
        Trial mutation factors F. SaDE permits negative values.
    crossover_probabilities : FloatArray
        Trial crossover probabilities CR in [0, 1]. NaN marks a trial without crossover.
    member_mutation_factors : FloatArray | None
        Mutation factors carried by the jDE population after selection.
    member_crossover_probabilities : FloatArray | None
        Crossover probabilities carried by the jDE population after selection.
    strategy_probabilities : FloatArray | None
        SaDE probabilities for the four strategies used to generate these trials.
    crossover_means : FloatArray | None
        Means for the three SaDE binomial strategies before drawing the trial probabilities.
    attraction_factors : FloatArray | None
        SaDE current-to-rand coefficients K. NaN marks other strategies.
    strategy_attempts : IntArray | None
        SaDE trial counts by generation and strategy, oldest first. The window ends with
        this generation and holds at most ``learning_period`` generations.
    strategy_successes : IntArray | None
        Accepted trial counts in the same window as ``strategy_attempts``.
    """

    mutation_factors: FloatArray
    crossover_probabilities: FloatArray
    member_mutation_factors: FloatArray | None = None
    member_crossover_probabilities: FloatArray | None = None
    strategy_probabilities: FloatArray | None = None
    crossover_means: FloatArray | None = None
    attraction_factors: FloatArray | None = None
    strategy_attempts: IntArray | None = None
    strategy_successes: IntArray | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DifferentialEvolutionIteration(PopulationIteration):
    """One generation of differential evolution: donors, recombination, and selection.

    Source indices refer to ``starting_population``, written ``x`` below. For DE/rand/1/bin
    these identities hold bit for bit:

    - ``base_vectors == x[donor_indices[:, 0]]``;
    - ``difference_vectors == x[donor_indices[:, 1]] - x[donor_indices[:, 2]]``;
    - ``donor_vectors == problem.project(base_vectors + F * difference_vectors)``;
    - ``recombination_mask == (recombination_factors < CR)``, except at ``forced_coordinates[i]`` of
      each row i, where the mask is True.

    Attributes
    ----------
    donor_indices : IntArray
        Distinct random rows other than the target. Each row holds [a, b, c] or, for SaDE,
        [a, b, c, d, e]. The strategy uses the leading three, four or five entries.
    donor_vectors : FloatArray
        Projected donors before recombination, shape (n_population, n_variables).
    trial_vectors : FloatArray
        Trials before selection, shape (n_population, n_variables).
    recombination_factors : FloatArray
        Uniform draws in [0, 1) compared with CR, shape (n_population, n_variables). The forced
        coordinate also has a draw. NaN marks a trial without crossover.
    recombination_mask : BoolArray
        True where the trial coordinate comes from the donor, shape (n_population, n_variables).
        Equal donor and target coordinates cannot reveal this decision, so the record stores it.
    forced_coordinates : IntArray
        Zero-based forced coordinate j_rand of each target, shape (n_population,).
        A trial without crossover has -1 here and a mask of all True.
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
    strategy_indices : IntArray | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        SaDE strategy per target. The indices 0 through 3 identify DE/rand/1/bin,
        DE/rand-to-best/2/bin, DE/rand/2/bin and DE/current-to-rand/1, respectively.
        None means every target uses DE/rand/1/bin.
    starting_best_index : int | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Index of the best member before SaDE mutation, used by rand-to-best. Otherwise None.
    adaptation : DifferentialEvolutionAdaptation | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Parameters and learning history when ``retain_adaptation=True``, otherwise None.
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
    strategy_indices: IntArray | None = None
    starting_best_index: int | None = None
    adaptation: DifferentialEvolutionAdaptation | None = None

    @property
    def base_vectors(self) -> FloatArray:
        """First random members a, the bases for DE/rand/1/bin and DE/rand/2/bin.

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
        """Differences b - c, used by all strategies except DE/rand-to-best/2/bin.

        The property returns the first random difference only for DE/rand/2/bin.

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


@dataclass(slots=True)
class _StrategyOutcomes:
    """SaDE observations from one generation, independent of history retention."""

    attempts: IntArray
    successes: IntArray
    successful_crossovers: tuple[FloatArray, ...]


def _sade_controls(
    generator: np.random.Generator,
    size: int,
    memory: deque[_StrategyOutcomes],
    learning_period: int,
    crossover_means: FloatArray,
) -> tuple[FloatArray, IntArray, FloatArray]:
    """Update crossover means in place and return probabilities, strategies and trial CR."""
    probabilities = np.full(4, 0.25)
    if len(memory) == learning_period:
        attempts = np.sum([generation.attempts for generation in memory], axis=0)
        successes = np.sum([generation.successes for generation in memory], axis=0)
        # A strategy without attempts has no successes. A denominator of one gives rate zero.
        rates = successes / np.maximum(attempts, 1) + 0.01
        probabilities = rates / rates.sum()
        for strategy in range(3):
            samples = np.concatenate([g.successful_crossovers[strategy] for g in memory])
            if samples.size:
                crossover_means[strategy] = np.median(samples)

    # Stochastic universal sampling. Only the three interior boundaries separate strategies.
    points = (np.arange(size) + generator.random()) / size
    strategies = np.searchsorted(np.cumsum(probabilities)[:-1], points, side="right")
    generator.shuffle(strategies)
    crossover = np.full(size, np.nan)
    pending = strategies != 3
    while np.any(pending):
        crossover[pending] = generator.normal(crossover_means[strategies[pending]], 0.1)
        pending = (crossover < 0.0) | (crossover > 1.0)
    return probabilities, strategies, crossover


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
    """Minimize a bounded scalar objective with fixed or adaptive differential evolution.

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
    member_factors = np.full(size, options.mutation_factor)
    member_crossover = np.full(size, options.crossover_probability)
    memory: deque[_StrategyOutcomes] = deque()
    crossover_means = np.full(3, 0.5)
    for iteration in range(1, generations + 1):
        previous_population = population.copy()
        previous_values = values.copy()
        previous_best_point = best_point.copy()
        previous_best_index = best_index
        previous_best_objective_value = best_objective_value

        # Step 1: Choose trial controls before mutation. jDE proposals leave the member's
        # parameters unchanged until selection. SaDE learns only from completed generations.
        strategies = None
        attraction = None
        probabilities = None
        if options.control == "jde":
            factors = np.where(
                generator.random(size) < 0.1, generator.uniform(0.1, 1.0, size), member_factors
            )
            crossover = np.where(
                generator.random(size) < 0.1, generator.random(size), member_crossover
            )
        elif options.control == "sade":
            probabilities, strategies, crossover = _sade_controls(
                generator, size, memory, options.learning_period, crossover_means
            )
            factors = generator.normal(0.5, 0.3, size)
        else:
            factors, crossover = member_factors, member_crossover

        # Draw distinct rows excluding target i. Shift indices at or above i by one.
        n_sources = 3 if strategies is None else 5
        donor_indices = np.empty((size, n_sources), dtype=np.int64)
        for row in range(size):
            others = generator.choice(size - 1, size=n_sources, replace=False)
            donor_indices[row] = others + (others >= row)
        a, b, c = (population[column] for column in donor_indices[:, :3].T)
        if strategies is None:
            donors = a + factors[:, None] * (b - c)
        else:
            # Qin et al. use the target as the base of their rand-to-best/2 strategy.
            donors = np.empty_like(population)
            rand_one = strategies == 0
            donors[rand_one] = a[rand_one] + factors[rand_one, None] * (b[rand_one] - c[rand_one])
            toward_best = strategies == 1
            x = population[toward_best]
            d = population[donor_indices[toward_best, 3]]
            donors[toward_best] = x + factors[toward_best, None] * (
                (best_point - x) + (a[toward_best] - b[toward_best]) + (c[toward_best] - d)
            )
            rand_two = strategies == 2
            d, e = (population[column] for column in donor_indices[rand_two, 3:].T)
            donors[rand_two] = a[rand_two] + factors[rand_two, None] * (
                (b[rand_two] - c[rand_two]) + (d - e)
            )
            toward_random = strategies == 3
            attraction = np.full(size, np.nan)
            attraction[toward_random] = generator.random(np.count_nonzero(toward_random))
            x = population[toward_random]
            donors[toward_random] = (
                x
                + attraction[toward_random, None] * (a[toward_random] - x)
                + factors[toward_random, None] * (b[toward_random] - c[toward_random])
            )
        donors = problem.project(donors)

        # Step 2: Binomial recombination. Coordinate j comes from the donor when its draw is
        # below CR or when j is the forced coordinate j_rand of the row.
        if strategies is None:
            recombination_factors = generator.random((size, dimension))
            use_donor = recombination_factors < crossover[:, None]
            forced_coordinates = generator.integers(dimension, size=size)
            use_donor[rows, forced_coordinates] = True
        else:
            binomial = strategies != 3
            n_binomial = np.count_nonzero(binomial)
            recombination_factors = np.full((size, dimension), np.nan)
            recombination_factors[binomial] = generator.random((n_binomial, dimension))
            use_donor = recombination_factors < crossover[:, None]
            use_donor[~binomial] = True
            forced_coordinates = np.full(size, -1, dtype=np.int64)
            forced_coordinates[binomial] = generator.integers(dimension, size=n_binomial)
            use_donor[binomial, forced_coordinates[binomial]] = True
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
        if options.control == "jde":
            member_factors[accepted] = factors[accepted]
            member_crossover[accepted] = crossover[accepted]
        elif strategies is not None:
            if len(memory) == options.learning_period:
                memory.popleft()
            memory.append(
                _StrategyOutcomes(
                    attempts=np.bincount(strategies, minlength=4),
                    successes=np.bincount(strategies[accepted], minlength=4),
                    successful_crossovers=tuple(
                        crossover[accepted & (strategies == k)] for k in range(3)
                    ),
                )
            )
        adaptation = None
        if options.retain_adaptation:
            adaptation = DifferentialEvolutionAdaptation(
                mutation_factors=factors,
                crossover_probabilities=crossover,
                member_mutation_factors=member_factors if options.control == "jde" else None,
                member_crossover_probabilities=member_crossover
                if options.control == "jde"
                else None,
                strategy_probabilities=probabilities,
                crossover_means=crossover_means if strategies is not None else None,
                attraction_factors=attraction,
                strategy_attempts=np.stack([g.attempts for g in memory]) if memory else None,
                strategy_successes=np.stack([g.successes for g in memory]) if memory else None,
            )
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
                strategy_indices=strategies,
                starting_best_index=previous_best_index if strategies is not None else None,
                adaptation=adaptation,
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
