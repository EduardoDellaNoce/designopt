# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar with genetic selection, crossover, mutation, and survivor selection.

The function preserves valid initial population rows and samples missing rows. An initial matrix
with shape (0, n_variables) requests a fully generated population. It returns the best observed
design, initial and final populations, counts, stopping evidence, and generation history. The
default operators are normalized_fitness, roulette_wheel_selection, heuristic_crossover, and
uniform_mutation. The function projects crossover offspring and mutated candidates to the design
domain. It clips each coordinate to the box (the Euclidean projection onto the box) and rounds
integer coordinates to integers inside their bounds. The mutation callback receives only the
selected rows. A generation without selected rows does not call it.

Fitness converts minimization objectives into selection weights. Selection produces parent pairs,
crossover combines parents, and mutation changes selected coordinates. Rows produced by crossover
or mutation are new proposals. A new proposal that exactly repeats a current population row, for
example the unmutated copy of its better parent after heuristic crossover, reuses that row's known
objective value; only the other new proposals are evaluated. This default rule compares with the
current population only: equal proposals of one generation and designs of earlier generations are
evaluated again. ``reuse_evaluated_designs=True`` widens the rule to every design of the run: an
exact-design store evaluates only the new distinct proposals of a generation and serves the others
from their first observation (see :mod:`designoptpy.point.methods.population`). A proposal
replaces its corresponding member if it ranks before the member or the member age exceeds
maximum_population_age. The function tracks the best design separately, so an age replacement
cannot lose the reported incumbent (best candidate so far). The default criterion compares the
current population's objective range (one member: the change of the best objective). Small
population spread can occur before the relevant region is explored and does not certify global
optimality. A population with an infeasible member does not converge. A fixed box stops after the
initial evaluation, with zero generations.

Selection compares designs by the default ``constraint_selection="feasible-first"`` rule of
:mod:`designoptpy.point.methods.population`, or by the scalar merit under ``"scalar-merit"``. A
feasible design ranks before an infeasible one. Feasible pairs compare the objective. Infeasible
pairs compare the largest constraint excess, then the objective. While a member is infeasible,
the default fitness uses rank weights: the best of n members weighs n and the worst weighs 1.
These weights need no penalty factor, which would mix constraint and objective units. Age
replacement cannot turn a feasible member into an infeasible one.

Age rule. Every member age grows by one in each generation. A replacement by a new proposal resets
the age to one; a replacement by an unchanged row keeps the grown age. Thus an expired member that
received no new proposal stays expired and accepts its next new proposal, whatever its objective.
The age limit is therefore the maximum number of generations a member survives unchanged.

Assumptions and limits. Reusing a known value assumes a deterministic objective: the same design
always returns the same value. The reuse changes no design, value, or random draw of a
deterministic run and lowers the objective row count. A noisy objective gets no fresh sample for an
exact copy. The default fitness gives zero selection weight to a positive-infinity objective, the
mark of a barrier-rejected design, and normalizes the finite values only. If no member has a finite
objective, no selection weight exists and the run stops before the next generation with status
NO_FINITE_CANDIDATE (success False). This status names the stop reason only. An age replacement can
make every member infinite after a finite incumbent was found. The run then returns that finite
incumbent with this status. The iteration limit did not end such a run, so MAX_ITERATIONS would be
false. The status is also NO_FINITE_CANDIDATE whenever the incumbent has no finite objective, for
example with max_iterations=0. With ``skip_infeasible_objectives=True`` an infeasible member has
no evaluated objective. The stop test then reads only the evaluated (feasible) members, so a
population without a feasible member continues and ranks by excess. An infeasible incumbent keeps
the unavailable value positive infinity and the stop reason of the loop.

GeneticIteration separates parent fitness and indices, crossover offspring,
mutated candidates, reused objective values, and final survivors.
Design matrices have shape (population_size, n_variables).
Masks select individuals, and parent_indices contains one row per couple.
These fields describe successive stages rather than one simultaneous population
state.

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

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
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
    """Configure genetic variation and population replacement age.

    The default crossover_rate=1 applies crossover to every selected pair, and mutation_rate=0.5
    selects individual rows for mutation. maximum_population_age=10 allows forced replacement after
    the member age exceeds ten. Inherited PopulationOptions supplies 40 members, 100 generations,
    population_tolerance=1e-5, evaluation policy, random generator ``rng``, and retention controls.
    Rates choose attempted variation; rank and age comparisons decide which candidates survive.

    Attributes
    ----------
    crossover_rate : float
        Probability that a pair of parents produces offspring by crossover
        rather than being copied through unchanged.
    mutation_rate : float
        Per-individual probability of random mutation applied to offspring.
    maximum_population_age : int
        Maximum number of generations a member may survive unchanged, default 10. A nonnegative
        integer. Each generation adds one to every age. A member whose age exceeds this limit
        accepts the proposal of its row whatever its objective, unless the member is feasible and
        the proposal is not. Acceptance of a new crossover or
        mutation row resets the age to one; acceptance of an unchanged row keeps the grown age,
        so the member stays expired until a new proposal replaces it.
    """

    crossover_rate: float = 1.0
    mutation_rate: float = 0.5
    maximum_population_age: int = 10

    def __post_init__(self) -> None:
        """Validate variation probabilities and the integer replacement-age limit.

        The method checks inherited population controls and freezes the configuration.
        Probability bounds define valid variation decisions.
        The age limit controls forced replacement.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`GeneticAlgorithmOptions`.

        Returns
        -------
        None
            The method validates and initializes this GeneticAlgorithmOptions instance in place.
            It returns no value.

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
        validate_integer(self.maximum_population_age, "maximum_population_age", minimum=0)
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
    evaluation_is_reused : BoolArray
        Per-individual mask of new crossover or mutation rows that reuse a known objective value
        instead of a new evaluation. By default such a row exactly repeats a current population
        row. With ``reuse_evaluated_designs=True`` it exactly repeats a design that the run
        evaluated before, also an earlier row of the same generation.
    survivor_is_new : BoolArray
        Per-individual mask of accepted replacements, including age replacements.
    population_age : IntArray
        Survivor ages after selection. A member replaced by a new crossover or mutation row has
        age one; every other member keeps its age grown by one.
    evaluation_origin : IntArray | None
        With ``reuse_evaluated_designs=True``: generation and row of the observation of each
        new crossover or mutation row, shape (n_population, 2). Generation 0 is the initial
        population; in a later generation the row indexes ``mutated``. A row evaluated in this
        generation names this generation and its own row. An unchanged row requests no
        observation and holds (-1, -1). None when the run kept no store (the default).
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
    """Convert minimization objectives to nonnegative normalized selection weights.

    The function flattens the objective values. It gives zero fitness to positive infinity, the
    mark of a barrier-rejected design. It normalizes the finite values only: it divides them by
    their largest magnitude, then uses ``(1 - (f - f_min) / (f_max - f_min)) ** exponent``. The
    best finite
    objective maps to one and the worst to zero; equal finite values all map to one. Larger
    exponents favor lower objectives more strongly; exponent zero gives every finite value the
    same weight (uniform selection).

    Dividing by the largest magnitude first keeps ``f_max - f_min`` inside the float64 range. The
    weights use the current population range, so adding candidates can change the fitness of
    existing candidates. Finite-only normalization keeps rejected values from corrupting the
    weights of the searchable candidates.

    Parameters
    ----------
    objectives : array_like
        Objective values, flattened to one value per individual: finite values or positive
        infinity. At least one value must be finite.
    exponent : float
        Finite nonnegative power applied to the normalized fitness values, default 1. Values
        above one increase selection pressure toward lower objectives, values between zero and
        one flatten nonzero fitness differences, and zero gives equal weights.

    Returns
    -------
    FloatArray
        Fitness vector in [0, 1] with shape ``(n_individuals,)``. The best finite objective maps
        to one, the worst finite objective to zero, and positive infinity to zero.

    Raises
    ------
    ValueError
        A value is NaN or negative infinity, no value is finite, or the exponent is negative or
        not finite.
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
    """Draw fitness-weighted parent pairs with distinct members within each pair.

    The function requires finite nonnegative vector weights with a positive sum and a NumPy random
    Generator. It uses half the population size, rounded down, when number_of_couples is omitted.
    Otherwise, it rounds the finite nonnegative scalar down to an integer count. It draws the first
    member from all weights, then excludes it from the second draw. If remaining weights sum to
    zero, it samples the other members uniformly. Different pairs can repeat the same members. The
    function rescales by the largest weight before normalization to prevent sum overflow. Common
    positive weight scaling therefore preserves selection probabilities.

    Parameters
    ----------
    fitness : FloatArray
        One-dimensional, finite, nonnegative selection weights, one per
        individual. At least one weight must be positive.
    rng : Generator
        NumPy Generator of the run, supplying parent-selection draws. An integer seed is not
        accepted here: the algorithm calls the operator once per generation, and a seed would
        repeat the same draws in every generation.
    number_of_couples : int | float | None
        Finite nonnegative count rounded down to complete parent pairs.
        If omitted, the function uses half the population size rounded down.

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

    The function requires equal finite paired parent matrices and one finite fitness value per
    parent row. On equal fitness, it selects parent_two as the better parent. It draws one uniform
    extrapolation factor per pair. The extrapolated child can leave the parental box; the
    optimizer separately projects its candidate designs.

    Parameters
    ----------
    parent_one : FloatArray
        First parent matrix, shape ``(n_pairs, n_variables)``.
    parent_two : FloatArray
        Second parent matrix with the same shape and pair ordering.
    rng : Generator
        NumPy Generator of the run, supplying extrapolation factors.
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
    """Replace one selected coordinate per parent row with a uniform bounded value.

    The function copies the parent matrix and uses the supplied NumPy Generator for coordinate and
    value draws. It returns the same shape and row order, and an empty parent matrix unchanged.
    Uniform resampling explores a coordinate without using objective derivatives.

    Parameters
    ----------
    parents : FloatArray
        Parent matrix with one design per row with shape ``(n_parents, n_variables)``.
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    rng : Generator
        NumPy Generator of the run, supplying coordinate and bounded-value draws.

    Returns
    -------
    FloatArray
        Mutated copy with the same shape and row order as ``parents``. Exactly
        one randomly selected variable per nonempty row is resampled uniformly
        between its corresponding bounds.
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
    """Minimize a bounded scalar with configurable genetic operators and global-best evidence.

    The function uses valid initial rows, samples only missing population rows, and projects
    designs to the problem domain. Each generation runs fitness, parent selection, crossover,
    mutation, and age and rank survivor comparisons. The function calls mutation_function
    only when at least one row is selected for mutation, as it calls crossover_function only for
    selected pairs. The default operators draw no random values for an empty selection, so this
    guard leaves their random stream unchanged. The function returns the best observed design,
    initial and final populations, counts, status, and generation history. Population-spread
    convergence measures agreement among current observations rather than global optimality.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : GeneticAlgorithmOptions | None
        Population and generation budgets, convergence tolerance, operator rates,
        age limit, evaluation policy, and random generator ``rng``. If omitted, the function uses
        :class:`GeneticAlgorithmOptions` defaults.
    fitness_function : FitnessFunction
        Callback that converts the current objective vector into one fitness
        value per individual. It receives ``fitness_options`` as keywords. The default
        :func:`normalized_fitness` applies while every member is feasible; rank weights replace
        it, and its ``fitness_options``, while a member is infeasible. A supplied function always
        applies and receives only the objectives.
        ``options.skip_infeasible_objectives`` requires the default function, because a
        supplied function would receive unavailable values; another function raises
        ValueError.
    selection_function : SelectionFunction
        Callback that receives the fitness vector, the run's random generator ``rng``, and
        ``selection_options`` and returns zero-based (first index is 0) parent-index pairs.
    crossover_function : CrossoverFunction
        Callback called as ``crossover_function(parent_one, parent_two, rng,
        fitness_one=..., fitness_two=..., **crossover_options)``. It returns two child
        matrices. ``fitness_one`` and ``fitness_two`` hold one parent fitness value per
        pair. A callback that ignores them must still accept them.
    mutation_function : MutationFunction
        Callback that receives selected offspring, the variable bounds, the
        run's random generator ``rng``, and ``mutation_options`` and returns mutated designs.
        It receives at least one row; a generation without selected rows does not call it.
    fitness_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``fitness_function``; omitted means no
        extra arguments.
    selection_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``selection_function``; omitted means
        no extra arguments.
    crossover_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``crossover_function``; omitted means
        no extra arguments. The names ``fitness_one`` and ``fitness_two`` are reserved.
    mutation_options : Mapping[str, object] | None
        Dictionary-like named arguments forwarded to ``mutation_function``; omitted means no
        extra arguments.
    sampling_function : PopulationSampler | None
        Optional ``(problem, missing_count, rng, sampling_options) -> samples``
        callback. The function keeps supplied initial rows and requests only missing rows.
        The callback returns finite real samples with shape ``(missing_count, n_variables)``.
        The method projects all initial designs to box and integer restrictions.
        If no rows are missing, the sampler is not called.
    sampling_options : Mapping[str, object] | None
        Dictionary-like option names and values passed as the sampling callback's fourth positional
        argument.
    convergence_function : PopulationConvergence | None
        Optional criterion called after each generation as
        ``convergence_function(state, **convergence_options) -> bool``. ``state`` is a
        read-only :class:`PopulationState` with the generation index, the current and
        previous best designs and scalars, and the current and previous populations and
        their scalars. A true return value requests convergence. Under
        ``constraint_selection="feasible-first"``, a true value counts only when every member is
        feasible. A convergence decision remains subject to final feasibility. If omitted, the
        function compares the objective range of
        the current population with ``options.population_tolerance``. A one-member population
        has no range, so the default then compares successive best objectives with tolerance
        1e-6 (the rule of :func:`best_objective_change`).
        With ``options.skip_infeasible_objectives``, only the default criterion,
        :func:`population_objective_range`, and :func:`best_objective_change` are accepted;
        another criterion raises ValueError before any evaluation.
    convergence_options : Mapping[str, object] | None
        Dictionary-like keyword arguments for ``convergence_function``. Omission passes no
        keywords. The criterion does not receive the method's option record. Without
        ``convergence_function``, the default criterion receives them. Its only option,
        ``tolerance``, replaces ``population_tolerance`` or the 1e-6 change tolerance of one
        member, and another name raises TypeError.

    Returns
    -------
    PopulationOptimizationResult
        Best design and objective, initial and final populations, and their objectives.
        The result includes termination status, evaluation counts, and retained generation
        records. ``status`` follows the result signals of
        :mod:`designoptpy.point.methods.population`: CONVERGED requires the convergence test
        and a feasible returned design; OBJECTIVE_THRESHOLD (``objective_threshold``) gives
        success with a feasible returned design. When no member has a finite objective,
        the run stops with status
        NO_FINITE_CANDIDATE. The result keeps the incumbent, which is finite when an earlier
        generation found a finite value. When
        ``problem.evaluation_budget`` denies a proposal batch, the run stops with status
        MAX_EVALUATIONS and keeps the last evaluated population; the denied generation has no
        record. A denied initial population returns the first planned row with a NaN objective.

    Notes
    -----
    This function has the attribute ``supports_infinite_objective = True``.
    :func:`penalty_barrier` reads it to accept this solver in barrier mode. The default fitness
    gives a positive-infinity member zero selection weight. A barrier subproblem has no
    constraints, so survivor selection compares a proposal value with its member value, and an
    infinite proposal never replaces a finite member by objective. A custom ``fitness_function``
    must accept positive infinity to keep this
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
        offspring = problem.project(offspring)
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
    """Return reciprocal fitness scaled by the smallest objective, ``min(f) / f``.

    Smaller objectives receive larger fitness, and the best objective receives fitness one. Fitness
    is a nonnegative selection weight. An empty input returns an empty vector.

    Roulette selection probabilities depend only on the ratios of the weights. Scaling every
    reciprocal ``1 / f`` by the same positive factor ``min(f)`` therefore keeps the reciprocal
    selection probabilities, and the values stay in (0, 1] instead of overflowing for very small
    objectives. Zero and negative objectives have no meaningful reciprocal weight; they require
    another fitness transform, for example :func:`normalized_fitness`.

    Parameters
    ----------
    objectives : array_like
        Finite, strictly positive objective values, flattened to one value per individual.

    Returns
    -------
    FloatArray
        Fitness vector in (0, 1] with shape ``(n_individuals,)``.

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
    """Return two complementary convex parent averages per pair.

    The function requires matching finite paired parent matrices and draws one uniform factor per
    pair. It ignores the optional fitness arrays. Each offspring stays in the coordinate box
    containing its two parents because its weights sum to one.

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
    rng : Generator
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
    """Return paired children by randomly exchanging parent coordinates.

    The function requires matching finite parent matrices and ignores optional fitness arrays.
    It chooses each coordinate source with probability one-half and gives the other
    child the opposite parent's value.
    Every offspring coordinate therefore preserves one of the corresponding parent
    values.

    Parameters
    ----------
    parent_one : FloatArray
        First parent matrix, shape ``(n_pairs, n_variables)``.
    parent_two : FloatArray
        Second parent matrix with the same shape and pair ordering.
    rng : Generator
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
    use_one = rng.random(parent_one.shape) < 0.5
    return np.where(use_one, parent_one, parent_two), np.where(use_one, parent_two, parent_one)


def boundary_mutation(
    parents: FloatArray, lower: FloatArray, upper: FloatArray, rng: Generator
) -> FloatArray:
    """Move one random coordinate per parent row to its lower or upper bound.

    The function copies the parent matrix and uses equal probability for the two endpoints.
    It returns an empty parent matrix unchanged.
    Endpoint mutation explores boundary values without derivative information.

    Parameters
    ----------
    parents : FloatArray
        Parent matrix with one design per row with shape ``(n_parents, n_variables)``.
    lower : FloatArray
        Per-variable lower bounds.
    upper : FloatArray
        Per-variable upper bounds.
    rng : Generator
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
    indices = rng.integers(0, children.shape[1], size=children.shape[0])
    rows = np.arange(children.shape[0])
    select_upper = rng.random(children.shape[0]) < 0.5
    children[rows, indices] = np.where(select_upper, upper[indices], lower[indices])
    return children


def _number_of_couples(value: int | float) -> int:
    """Return a nonnegative integer mating-pair count by rounding down.

    The function requires a finite real scalar, rejects boolean values, and allows zero.
    Fractional counts specify no partial pair.

    Parameters
    ----------
    value : int | float
        Requested number of couples, a finite nonnegative real scalar.

    Returns
    -------
    int
        ``floor(value)``, a nonnegative integer.

    Raises
    ------
    ValueError
        The value is boolean, complex, nonnumeric, not finite, or negative.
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
    """Return validated matching finite parent-row matrices.

    The function requires two-dimensional parent_one and the same shape for parent_two.
    It rejects implicit broadcasting, so every row identifies exactly one paired couple.

    Parameters
    ----------
    parent_one, parent_two : ArrayLike
        Parent design rows, shape (n_couples, n_variables); row i of each forms couple i.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The two finite parent matrices, shape (n_couples, n_variables).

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
    """Copy callback keyword options into a dictionary.

    If value is None, the function returns an empty dictionary.
    Otherwise, it requires a mapping with string keys.
    Adding or replacing dictionary entries leaves the caller's mapping unchanged. Nested option
    objects remain shared. Copying entries while sharing nested objects is a shallow copy.

    Parameters
    ----------
    value : Mapping[str, object] | None
        Callback keyword options, or None for no options. Values can have callback-defined types.
    name : str
        Option-field name used in validation errors.

    Returns
    -------
    dict[str, object]
        New dictionary with string keys. Nested option values remain shared.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping when supplied.")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings.")
    return dict(value)
