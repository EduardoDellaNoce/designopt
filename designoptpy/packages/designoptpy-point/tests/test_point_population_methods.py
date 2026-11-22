# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check genetic algorithm, differential evolution, and particle swarm optimization.

Literal populations expose fitness, parent selection, crossover, mutation, and survivor decisions.
Explicit random number generators reproduce runs without changing shared random state.
Every evaluated and retained population stays in the box and keeps declared integer coordinates.
Callback arguments and zero variation rates must keep operator inputs and evaluated work.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import Generator, default_rng
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    DifferentialEvolutionOptions,
    EvaluationOptions,
    GeneticAlgorithmOptions,
    OptimizationProblem,
    ParticleSwarmOptions,
    PopulationState,
    arithmetic_crossover,
    best_objective_change,
    boundary_mutation,
    differential_evolution,
    genetic_algorithm,
    heuristic_crossover,
    inverse_fitness,
    logarithmic_barrier,
    normalized_fitness,
    particle_swarm,
    population_objective_range,
    roulette_wheel_selection,
    solve,
    uniform_mutation,
    variable_exchange_crossover,
)
from designoptpy.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration
from designoptpy.point.methods.genetic_algorithm import GeneticIteration
from designoptpy.point.methods.particle_swarm import ParticleSwarmIteration
from designoptpy.point.methods.sampling_optimization import SamplingOptions
from designoptpy.point.options import LocalOptions, PopulationOptions
from designoptpy.point.problem import Bounds, NonlinearConstraints
from designoptpy.point.results import (
    OptimizationResult,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)
from designoptpy.point.workflow_logging import ObjectiveLog


def _unit_interval_problem() -> OptimizationProblem:
    """Return a bounded scalar minimization problem with known ordering.

    No explicit inputs.

    Returns
    -------
    OptimizationProblem
        Bound-only problem for x**2, starting at 0.5 in [0, 1].

    Notes
    -----
    On [0, 1], x**2 orders the nonnegative candidate coordinates and minimizes at zero.
    """

    return OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=np.array([[0.5]]),
        lower=np.array([0.0]),
        upper=np.array([1.0]),
    )


def _fixed_sampler(
    _problem_value: OptimizationProblem,
    size: int,
    _generator: Generator,
    _options: Mapping[str, object],
) -> FloatArray:
    """Return a fixed population for operator input and output tests.

    Parameters
    ----------
    _problem_value : OptimizationProblem
        Required problem callback argument; the fixed sampler does not use it.
    size : int
        Requested number of sample rows; the fixed population provides at most four.
    _generator : Generator
        Required random number generator argument; this deterministic callback does not draw
        from it.
    _options : Mapping[str, object]
        Required sampler options mapping; the fixed fixture does not use it.

    Returns
    -------
    FloatArray
        Numerical result ``population[:size].copy()``.

    Notes
    -----
    The four literal scalar rows stay inside [0, 1]. Slicing returns a copy and draws no
    random values.
    """

    population = np.array([[0.1], [0.9], [0.2], [0.8]])
    return population[:size].copy()


def _fixed_selection(fitness: FloatArray, _generator: Generator) -> NDArray[np.int64]:
    """Pair adjacent members of a four-member population.

    Parameters
    ----------
    fitness : FloatArray
        One selection weight per population member; the deterministic fixture requires four.
    _generator : Generator
        Required random number generator argument; this deterministic callback does not draw
        from it.

    Returns
    -------
    NDArray[np.int64]
        Numerical result ``np.array([[0, 1], [2, 3]], dtype=np.int64)``.

    Notes
    -----
    The fixture requires exactly four weights and pairs indices (0, 1) and (2, 3),
    independently of fitness.
    """

    if fitness.shape != (4,):
        raise AssertionError("the deterministic selection expects four fitness values")
    return np.array([[0, 1], [2, 3]], dtype=np.int64)


def _never_converged(_state: PopulationState) -> bool:
    """Keep a test optimizer running until its iteration budget is exhausted.

    Parameters
    ----------
    _state : PopulationState
        Required population-state argument; this criterion always returns false.

    Returns
    -------
    bool
        False, so only the iteration budget terminates the controlled run.

    Notes
    -----
    A constant false predicate isolates budget termination from any numerical convergence
    rule.
    """

    return False


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl.

    Parameters
    ----------
    initial : ArrayLike, optional
        Finite two-coordinate design vector or sample-major design matrix. The default
        contains one row, (-1.5, 1.5).

    Returns
    -------
    OptimizationProblem
        Bound-only squared-distance problem centered at (0.25, -0.5), with the supplied
        initial designs and bounds [-2, 2]**2.

    Notes
    -----
    The squared-distance objective has its unique minimum at (0.25, -0.5) inside [-2, 2]**2.
    """

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem.

    Parameters
    ----------
    objective : Callable[[FloatArray], FloatArray] | None, optional
        Vectorized objective accepting shape (n_samples, 1) and returning one value per
        row. None selects x**2. The factory stores this callback without evaluating it.
    constraints : NonlinearConstraints | None, optional
        Optional nonlinear constraint provider; None adds no nonlinear constraints.

    Returns
    -------
    OptimizationProblem
        Scalar problem starting at zero in [-2, 2], with the selected objective and
        optional nonlinear constraints.

    Notes
    -----
    The scalar fixture uses [-2, 2] and start zero. Its default objective x**2 minimizes at
    zero.
    """
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_fitness_transforms_apply_reciprocals_and_normalized_exponents() -> None:
    """Inverse fitness uses reciprocals scaled by the smallest objective, min(f) / f, without
    overflow for tiny objectives. Normalized fitness applies the requested exponent, gives
    barrier-rejected positive infinity zero weight, and gives equal weights at exponent
    zero.

    Regression: Fitness transforms must not overflow reciprocals or assign weight to barrier-
    rejected designs.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Inverse fitness uses min(f)/f. Normalized fitness measures relative improvement within
    the finite objective range.
    """

    assert_allclose(inverse_fitness(np.array([2.0, 4.0, 1.0])), [0.5, 0.25, 1.0])
    assert_allclose(inverse_fitness(np.array([1e-310, 2e-310])), [1.0, 0.5])
    assert_allclose(
        normalized_fitness(np.array([2.0, 4.0, 1.0])),
        [2.0 / 3.0, 0.0, 1.0],
    )
    assert_allclose(normalized_fitness(np.array([3.0, 3.0])), [1.0, 1.0])
    assert_allclose(
        normalized_fitness(np.array([2.0, 4.0, 1.0]), exponent=2.0),
        np.array([2.0 / 3.0, 0.0, 1.0]) ** 2,
    )
    assert_allclose(normalized_fitness(np.array([2.0, np.inf, 1.0])), [0.0, 0.0, 1.0])
    assert_allclose(normalized_fitness(np.array([2.0, np.inf, 1.0]), exponent=0.0), [1, 0, 1])
    with pytest.raises(ValueError, match="finite value"):
        normalized_fitness(np.array([np.inf, np.inf]))
    with pytest.raises(ValueError, match="strictly positive"):
        inverse_fitness(np.array([1.0, 0.0]))


@pytest.mark.parametrize("values", [[0.0, 1e-300, 2e-300], [-1e308, 0.0, 1e308]])
def test_fitness_preserves_ranking_across_objective_units(values: list[float]) -> None:
    """Finite objectives retain strict ordering without overflow or unit floors.

    Regression: Changing objective units must not collapse fitness ranking.

    Parameters
    ----------
    values : list[float]
        Three finite objectives in increasing order with equal adjacent gaps, at tiny
        or near-maximum float64 scales.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Scaling before range arithmetic preserves the relative positions of the three ordered
    objective values.
    """
    np.testing.assert_allclose(normalized_fitness(values), [1.0, 0.5, 0.0], atol=1e-12)


@pytest.mark.parametrize("exponent", [-1.0, np.inf])
def test_fitness_rejects_invalid_pressure(exponent: float) -> None:
    """Selection pressure is finite and nonnegative.

    Regression: Negative or infinite selection pressure must fail validation.

    Parameters
    ----------
    exponent : float
        Invalid selection-pressure exponent: minus one or positive infinity. Cases:
        ``-1.0``, ``np.inf``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The exponent must be finite and nonnegative to preserve the intended fitness ordering.
    """
    with pytest.raises(ValueError, match="exponent"):
        normalized_fitness([0, 1], exponent=exponent)


def test_crossover_operators_preserve_parent_sum_bounds_and_exchange_values() -> None:
    """Arithmetic, heuristic, and variable exchange retain their defining invariants.

    Regression: Crossover must preserve its interpolation, extrapolation, and coordinate-exchange
    invariants.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Complementary arithmetic weights preserve parent sums; exchange selects parent
    coordinates; heuristic children follow the fitter-parent ray.
    """

    parent_one = np.array([[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]])
    parent_two = np.array([[10.0, 20.0], [40.0, 50.0], [70.0, 80.0]])
    fitness_one = np.array([1.0, 3.0, 2.0])
    fitness_two = np.array([2.0, 1.0, 2.0])

    arithmetic_one, arithmetic_two = arithmetic_crossover(
        parent_one,
        parent_two,
        default_rng(17),
        fitness_one=fitness_one,
        fitness_two=fitness_two,
    )
    assert_allclose(arithmetic_one + arithmetic_two, parent_one + parent_two)
    for child in (arithmetic_one, arithmetic_two):
        assert np.all(child >= np.minimum(parent_one, parent_two))
        assert np.all(child <= np.maximum(parent_one, parent_two))

    expected_better = np.vstack((parent_two[0], parent_one[1], parent_two[2]))
    expected_worse = np.vstack((parent_one[0], parent_two[1], parent_one[2]))
    heuristic_one, heuristic_two = heuristic_crossover(
        parent_one,
        parent_two,
        default_rng(18),
        fitness_one=fitness_one,
        fitness_two=fitness_two,
    )
    assert_allclose(heuristic_one, expected_better, atol=1e-12)
    ray_direction = expected_better - expected_worse
    ray_ratio = (heuristic_two - expected_better) / ray_direction
    assert_allclose(ray_ratio[:, 0], ray_ratio[:, 1])
    assert np.all((ray_ratio >= 0.0) & (ray_ratio <= 1.0))

    exchange_one, exchange_two = variable_exchange_crossover(
        parent_one,
        parent_two,
        default_rng(19),
        fitness_one=fitness_one,
        fitness_two=fitness_two,
    )
    for child in (exchange_one, exchange_two):
        assert np.all(
            np.isclose(child, parent_one, rtol=0.0, atol=1e-12)
            | np.isclose(child, parent_two, rtol=0.0, atol=1e-12)
        )
    assert_allclose(exchange_one + exchange_two, parent_one + parent_two)


def test_heuristic_crossover_preserves_fitter_parent_and_extrapolates() -> None:
    """Paired matrices retain the fitter copy and extrapolate away from the other parent.

    Regression: Heuristic crossover must retain the fitter parent and reject unpaired input shapes.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The second child extrapolates from the fitter parent away from the less fit parent.
    """
    first, second = heuristic_crossover(
        np.array([[1.0, 2.0]]),
        np.array([[0.0, 0.0]]),
        np.random.default_rng(4),
        fitness_one=np.array([2.0]),
        fitness_two=np.array([1.0]),
    )
    np.testing.assert_allclose(first, [[1.0, 2.0]], atol=1e-12)
    assert np.all(second >= first)
    assert np.all(second <= [[2.0, 4.0]])
    with pytest.raises(ValueError, match="paired matrices"):
        heuristic_crossover(
            np.array([1.0]),
            np.array([0.0]),
            np.random.default_rng(4),
            fitness_one=np.array([2.0]),
            fitness_two=np.array([1.0]),
        )


def test_mutations_and_selection_respect_bounds_and_parent_distinctness() -> None:
    """Mutations remain within bounds. Roulette selection uses distinct parents within each
    pair.

    Regression: Mutation must remain bounded and selection must not pair a parent with itself.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Boundary mutation changes one coordinate to an endpoint; roulette selection draws the
    second parent from remaining indices.
    """

    parents = np.array([[1.0, 12.0], [3.0, 14.0], [5.0, 16.0]])
    lower = np.array([0.0, 10.0])
    upper = np.array([9.0, 20.0])
    uniform = uniform_mutation(parents, lower, upper, default_rng(21))
    assert np.all(uniform >= lower) and np.all(uniform <= upper)
    boundary = boundary_mutation(parents, lower, upper, default_rng(22))
    changed = ~np.isclose(boundary, parents, rtol=0.0, atol=1e-12)
    assert_array_equal(np.sum(changed, axis=1), np.ones(3, dtype=np.int64))
    assert np.all(
        (
            np.isclose(boundary, lower, rtol=0.0, atol=1e-12)
            | np.isclose(boundary, upper, rtol=0.0, atol=1e-12)
        )[changed]
    )

    selection = roulette_wheel_selection(
        np.array([1.0, 2.0, 3.0]),
        default_rng(23),
        number_of_couples=5.9,
    )
    assert selection.shape == (5, 2)
    assert np.all(selection[:, 0] != selection[:, 1])
    assert np.all((selection >= 0) & (selection < 3))
    assert roulette_wheel_selection(
        np.array([1.0]), default_rng(24), number_of_couples=0
    ).shape == (0, 2)


def test_selection_rejects_invalid_fitness_and_couple_counts() -> None:
    """Nonvectors, NaN or infinite values, negatives, zero totals, and bad counts fail.

    Regression: Malformed fitness vectors and couple counts must not reach parent sampling.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Probabilities require real finite nonnegative weights with positive total; distinct
    pairs require at least two available parents.
    """

    invalid_fitness = (
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([1.0, np.nan]),
        np.array([1.0 + 1.0j, 2.0]),
        np.array([1.0, -1.0]),
        np.array([0.0, 0.0]),
    )
    for values in invalid_fitness:
        with pytest.raises(ValueError):
            roulette_wheel_selection(values, default_rng(25))
    with pytest.raises(ValueError):
        roulette_wheel_selection(np.array([1.0]), default_rng(26), number_of_couples=1)
    for count in (-1, np.nan, np.inf, 1.0 + 1.0j):
        with pytest.raises(ValueError):
            roulette_wheel_selection(
                np.array([1.0, 2.0]),
                default_rng(27),
                number_of_couples=count,  # type: ignore[arg-type]
            )


def test_explicit_generators_reproduce_roulette_selection() -> None:
    """Equal independent generators reproduce the same parent draws.

    Regression: Equal independent random generators must reproduce roulette parent pairs.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each random number generator (RNG) owns its state, so no shared random state changes.
    """

    fitness = np.array([1.0, 2.0, 3.0, 4.0])
    first = roulette_wheel_selection(fitness, default_rng(53), number_of_couples=6)
    second = roulette_wheel_selection(fitness, default_rng(53), number_of_couples=6)
    assert_array_equal(first, second)
    assert np.all((first >= 0) & (first < len(fitness)))
    assert np.all(first[:, 0] != first[:, 1])


@pytest.mark.parametrize(
    ("solver", "controls"),
    [
        (differential_evolution, DifferentialEvolutionOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
    ],
    ids=["differential-evolution", "genetic-algorithm"],
)
def test_recorded_initial_rng_state_replays_a_seeded_population_run(
    solver: Callable[..., OptimizationResult],
    controls: type[PopulationOptions],
) -> None:
    """A generator restored from the recorded initial state returns the same design.

    Regression: Recorded initial random state must reproduce the optimization run.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.
    controls : type[PopulationOptions]
        Options-record class for the selected population method.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The result copies the bit-generator state before the first random draw. A new generator
    of the recorded type with that state draws the same numbers, so the replayed run returns
    the same design and objective.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.25) ** 2, axis=1),
        initial_design=np.empty((0, 2)),
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    seeded = solver(problem, options=controls(population_size=8, max_iterations=10, rng=11))
    state = seeded.initial_rng_state
    assert state is not None
    bit_generator = getattr(np.random, state["bit_generator"])()
    bit_generator.state = dict(state)
    replay = solver(
        problem,
        options=controls(population_size=8, max_iterations=10, rng=Generator(bit_generator)),
    )
    assert_array_equal(replay.point, seeded.point)
    assert replay.objective_value == seeded.objective_value
    assert replay.initial_rng_state == state


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e308])
def test_roulette_preserves_weight_ratios_and_distinct_parents(scale: float) -> None:
    """Weights in ratio 2:2:1 give first-parent probability 0.4 and distinct second parents.

    Regression: Extreme weight scales must not change roulette probabilities or parent distinctness.

    Parameters
    ----------
    scale : float
        Positive common multiplier for the finite roulette weights (1, 1, 0.5).
        Cases: ``1e-300``, ``1.0``, ``1e+308``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The weights have ratio 2:2:1, so the first-parent probability for index zero is 0.4.
    """
    pairs = roulette_wheel_selection(
        scale * np.array([1.0, 1.0, 0.5]), np.random.default_rng(42), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert np.all((pairs >= 0) & (pairs <= 2))
    assert np.mean(pairs[:, 0] == 0) == pytest.approx(0.4, abs=0.03)


def test_roulette_large_single_positive_weight_keeps_uniform_other_parent_fallback() -> None:
    """One positive weight selects the first parent and permits distinct zero-weight partners.

    Regression: A single positive roulette weight must still permit distinct zero-weight partners.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    After selecting the sole weighted parent, uniform selection over the remaining two
    indices gives probability one-half each.
    """
    pairs = roulette_wheel_selection(
        np.array([1e308, 0.0, 0.0]), np.random.default_rng(21), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] == 0)
    assert set(pairs[:, 1]) <= {1, 2}
    assert np.mean(pairs[:, 1] == 1) == pytest.approx(0.5, abs=0.03)


def test_default_crossover_preserves_the_fitter_parent() -> None:
    """The optimizer defaults to fitness-aware heuristic crossover.

    Regression: Default crossover must retain fitter-parent values and reuse their evaluations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Heuristic crossover retains the fitter parent. The other child follows the parent-
    difference direction. The fitter-parent copies repeat current rows exactly, so they
    reuse the known values: four initial rows plus the two extrapolated children are
    evaluated.
    """

    result = genetic_algorithm(
        _unit_interval_problem(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=4,
            crossover_rate=1.0,
            mutation_rate=0.0,
            rng=default_rng(31),
        ),
        sampling_function=_fixed_sampler,
        selection_function=_fixed_selection,
        convergence_function=_never_converged,
    )
    iteration = result.history[0]
    assert isinstance(iteration, GeneticIteration)
    if not isinstance(iteration, GeneticIteration):
        pytest.fail("the GA must retain GeneticIteration records")
    assert_allclose(iteration.offspring[[0, 2]], np.array([[0.1], [0.2]]), rtol=1e-12, atol=1e-12)
    assert_array_equal(iteration.crossover_is_offspring, np.ones(4, dtype=np.bool_))
    assert_array_equal(iteration.mutation_is_mutated, np.zeros(4, dtype=np.bool_))
    assert iteration.crossover_factors.shape == (2,)
    assert iteration.mutation_factors.shape == (4,)
    assert iteration.survivor_is_new.shape == (4,)
    assert_array_equal(iteration.evaluation_is_reused, [True, False, True, False])
    assert result.counts.objective == 6


def test_callback_option_mappings_bind_all_four_operator_payloads() -> None:
    """Fitness, selection, crossover, and mutation receive separate keyword arguments.

    Regression: Operator option mappings must not cross-wire payloads or lose parent fitness arrays.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each callback owns its keyword payload; crossover receives the fitness entries of the
    selected parent rows.
    """

    observed: dict[str, float | int | FloatArray] = {}

    def fitness_callback(values: FloatArray, *, exponent: float) -> FloatArray:
        """Record the supplied exponent and compute normalized population fitness.

        Parameters
        ----------
        values : FloatArray
            Numerical values consumed by the callback or supplied by the parametrized case.
        exponent : float
            Fitness exponent supplied through the callback's dedicated options mapping.

        Returns
        -------
        FloatArray
            Numerical result ``normalized_fitness(values, exponent=exponent)``.

        Notes
        -----
        The captured observation dictionary exposes the routed payload independently of the
        optimization result.
        """
        observed["fitness"] = exponent
        return normalized_fitness(values, exponent=exponent)

    def selection_callback(
        fitness: FloatArray,
        _generator: Generator,
        *,
        pairs: int,
    ) -> NDArray[np.int64]:
        """Record the requested pair count and return adjacent parent pairs.

        Parameters
        ----------
        fitness : FloatArray
            One selection weight per population member; the deterministic fixture requires four.
        _generator : Generator
            Required random number generator argument; this deterministic callback does not draw
            from it.
        pairs : int
            Requested number of the fixture's two adjacent parent pairs.

        Returns
        -------
        NDArray[np.int64]
            Numerical result ``np.array([[0, 1], [2, 3]], dtype=np.int64)[:pairs]``.

        Notes
        -----
        The fixture requires four fitness entries; at most the two literal pairs are returned.
        """
        observed["selection"] = pairs
        assert fitness.shape == (4,)
        return np.array([[0, 1], [2, 3]], dtype=np.int64)[:pairs]

    def crossover_callback(
        parent_one: FloatArray,
        parent_two: FloatArray,
        _generator: Generator,
        *,
        fitness_one: FloatArray,
        fitness_two: FloatArray,
        blend: float,
    ) -> tuple[FloatArray, FloatArray]:
        """Record parent fitness and return complementary blends of paired parents.

        Parameters
        ----------
        parent_one : FloatArray
            First sample-major parent matrix, paired row by row with parent_two.
        parent_two : FloatArray
            Second sample-major parent matrix with the same shape as parent_one.
        _generator : Generator
            Required random number generator argument; this deterministic callback does not draw
            from it.
        fitness_one : FloatArray
            First-parent fitness vector copied into the captured observation dictionary.
        fitness_two : FloatArray
            Second-parent fitness vector copied into the captured observation dictionary.
        blend : float
            Interpolation weight applied to the first parent of each complementary child pair.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(blend * parent_one + (1.0 - blend) * parent_two, blend *
            parent_two + (1.0 - blend) * parent_one)``.

        Notes
        -----
        Complementary weights preserve each parent-pair sum and expose the routed blend factor.
        """
        observed["crossover"] = blend
        observed["fitness_one"] = fitness_one.copy()
        observed["fitness_two"] = fitness_two.copy()
        return (
            blend * parent_one + (1.0 - blend) * parent_two,
            blend * parent_two + (1.0 - blend) * parent_one,
        )

    def mutation_callback(
        parents: FloatArray,
        _lower: FloatArray,
        _upper: FloatArray,
        _generator: Generator,
        *,
        replacement: float,
    ) -> FloatArray:
        """Record the replacement payload and fill every parent coordinate with that value.

        Parameters
        ----------
        parents : FloatArray
            Sample-major parent designs whose shape defines the mutation output.
        _lower : FloatArray
            Required lower design bounds; this controlled replacement callback does not use
            them.
        _upper : FloatArray
            Required upper design bounds; this controlled replacement callback does not use
            them.
        _generator : Generator
            Required random number generator argument; this deterministic callback does not draw
            from it.
        replacement : float
            Finite coordinate value used for every mutated parent entry.

        Returns
        -------
        FloatArray
            Numerical result ``np.full_like(parents, replacement)``.

        Notes
        -----
        The returned array keeps the parent shape; this controlled mutation does not draw random
        values.
        """
        observed["mutation"] = replacement
        return np.full_like(parents, replacement)

    result = genetic_algorithm(
        _unit_interval_problem(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=4,
            crossover_rate=1.0,
            mutation_rate=1.0,
            rng=default_rng(32),
        ),
        fitness_function=fitness_callback,
        fitness_options={"exponent": 2.0},
        selection_function=selection_callback,
        selection_options={"pairs": 2},
        crossover_function=crossover_callback,
        crossover_options={"blend": 0.25},
        mutation_function=mutation_callback,
        mutation_options={"replacement": 0.4},
        sampling_function=_fixed_sampler,
        convergence_function=_never_converged,
    )
    assert observed["fitness"] == pytest.approx(2.0, abs=1e-12)
    assert observed["selection"] == 2
    assert observed["crossover"] == pytest.approx(0.25, abs=1e-12)
    assert observed["mutation"] == pytest.approx(0.4, abs=1e-12)
    expected_fitness = normalized_fitness(result.initial_population_objectives, exponent=2.0)
    assert_allclose(observed["fitness_one"], expected_fitness[[0, 2]], atol=1e-12)
    assert_allclose(observed["fitness_two"], expected_fitness[[1, 3]], atol=1e-12)
    assert_allclose(result.history[0].mutated, np.full((4, 1), 0.4), rtol=1e-12, atol=1e-12)


def test_custom_crossover_with_the_documented_signature_sets_offspring() -> None:
    """A crossover callback that ignores parent fitness still accepts the fitness keywords.

    Regression: Custom crossover callbacks must receive fitness keywords and supply the recorded
    offspring.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The two constant child arrays determine the four recorded offspring regardless of parent
    values.
    """

    observed = False

    def constant_crossover(
        parent_one: FloatArray,
        parent_two: FloatArray,
        _generator: Generator,
        *,
        fitness_one: FloatArray,
        fitness_two: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Return constant child populations and record that the crossover callback ran.

        Parameters
        ----------
        parent_one : FloatArray
            First sample-major parent matrix, paired row by row with parent_two.
        parent_two : FloatArray
            Second sample-major parent matrix with the same shape as parent_one.
        _generator : Generator
            Required random number generator argument; this deterministic callback does not draw
            from it.
        fitness_one : FloatArray
            Fitness entries paired with the first parent matrix; accepted even when unused.
        fitness_two : FloatArray
            Fitness entries paired with the second parent matrix; accepted even when unused.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(np.full_like(parent_one, 0.3), np.full_like(parent_two, 0.4))``.

        Notes
        -----
        The first and second child arrays contain 0.3 and 0.4 and preserve their respective
        parent shapes.
        """
        nonlocal observed
        observed = True
        return np.full_like(parent_one, 0.3), np.full_like(parent_two, 0.4)

    result = genetic_algorithm(
        _unit_interval_problem(),
        options=GeneticAlgorithmOptions(
            max_iterations=1,
            population_size=4,
            crossover_rate=1.0,
            mutation_rate=0.0,
            rng=default_rng(33),
        ),
        selection_function=_fixed_selection,
        crossover_function=constant_crossover,
        sampling_function=_fixed_sampler,
        convergence_function=_never_converged,
    )
    assert observed
    assert_allclose(np.sort(result.history[0].offspring[:, 0]), [0.3, 0.3, 0.4, 0.4], atol=1e-12)


def test_callback_option_payloads_require_string_keyed_mappings() -> None:
    """Reject invalid callback argument containers before starting optimization.

    Regression: Invalid callback option containers must fail before optimization.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Keyword arguments require mappings with string keys.
    """

    with pytest.raises(TypeError):
        genetic_algorithm(_unit_interval_problem(), fitness_options=42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        genetic_algorithm(
            _unit_interval_problem(),
            selection_options={1: "invalid"},  # type: ignore[dict-item]
        )


def test_zero_variation_rates_skip_empty_objective_evaluations() -> None:
    """An unchanged population is not sent through the objective again.

    Regression: Zero variation rates must not trigger empty or redundant objective evaluations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without crossover or mutation, stored population objective values remain valid.
    """

    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count nonempty callback batches and return the first coordinate squared.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points[:, 0] ** 2``.

        Notes
        -----
        Empty batches raise because unchanged populations require no additional objective work.
        """
        if points.shape[0] == 0:
            raise AssertionError("the objective must not receive empty batches")
        calls.append(points.shape[0])
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([[0.5]]),
        np.array([0.0]),
        np.array([1.0]),
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            max_iterations=2,
            population_size=4,
            crossover_rate=0.0,
            mutation_rate=0.0,
            rng=default_rng(34),
        ),
        sampling_function=_fixed_sampler,
        convergence_function=_never_converged,
    )
    assert calls
    assert all(count > 0 for count in calls)
    assert sum(calls) == 4
    assert result.counts.objective == sum(calls)
    for iteration in result.history:
        assert_array_equal(iteration.crossover_is_offspring, np.zeros(4, dtype=np.bool_))
        assert_array_equal(iteration.mutation_is_mutated, np.zeros(4, dtype=np.bool_))
        assert_allclose(iteration.population, result.initial_population, atol=1e-12)


def test_genetic_algorithm_accepts_large_injected_fitness_weights() -> None:
    """An injected fitness conversion can supply valid weights outside the default unit range.

    Regression: Injected finite fitness weights above one must remain valid selection weights.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Roulette probabilities depend on relative nonnegative weights, so a finite common
    magnitude need not lie in [0, 1].
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [[0.0], [0.25], [0.5], [1.0]], [0.0], [1.0]
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            population_size=4, max_iterations=1, rng=np.random.default_rng(10)
        ),
        fitness_function=lambda values: np.full(values.shape, 1e308),
    )
    assert np.all(np.isfinite(result.final_population))
    assert np.all(problem.bounds.contains(result.final_population))
    assert np.isfinite(result.objective_value)


@pytest.mark.parametrize(
    "selection",
    [
        np.array([[0.5, 1]]),
        np.array([[-1, 1]]),
        np.array([[0, 4]]),
        np.array([[0, np.nan]]),
        np.array([0, 1]),
        np.array([[0, 1, 2]]),
    ],
)
def test_genetic_selection_rejects_invalid_parent_pairs(
    selection: FloatArray | NDArray[np.int64],
) -> None:
    """Reject parent indices that require truncation, wrapping, or implicit repetition.

    Regression: Invalid parent indices must not be truncated, wrapped, or broadcast.

    Parameters
    ----------
    selection : FloatArray | NDArray[np.int64]
        Intentionally malformed index array supplied to the parent-selection boundary.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Parent pairs require a two-column integer index matrix within the current population
    range.
    """
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    with pytest.raises(ValueError, match="selection_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=1),
            selection_function=lambda fitness, generator: selection,
        )


@pytest.mark.parametrize("kind", ["fitness", "crossover", "mutation"])
def test_genetic_variation_rejects_singleton_broadcast(kind: str) -> None:
    """Each requested parent or mutation row must have its own finite output.

    Regression: Singleton operator outputs must not broadcast across requested population rows.

    Parameters
    ----------
    kind : str
        Extension callback whose output contract the parametrized case exercises. Cases:
        ``'fitness'``, ``'crossover'``, ``'mutation'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each fitness, crossover, or mutation output must describe every requested member
    explicitly.
    """
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    kwargs = {"selection_function": lambda fitness, generator: np.array([[0, 1], [2, 3]])}
    if kind == "fitness":
        kwargs["fitness_function"] = lambda values: np.ones(1)
    elif kind == "crossover":
        kwargs["crossover_function"] = lambda first, second, generator, **fitness: (
            np.ones((1, 1)),
            np.ones((1, 1)),
        )
    else:
        kwargs["mutation_function"] = lambda parents, lower, upper, generator: np.ones((1, 1))
    with pytest.raises(ValueError, match=f"{kind}_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=1, mutation_rate=1.0),
            **kwargs,
        )


def test_empty_genetic_extension_batches_preserve_population() -> None:
    """Empty parent selection and mutation batches preserve the population.

    Regression: Empty extension batches must preserve the existing population.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    No selected parents and no mutations create no candidate that can replace a current
    member.
    """
    initial = np.array([[0.0], [0.5], [1.0], [1.5]])
    result = genetic_algorithm(
        replace(_bounded_problem(), initial_design=initial),
        options=GeneticAlgorithmOptions(population_size=4, max_iterations=1, mutation_rate=0.0),
        selection_function=lambda fitness, generator: np.empty((0, 2)),
        mutation_function=lambda parents, lower, upper, generator: np.empty((0, 1)),
    )
    np.testing.assert_allclose(result.final_population, [[0.0], [0.5], [1.0], [1.5]], atol=1e-12)
    assert np.all(result.problem.bounds.contains(result.final_population))


@pytest.mark.parametrize("kind", ["crossover", "mutation"])
@pytest.mark.parametrize("invalid_kind", ["wrong_width", "extra_rows", "nonfinite"])
def test_genetic_extensions_reject_wrong_width_extra_rows_and_nonfinite_values(
    kind: str,
    invalid_kind: str,
) -> None:
    """Exact requested output shape and finite values are mandatory for variation.

    Regression: Wrong-width, extra-row, or nonfinite variation output must fail before replacement.

    Parameters
    ----------
    kind : str
        Extension callback whose output contract the parametrized case exercises. Cases:
        ``'crossover'``, ``'mutation'``.
    invalid_kind : str
        Malformed-output category: wrong width, extra rows, or nonfinite values. Cases:
        ``'wrong_width'``, ``'extra_rows'``, ``'nonfinite'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Variation must return exactly the requested sample-major shape with finite coordinates.
    """
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    rows = 2 if kind == "crossover" else 4
    invalid = np.ones((rows, 2)) if invalid_kind == "wrong_width" else np.ones((rows + 1, 1))
    if invalid_kind == "nonfinite":
        invalid = np.full((rows, 1), np.nan)
    kwargs = {"selection_function": lambda fitness, generator: np.array([[0, 1], [2, 3]])}
    if kind == "crossover":
        kwargs["crossover_function"] = lambda first, second, generator, **fitness: (
            invalid,
            invalid,
        )
        rate = 0.0
    else:
        kwargs["mutation_function"] = lambda parents, lower, upper, generator: invalid
        rate = 1.0
    with pytest.raises(ValueError, match=f"{kind}_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(
                population_size=4, max_iterations=1, mutation_rate=rate
            ),
            **kwargs,
        )


def test_population_infeasibility_diagnostic_reports_the_termination_cause() -> None:
    """Failed final feasibility is reported separately from generation completion.

    Regression: Final infeasibility must remain distinct from generation convergence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    An always-positive constraint violates every candidate even when a supplied convergence
    callback returns true. Under ``"scalar-merit"`` every selection excess is zero, so the
    callback stops the run, and the final check then finds the returned design infeasible.
    """
    result = genetic_algorithm(
        _bounded_problem(
            constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0]))
        ),
        options=GeneticAlgorithmOptions(
            population_size=4,
            max_iterations=1,
            rng=np.random.default_rng(2),
            constraint_selection="scalar-merit",
        ),
        convergence_function=lambda *args: True,
    )
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success
    assert "constraint" in result.message.casefold()


def test_genetic_survivor_updates_keep_bounded_populations_and_paired_objectives() -> None:
    """Two generations exercise survivor replacement and preserve consistent population
    history.

    Regression: Genetic survivor replacement must not detach objective values from their designs.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Returned populations stay within bounds and retain the quadratic objective for each
    design.
    """

    result = genetic_algorithm(
        _shifted_bowl(),
        options=GeneticAlgorithmOptions(
            max_iterations=2,
            population_size=6,
            rng=default_rng(10),
        ),
    )
    assert result.n_iterations == 2
    assert result.final_population.shape == (6, 2)
    assert np.all(result.problem.bounds.contains(result.final_population))
    iteration = result.history[0]
    assert isinstance(iteration, GeneticIteration)
    if isinstance(iteration, GeneticIteration):
        assert np.issubdtype(iteration.parent_indices.dtype, np.integer)
        assert np.issubdtype(iteration.population_age.dtype, np.integer)
    assert_allclose(
        result.final_population_objectives,
        np.sum((result.final_population - [0.25, -0.5]) ** 2, axis=1),
        atol=1e-10,
    )
    for record in result.history:
        assert_allclose(
            record.population_objectives,
            np.sum((record.population - [0.25, -0.5]) ** 2, axis=1),
            atol=1e-10,
        )
    assert np.all(np.diff(result.objective_history) <= 1e-10)
    assert result.objective_value == pytest.approx(
        float(np.sum((result.point - [0.25, -0.5]) ** 2)), abs=5e-11
    )


def test_population_history_retains_bounded_designs_and_paired_objectives() -> None:
    """Keep population history with the quadratic objective attached to each design.

    Regression: Differential and swarm histories must keep bounded designs paired with their
    objective values.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sum of squared distances to the target supplies an independent analytic reference.
    """

    results = (
        differential_evolution(
            _shifted_bowl(),
            options=DifferentialEvolutionOptions(
                max_iterations=2, population_size=5, rng=default_rng(20)
            ),
        ),
        particle_swarm(
            _shifted_bowl(),
            options=ParticleSwarmOptions(max_iterations=2, population_size=5, rng=default_rng(30)),
        ),
    )
    for result in results:
        assert result.history
        for record in result.history:
            assert np.all(result.problem.bounds.contains(record.population))
            assert_allclose(
                record.population_objectives,
                np.sum((record.population - [0.25, -0.5]) ** 2, axis=1),
                rtol=1e-10,
                atol=1e-10,
            )
        assert_allclose(result.history[-1].population, result.final_population, atol=1e-10)


def test_population_families_improve_or_retain_initial_best() -> None:
    """differential evolution (DE) and particle swarm optimization (PSO) remain bounded and
    preserve monotone best-so-far behavior.

    Regression: Population replacement must not lose the best-so-far objective or paired final
    values.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    An incumbent stores the best observed merit even when other population members move.
    """

    de_result = differential_evolution(
        _shifted_bowl(),
        options=DifferentialEvolutionOptions(
            max_iterations=4,
            population_size=7,
            rng=default_rng(20),
        ),
    )
    swarm_result = particle_swarm(
        _shifted_bowl(),
        options=ParticleSwarmOptions(
            max_iterations=4,
            population_size=7,
            rng=default_rng(30),
        ),
    )
    for result in (de_result, swarm_result):
        assert result.objective_value <= result.initial_objective_value
        assert np.all(result.problem.bounds.contains(result.final_population))
        assert result.n_iterations == 4
        assert np.all(np.diff(result.objective_history) <= 1e-10)
        assert_allclose(
            result.final_population_objectives,
            np.sum((result.final_population - [0.25, -0.5]) ** 2, axis=1),
            atol=1e-10,
        )
        assert result.objective_value == pytest.approx(
            float(np.sum((result.point - [0.25, -0.5]) ** 2)), abs=5e-11
        )
    de_iteration = de_result.history[0]
    swarm_iteration = swarm_result.history[0]
    assert isinstance(de_iteration, DifferentialEvolutionIteration)
    assert isinstance(swarm_iteration, ParticleSwarmIteration)
    if isinstance(de_iteration, DifferentialEvolutionIteration):
        assert np.issubdtype(de_iteration.donor_indices.dtype, np.integer)
        assert de_iteration.accepted.dtype == np.bool_
    if isinstance(swarm_iteration, ParticleSwarmIteration):
        assert swarm_iteration.improved.dtype == np.bool_


@pytest.mark.parametrize(
    ("solver", "controls"),
    [
        (differential_evolution, DifferentialEvolutionOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
        (particle_swarm, ParticleSwarmOptions),
    ],
    ids=["differential_evolution", "genetic_algorithm", "particle_swarm"],
)
def test_population_methods_reach_the_sphere_minimum(
    solver: Callable[..., OptimizationResult], controls: type[PopulationOptions]
) -> None:
    """A seeded search finds the minimum (0.25, -0.5) of the shifted sphere on [-2, 2]**2.

    Regression: Seeded population methods must approach the sphere minimum from generated starts.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.
    controls : type[PopulationOptions]
        Options-record class for the selected population method.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The start population is random, so the analytic minimum is not a supplied row. The
    tolerance is generous: a population search approaches the minimum only stochastically.
    """
    center = np.array([0.25, -0.5])
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - center) ** 2, axis=1),
        np.empty((0, 2)),
        np.array([-2.0, -2.0]),
        np.array([2.0, 2.0]),
    )
    options = controls(population_size=20, max_iterations=200, rng=default_rng(1))
    result = solver(problem, options=options)
    assert_allclose(result.point, center, atol=5e-2)
    assert result.objective_value < 2.5e-3


@pytest.mark.parametrize("logged", [False, True])
def test_genetic_algorithm_keeps_declared_integer_coordinates(logged: bool) -> None:
    """Initial, random, crossover, and mutation candidates stay integral on both routes.

    Regression: Logging must not drop integer-variable declarations during population evaluation.

    Parameters
    ----------
    logged : bool
        Run through solve with evaluation logging when true; otherwise call the method
        directly. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The logged route evaluates a copy of the problem, which must keep the integer
    declaration.
    """
    observed: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Retain every evaluated candidate before computing its analytic loss.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``(points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2``.

        Notes
        -----
        Finite two-coordinate rows minimize at (2, 0). Retaining copies exposes every evaluated
        integer coordinate without aliasing later updates.
        """
        observed.append(points.copy())
        return (points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([0.2, 0.1]),
        np.array([0.0, -1.0]),
        np.array([4.0, 1.0]),
        integer_variables=np.array([0]),
    )
    if logged:
        result = solve(
            problem,
            "genetic-algorithm",
            log_evaluations=True,
            options=GeneticAlgorithmOptions(
                max_iterations=1, population_size=4, rng=default_rng(45)
            ),
        )
        assert isinstance(result.objective_log, ObjectiveLog)
        logged_samples = result.objective_log.samples[:, 0]
        assert_allclose(logged_samples, np.rint(logged_samples), rtol=0.0, atol=1e-12)
    else:
        result = genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(
                max_iterations=2, population_size=6, rng=default_rng(14)
            ),
        )
    assert observed
    populations = [*observed, result.initial_population, result.final_population]
    for record in result.history:
        populations.extend((record.population, record.offspring, record.mutated))
    for population in populations:
        assert_allclose(population[:, 0], np.rint(population[:, 0]), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "solver,controls",
    [
        (genetic_algorithm, GeneticAlgorithmOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (particle_swarm, ParticleSwarmOptions),
    ],
)
@pytest.mark.parametrize("seed_count", [0, 1, 4])
def test_population_sampler_fills_only_missing_rows_and_preserves_seeds(
    solver: Callable[..., OptimizationResult],
    controls: type[LocalOptions | PopulationOptions | SamplingOptions],
    seed_count: int,
) -> None:
    """Custom generated rows supplement empty, partial, and complete starts.

    Regression: Custom sampling must request only missing rows and retain every supplied seed.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Optimization callable supplied by the case, or a controlled solver callback.
    controls : type[LocalOptions | PopulationOptions | SamplingOptions]
        Options-record class for the selected population method.
    seed_count : int
        Number of retained seed rows, selected from zero, one, and four. Cases: ``0``,
        ``1``, ``4``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A complete seed population needs no sampler; partial starts need exactly population_size
    minus seed_count new rows.
    """
    initial = np.array([[0.0], [0.25], [0.5], [0.75]])[:seed_count].copy()
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, initial, Bounds([0.0], [4.0]))
    requested = []

    def sampler(
        problem: OptimizationProblem,
        count: int,
        generator: Generator,
        options: Mapping[str, object],
    ) -> FloatArray:
        """Supply the requested missing population at an inferior feasible point.

        Parameters
        ----------
        problem : OptimizationProblem
            Problem supplied by the optimizer; this fixed sampler does not inspect it.
        count : int
            Requested number of sample or velocity rows to return.
        generator : Generator
            Random number generator supplied by the optimizer; unused by this sampler.
        options : Mapping[str, object]
            Sampling options mapping supplied by the optimizer; unused by this sampler.

        Returns
        -------
        FloatArray
            Numerical result ``np.full((count, 1), 3.0)``.

        Notes
        -----
        Each missing scalar member is the feasible point three with objective nine, worse than
        every supplied seed.
        """
        requested.append(count)
        return np.full((count, 1), 3.0)

    result = solver(
        problem, options=controls(max_iterations=0, population_size=4), sampling_function=sampler
    )
    assert requested == ([] if seed_count == 4 else [4 - seed_count])
    assert result.objective_value == pytest.approx(0.0 if seed_count else 9.0, abs=1e-9)
    assert np.all(problem.bounds.contains(result.initial_population))
    np.testing.assert_allclose(
        np.sort(result.initial_population[:, 0]),
        np.sort(np.concatenate((initial[:, 0], np.full(4 - seed_count, 3.0)))),
        atol=1e-12,
        rtol=0.0,
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.converged


def test_population_sampler_and_convergence_callbacks_receive_payloads() -> None:
    """differential evolution (DE) exposes fixed sampling and convergence extension points.

    Regression: Sampling and convergence callbacks must receive their own configured payloads.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The fixed sampler fills missing seeds; the convergence callback stops after its first
    observed generation.
    """

    sample_payloads = []
    convergence_payloads = []

    def sampler(
        problem: OptimizationProblem,
        size: int,
        _generator: Generator,
        payload: Mapping[str, str],
    ) -> FloatArray:
        """Record the sampling payload and return equally spaced bounded scalar designs.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar problem whose lower and upper bounds define the sampling grid.
        size : int
            Nonnegative number of equally spaced scalar design rows to return.
        _generator : Generator
            Required random number generator argument; this deterministic callback does not draw
            from it.
        payload : Mapping[str, str]
            Sampling options mapping retained in the local observation log.

        Returns
        -------
        FloatArray
            Numerical result ``values.reshape(-1, 1)``.

        Notes
        -----
        The fixed grid spans the supplied bounds and supplies only missing population members.
        """
        sample_payloads.append(payload)
        values = np.linspace(problem.bounds.lower[0], problem.bounds.upper[0], size)
        return values.reshape(-1, 1)

    def convergence(state: PopulationState, *, limit: int) -> bool:
        """Record the generation and configured limit, then request convergence.

        Parameters
        ----------
        state : PopulationState
            Read-only current and previous population evidence supplied after one completed
            generation.
        limit : int
            Configured convergence payload retained in the observation log; it does not
            control this callback's constant true result.

        Returns
        -------
        bool
            True, requesting convergence after recording the current generation and payload.

        Notes
        -----
        The constant true result makes payload delivery observable after the first completed
        generation.
        """
        convergence_payloads.append((state.iteration, limit))
        return True

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.array([0.5]),
        np.array([-1.0]),
        np.array([1.0]),
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            max_iterations=3,
            population_size=4,
            rng=default_rng(7),
        ),
        sampling_function=sampler,
        sampling_options={"phase": "initial"},
        convergence_function=convergence,
        convergence_options={"limit": 1},
    )
    assert result.n_iterations == 1
    assert sample_payloads
    assert all(payload == {"phase": "initial"} for payload in sample_payloads)
    assert convergence_payloads
    assert all(iteration == 1 and limit == 1 for iteration, limit in convergence_payloads)
    assert_allclose(np.sort(result.initial_population[:, 0]), [-1.0, 0.0, 0.5, 1.0], atol=1e-12)


def test_custom_convergence_criterion_reads_population_state_and_stops_the_run() -> None:
    """A criterion receives read-only generation state and its true result stops the run.

    Regression: Convergence callbacks must receive aligned read-only generation state and stop on
    their requested generation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each state pairs current and previous populations, objectives, and incumbent evidence.
    """

    states: list[PopulationState] = []

    def stop_at_second_generation(state: PopulationState) -> bool:
        """Retain each observed population state and stop at generation two.

        Parameters
        ----------
        state : PopulationState
            Read-only current and previous population evidence supplied after one completed
            generation.

        Returns
        -------
        bool
            True only at generation two; the captured state list also gains the supplied state.

        Notes
        -----
        The captured states expose aligned current and previous generation evidence without
        mutating the optimizer.
        """
        states.append(state)
        return state.iteration == 2

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        np.empty((0, 1)),
        np.array([-1.0]),
        np.array([1.0]),
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            max_iterations=10, population_size=4, rng=default_rng(11)
        ),
        convergence_function=stop_at_second_generation,
    )
    assert result.n_iterations == 2
    assert result.success
    assert [state.iteration for state in states] == [1, 2]
    first, second = states
    assert_allclose(second.population, result.final_population, atol=1e-12)
    assert_allclose(
        second.objective_value_population, result.final_population_objectives, atol=1e-12
    )
    assert_allclose(second.population_previous, first.population, atol=1e-12)
    assert_allclose(
        second.objective_value_population_previous,
        first.objective_value_population,
        atol=1e-12,
    )
    assert_allclose(second.optimum_candidate, result.point, atol=1e-12)
    assert second.optimum_objective_value == pytest.approx(result.objective_value, abs=1e-12)
    assert_allclose(second.optimum_candidate_previous, first.optimum_candidate, atol=1e-12)
    assert second.optimum_objective_value_previous == pytest.approx(
        first.optimum_objective_value, abs=1e-12
    )
    # The best scalar is the minimum of the current population scalars.
    assert second.optimum_objective_value == pytest.approx(
        float(np.min(second.objective_value_population)), abs=1e-12
    )
    assert not second.population.flags.writeable


def test_population_convergence_distinguishes_stable_and_varying_objectives() -> None:
    """Population and optimum convergence predicates reject a materially varying state.

    Regression: Convergence predicates must distinguish small objective changes from material
    variation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The objective-range predicate measures spread; the best-change predicate compares
    successive incumbent values.
    """

    state = PopulationState(
        iteration=2,
        optimum_candidate=np.array([0.0]),
        optimum_candidate_previous=np.array([1.0]),
        optimum_objective_value=1.0,
        optimum_objective_value_previous=1.0 + 1e-7,
        population=np.array([[0.0], [1.0]]),
        population_previous=np.array([[0.1], [0.9]]),
        objective_value_population=np.array([1.0, 1.0 + 1e-7]),
        objective_value_population_previous=np.array([1.2, 1.3]),
    )
    assert population_objective_range(state)
    assert best_objective_change(state)
    varying = replace(
        state,
        optimum_objective_value_previous=2.0,
        objective_value_population=np.array([1.0, 2.0]),
    )
    assert not population_objective_range(varying)
    assert not best_objective_change(varying)


_REALMAX = float(np.finfo(np.float64).max)


def _one_member_state(previous_best: float | None, current_best: float) -> PopulationState:
    """Build the generation state of a one-member population.

    Parameters
    ----------
    previous_best : float | None
        Best objective of the previous generation, or None when no previous best exists.
    current_best : float
        Best objective of the current generation.

    Returns
    -------
    PopulationState
        State whose previous fields are None when ``previous_best`` is None.
    """
    has_previous = previous_best is not None
    return PopulationState(
        iteration=1,
        optimum_candidate=np.array([0.0]),
        optimum_candidate_previous=np.array([1.0]) if has_previous else None,
        optimum_objective_value=current_best,
        optimum_objective_value_previous=previous_best,
        population=np.array([[0.0]]),
        population_previous=np.array([[1.0]]) if has_previous else None,
        objective_value_population=np.array([current_best]),
        objective_value_population_previous=(
            np.array([previous_best]) if previous_best is not None else None
        ),
    )


@pytest.mark.parametrize(
    ("previous_best", "current_best", "tolerance", "relative_tolerance", "expected"),
    [
        (None, 1.0, 1e-6, 2.0, False),
        (1.0, 1.0 + 5e-7, 1e-6, 0.0, True),
        (100.0, 99.95, 1e-6, 0.0, False),
        (100.0, 99.95, 0.0, 1e-3, True),
        (100.0, 99.0, 0.0, 1e-3, False),
        (-_REALMAX, _REALMAX, 0.0, 2.0, True),
        (-_REALMAX, _REALMAX, 0.0, 1.1, False),
    ],
)
def test_best_objective_change_applies_a_relative_tolerance(
    previous_best: float | None,
    current_best: float,
    tolerance: float,
    relative_tolerance: float,
    expected: bool,
) -> None:
    """The best-objective criterion adds the relative allowance and validates it first.

    Parameters
    ----------
    previous_best : float | None
        Previous best objective; None means that no previous best exists.
    current_best : float
        Current best objective.
    tolerance, relative_tolerance : float
        Absolute and relative tolerances of the case.
    expected : bool
        Decision of ``|f - f_prev| <= tolerance + relative_tolerance * max(|f|, |f_prev|)``,
        False without a previous best.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The change ``0.05`` of ``100`` and ``99.95`` exceeds the absolute ``1e-6`` but lies within
    ``1e-3 * 100 = 0.1``. Opposite best objectives at the float64 limit have the scaled change
    ``2``, which passes a relative tolerance of two and fails ``1.1``. Each invalid relative
    tolerance raises also without a previous best, so it fails in the first generation.

    Regression: the relative term is ignored, an invalid tolerance passes silently, or the
    default stops being absolute.
    """
    state = _one_member_state(previous_best, current_best)
    decision = best_objective_change(
        state, tolerance=tolerance, relative_tolerance=relative_tolerance
    )
    assert decision is expected
    if relative_tolerance == 0.0:
        assert best_objective_change(state, tolerance=tolerance) is expected
    for invalid in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="relative_tolerance must be finite and nonnegative"):
            best_objective_change(state, tolerance=tolerance, relative_tolerance=invalid)


def test_de_zero_crossover_varies_one_forced_coordinate_and_reproduces_trace() -> None:
    """Crossover constant zero still takes the forced coordinate of each trial from its donor.

    Regression: Zero differential crossover must still use one donor coordinate and exclude the
    target from donors.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    DE/rand/1/bin forces one donor coordinate per trial, so a trial differs from its target
    in at most that coordinate. The donor rows of a target exclude the target. Only trials
    that differ from their target are evaluated, and an explicit generator reproduces the
    run.
    """

    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Count evaluated rows and return each design's squared Euclidean norm.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.sum(points ** 2, axis=1)``.

        Notes
        -----
        The captured batch sizes independently measure objective work, including only changed
        trial rows.
        """
        calls.append(points.shape[0])
        return np.sum(points**2, axis=1)

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([0.0, 0.0]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
    )
    options = DifferentialEvolutionOptions(
        max_iterations=1, population_size=4, crossover_probability=0.0, rng=31
    )
    first = differential_evolution(problem, options=options)
    record = first.history[0]
    assert isinstance(record, DifferentialEvolutionIteration)
    mask = np.asarray(record.recombination_mask)
    assert mask.shape == (4, 2)
    assert_array_equal(mask.sum(axis=1), np.ones(4))
    assert np.all(mask[np.arange(4), record.forced_coordinates])
    changed = np.asarray(record.trial_vectors) != np.asarray(record.starting_population)
    assert np.all(~changed | mask)
    for row, donors in enumerate(np.asarray(record.donor_indices)):
        assert row not in donors
        assert len(set(donors)) == 3
    assert all(count > 0 for count in calls)
    assert sum(calls) == 4 + int(np.count_nonzero(np.any(changed, axis=1)))
    assert first.counts.objective == sum(calls)
    second = differential_evolution(problem, options=options)
    assert_allclose(first.final_population, second.final_population)


def test_particle_swarm_velocity_shapes_are_fractions_of_the_design_width() -> None:
    """Scalar, vector, and two-row velocity fractions limit displacements in design units.

    Regression: Swarm velocity fractions must convert to design units and reject invalid limits.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The design width is four, so a fraction r limits each displacement to 4 * r. Clipping at
    a bound only shortens a displacement toward zero. Negative symmetric fractions are
    rejected.
    """

    width = 4.0
    for value in (
        0.2,
        np.array([0.2, 0.3]),
        np.array([[-0.1, -0.2], [0.3, 0.4]]),
    ):
        options = ParticleSwarmOptions(
            max_iterations=1,
            population_size=4,
            velocity_bounds=value,
            rng=default_rng(41),
        )
        problem = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([[0.8, 0.7], [0.5, 0.4], [-0.5, -0.4], [-0.8, -0.7]]),
            np.full(2, -2.0),
            np.full(2, 2.0),
        )
        result = particle_swarm(problem, options=options)
        fractions = np.asarray(value)
        lower = width * (-fractions if fractions.ndim < 2 else fractions[0])
        upper = width * (fractions if fractions.ndim < 2 else fractions[1])
        for record in result.history:
            assert np.all(record.velocities >= lower - 1e-12)
            assert np.all(record.velocities <= upper + 1e-12)
    with pytest.raises(ValueError):
        ParticleSwarmOptions(velocity_bounds=np.array([[1.0, 0.0], [0.0, -1.0]]))
    with pytest.raises(ValueError):
        ParticleSwarmOptions(velocity_bounds=-0.1)
    with pytest.raises(ValueError, match="cognitive"):
        ParticleSwarmOptions(cognitive=-1.0)


def test_particle_swarm_bound_absorbs_only_the_crossed_coordinate() -> None:
    """A particle pushed out of the box stops at the bound in that coordinate only.

    Regression: Crossing one swarm bound must not erase velocity in another coordinate.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With inertia one and no attraction, the velocity keeps its initial value. The fraction
    limits make the first velocity coordinate point out of the lower bound and the second
    point inward. The lower bound absorbs the first coordinate (zero displacement), while
    the second coordinate keeps moving by its velocity in every update.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 1], np.array([[-2.0, 0.0]]), np.full(2, -2.0), np.full(2, 2.0)
    )
    result = particle_swarm(
        problem,
        options=ParticleSwarmOptions(
            population_size=1,
            max_iterations=2,
            inertia=1.0,
            cognitive=0.0,
            social=0.0,
            velocity_bounds=np.array([[-0.5, 0.1], [-0.4, 0.2]]),
            rng=3,
        ),
        convergence_function=_never_converged,
    )
    first, second = result.history
    assert first.velocities[0, 0] == 0.0
    assert second.velocities[0, 0] == 0.0
    assert 0.4 <= first.velocities[0, 1] <= 0.8
    assert second.velocities[0, 1] == pytest.approx(first.velocities[0, 1], abs=1e-12)
    assert second.population[0, 0] == -2.0


def test_particle_swarm_velocity_sampler_sets_the_initial_velocities() -> None:
    """A custom velocity sampler replaces the uniform initial draw of the velocities.

    Regression: Custom velocity sampling must receive design-unit limits and reject out-of-box
    velocities.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The ``velocity_sampling_function`` option supplies the sampler. The sampler returns zero
    velocities. With inertia one and no attraction, the velocity keeps its initial value, so
    no particle moves in the first update. The sampler receives the velocity box ``[lower;
    upper]`` in design units (the width 4 times the fraction 0.2), the particle count, and
    its options. A sampled velocity outside the limits raises ValueError.
    """
    received: list[tuple[FloatArray, int, Mapping[str, object]]] = []

    def zero_velocities(
        box: FloatArray, count: int, rng: Generator, options: Mapping[str, object]
    ) -> FloatArray:
        """Record the request and return zero initial velocities.

        Parameters
        ----------
        box : FloatArray
            Two-row lower and upper velocity limits expressed in physical design units.
        count : int
            Requested number of sample or velocity rows to return.
        rng : Generator
            NumPy random number generator supplied by the optimizer; the controlled callback
            does not draw from it.
        options : Mapping[str, object]
            Velocity-sampling payload copied into the captured request log.

        Returns
        -------
        FloatArray
            Numerical result ``np.zeros((count, box.shape[1]))``.

        Notes
        -----
        Zero lies inside the supplied symmetric velocity box. With unit inertia and no
        attraction, these initial velocities imply no first movement.
        """
        received.append((box.copy(), count, dict(options)))
        return np.zeros((count, box.shape[1]))

    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.array([[0.8, 0.7], [0.5, 0.4], [-0.5, -0.4]]),
        np.full(2, -2.0),
        np.full(2, 2.0),
    )
    options = ParticleSwarmOptions(
        population_size=3, max_iterations=1, inertia=1.0, cognitive=0.0, social=0.0, rng=4
    )
    result = particle_swarm(
        problem,
        options=options,
        velocity_sampling_function=zero_velocities,
        velocity_sampling_options={"label": "zero"},
    )
    (box, count, payload) = received[0]
    assert_allclose(box, [[-0.8, -0.8], [0.8, 0.8]], atol=1e-12)
    assert count == 3
    assert payload == {"label": "zero"}
    first = result.history[0]
    assert isinstance(first, ParticleSwarmIteration)
    assert_allclose(first.velocities, np.zeros((3, 2)), atol=0.0)
    assert_allclose(first.population, problem.initial_design, atol=0.0)
    with pytest.raises(ValueError, match="velocity limits"):
        particle_swarm(
            problem,
            options=options,
            velocity_sampling_function=lambda box, count, rng, options: np.ones((count, 2)),
        )


def test_one_member_population_converges_on_best_objective_change() -> None:
    """A one-member population has no objective spread, so its default test is the best change.

    Regression: A one-member population must not converge merely because its objective spread is
    zero.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A mutation that moves the member by -0.1 improves the objective in every generation.
    The run therefore continues to its iteration limit. It does not claim convergence
    after one generation.
    """

    problem = OptimizationProblem.from_bounds(lambda points: points[:, 0], [[0.9]], [0.0], [1.0])
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            population_size=1, max_iterations=5, crossover_rate=0.0, mutation_rate=1.0, rng=4
        ),
        mutation_function=lambda parents, lower, upper, rng: parents - 0.1,
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 5
    assert_allclose(result.point, [0.4], atol=1e-12)


def test_genetic_algorithm_reports_no_finite_candidate_for_a_rejected_population() -> None:
    """A barrier that rejects every member leaves no finite selection weight.

    Regression: An entirely barrier-rejected population must stop without trying to select finite
    parents.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The violated inequality gives every logarithmic-barrier merit positive infinity, so the
    run stops before its first generation with NO_FINITE_CANDIDATE instead of raising.
    """

    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0]))
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            population_size=4,
            max_iterations=3,
            rng=5,
            constraint_selection="scalar-merit",
            evaluation=EvaluationOptions(
                penalty_constant=1.0, inequality_barrier=logarithmic_barrier
            ),
        ),
    )
    assert result.status is OptimizationStatus.NO_FINITE_CANDIDATE
    assert not result.success
    assert result.n_iterations == 0
    assert np.isposinf(result.objective_value)


def test_genetic_algorithm_age_replacement_to_an_infinite_population_keeps_the_incumbent() -> None:
    """A population that age replacement makes infinite stops with NO_FINITE_CANDIDATE.

    Regression: Age-forced infinite replacements must not erase a previously finite incumbent.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Both initial members lie inside the barrier domain x < 0.3 and have finite merits.
    Mutation moves both to x=1, where the logarithmic barrier is infinite. The age limit
    zero forces both replacements. The next generation has no finite selection weight, so
    the run stops after one generation. The iteration limit did not end it, and the finite
    incumbent x=0 is returned.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0], [0.1]],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 0.3),
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            population_size=2,
            max_iterations=5,
            crossover_rate=0.0,
            mutation_rate=1.0,
            maximum_population_age=0,
            rng=5,
            constraint_selection="scalar-merit",
            evaluation=EvaluationOptions(
                penalty_constant=1.0, inequality_barrier=logarithmic_barrier
            ),
        ),
        mutation_function=lambda parents, lower, upper, rng: np.ones_like(parents),
    )
    assert result.status is OptimizationStatus.NO_FINITE_CANDIDATE
    assert not result.success
    assert result.n_iterations == 1
    assert_allclose(result.point, [0.0])
    assert result.objective_value == pytest.approx(-np.log(0.3))
    assert result.feasible is True
    assert np.all(np.isposinf(result.final_population_objectives))


def test_default_population_criterion_receives_convergence_options() -> None:
    """Without a convergence_function, convergence_options configure the default criterion.

    Regression: Default population convergence must consume its configured options and reject
    unknown names.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The default criterion receives the convergence options too. The objective
    range of this bounded population is at most 4, so the tolerance 100 stops the run after
    the first generation. An option name that the default criterion does not know raises
    TypeError.
    """

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [[-1.0], [1.5]], [-2.0], [2.0]
    )
    options = GeneticAlgorithmOptions(population_size=2, max_iterations=5, rng=3)
    result = genetic_algorithm(problem, options=options, convergence_options={"tolerance": 100.0})
    assert result.status is OptimizationStatus.CONVERGED
    assert result.n_iterations == 1
    with pytest.raises(TypeError, match="tolerance"):
        genetic_algorithm(problem, options=options, convergence_options={"limit": 100.0})


def _feasible_first_problem() -> OptimizationProblem:
    """Return min x**2 on [-1, 1] subject to x >= 0.5, whose optimum is x = 0.5.

    Returns
    -------
    OptimizationProblem
        One-variable problem whose unconstrained minimum x = 0 is infeasible.
    """
    return OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: 0.5 - points[:, 0]),
    )


@pytest.mark.parametrize(
    ("method", "controls"),
    [
        (differential_evolution, DifferentialEvolutionOptions),
        (particle_swarm, ParticleSwarmOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
        (covariance_matrix_adaptation, CovarianceMatrixAdaptationOptions),
    ],
)
def test_feasible_first_selection_returns_the_constrained_optimum_and_scalar_merit_does_not(
    method: Callable[..., OptimizationResult], controls: Callable[..., object]
) -> None:
    """Each method solves the stated constrained problem by default, without a penalty factor.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Population method under test.
    controls : Callable[..., object]
        Options constructor of ``method``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Selection that compares only the scalar objective returns the infeasible
    unconstrained minimum x = 0 of a directly constrained problem.
    """
    problem = _feasible_first_problem()
    selected = method(problem, options=controls(rng=3, max_iterations=60))
    scalar = method(problem, options=controls(rng=3, constraint_selection="scalar-merit"))
    assert selected.feasible is True
    assert selected.point[0] == pytest.approx(0.5, abs=0.05)
    assert scalar.feasible is False


def test_infeasible_population_does_not_converge_on_objective_agreement() -> None:
    """A constant objective with an unsatisfiable constraint stops at the iteration limit.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Every objective is equal, so the objective range is zero in the first generation. The
    default criterion must still not claim convergence.

    Regression: Objective agreement among infeasible designs stopped the run as a convergence.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.zeros(points.shape[0]),
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    result = differential_evolution(
        problem, options=DifferentialEvolutionOptions(population_size=4, max_iterations=3, rng=1)
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 3
    assert result.feasible is False


@pytest.mark.parametrize(
    ("method", "controls"),
    [
        (differential_evolution, DifferentialEvolutionOptions),
        (particle_swarm, ParticleSwarmOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
    ],
)
def test_supplied_criterion_cannot_stop_an_infeasible_population(
    method: Callable[..., OptimizationResult], controls: Callable[..., object]
) -> None:
    """Under feasible-first, a criterion that always passes does not stop an infeasible run.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Population method under test.
    controls : Callable[..., object]
        Options constructor of ``method``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constraint ``1 <= 0`` fails for every design, so every member stays infeasible. The
    supplied criterion returns true in every generation, but its decision cannot count while a
    member is infeasible. The iteration limit therefore ends the run, and the status names that
    limit.

    Regression: A supplied criterion stopped an infeasible population, and the run reported
    INFEASIBLE instead of the iteration limit that the default criterion gives.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.zeros(points.shape[0]),
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    result = method(
        problem,
        options=controls(population_size=4, max_iterations=3, rng=1),
        convergence_function=lambda state: True,
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 3
    assert result.feasible is False
    assert not result.success


def test_feasible_first_rejects_a_merit_term_that_it_would_not_read() -> None:
    """A penalty term is accepted only by the scalar-merit mode.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: A penalty option was silently ignored by a mode that never reads the merit.
    """
    evaluation = EvaluationOptions(penalty_constant=1.0)
    with pytest.raises(ValueError, match="scalar-merit"):
        DifferentialEvolutionOptions(evaluation=evaluation)
    with pytest.raises(ValueError, match="scalar-merit"):
        CovarianceMatrixAdaptationOptions(evaluation=evaluation)
    DifferentialEvolutionOptions(evaluation=evaluation, constraint_selection="scalar-merit")


@pytest.mark.parametrize(
    ("method", "controls"),
    [
        (differential_evolution, DifferentialEvolutionOptions),
        (particle_swarm, ParticleSwarmOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
    ],
)
def test_fixed_box_stops_at_initialization_with_success(
    method: Callable[..., OptimizationResult], controls: Callable[..., object]
) -> None:
    """A box with one design runs no generation, also with an iteration limit of zero.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Population method under test.
    controls : Callable[..., object]
        Options constructor of ``method``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: A fixed box ran one generation, and an iteration limit of zero reported
    MAX_ITERATIONS, although no generation can change the design.
    """
    problem = OptimizationProblem.from_bounds(lambda points: points[:, 0], [[1.0]], [1.0], [1.0])
    for limit in (5, 0):
        result = method(problem, options=controls(population_size=4, max_iterations=limit, rng=2))
        assert result.status is OptimizationStatus.CONVERGED
        assert result.success
        assert result.n_iterations == 0


@pytest.mark.parametrize(
    ("method", "controls"),
    [
        (differential_evolution, DifferentialEvolutionOptions),
        (particle_swarm, ParticleSwarmOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
        (covariance_matrix_adaptation, CovarianceMatrixAdaptationOptions),
    ],
)
def test_fixed_box_without_a_finite_merit_finds_no_candidate(
    method: Callable[..., OptimizationResult], controls: Callable[..., object]
) -> None:
    """A fixed box whose only design has an infinite merit reports NO_FINITE_CANDIDATE.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Population method under test, CMA-ES included.
    controls : Callable[..., object]
        Options constructor of ``method``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The bounds [0, 0] leave one design, with objective 1. With the inequality residual 0
    the design is feasible, but the logarithmic barrier rejects the boundary, so its merit
    is positive infinity. With the residual -0.5 the merit ``1 + ln 2`` is finite, and the
    run converges.

    Regression: CMA-ES reported CONVERGED with ``success`` True for a fixed box without a
    finite merit, while the other population methods reported NO_FINITE_CANDIDATE.
    """
    evaluation = EvaluationOptions(penalty_constant=1.0, inequality_barrier=logarithmic_barrier)
    options = controls(
        population_size=4, rng=2, constraint_selection="scalar-merit", evaluation=evaluation
    )
    for residual, status in (
        (0.0, OptimizationStatus.NO_FINITE_CANDIDATE),
        (-0.5, OptimizationStatus.CONVERGED),
    ):
        problem = OptimizationProblem.from_bounds(
            lambda points: np.ones(points.shape[0]),
            [[0.0]],
            [0.0],
            [0.0],
            constraints=NonlinearConstraints(
                inequality=lambda points, value=residual: np.full(points.shape[0], value)
            ),
        )
        result = method(problem, options=options)
        assert result.status is status
        assert result.success is (status is OptimizationStatus.CONVERGED)
        assert result.feasible is True
        assert result.n_iterations == 0


def test_binomial_crossover_with_zero_rate_takes_only_the_forced_coordinate() -> None:
    """A draw of exactly zero is not below CR = 0, so only j_rand comes from the donor.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: The test ``draw <= CR`` took a second donor coordinate at CR = 0.
    """

    class ZeroDraws(np.random.Generator):
        """Generator whose uniform ``random`` draws are all zero.

        The other draws of the base class stay unchanged.
        """

        def random(self, size: object = None, *args: object, **kwargs: object) -> FloatArray:
            """Return zeros with the requested shape.

            Parameters
            ----------
            size : object
                Requested shape.
            *args, **kwargs : object
                Ignored arguments of the base method.

            Returns
            -------
            FloatArray
                Zeros of shape ``size``.
            """
            del args, kwargs
            return np.zeros(size)

    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), np.zeros((0, 3)), [-1.0] * 3, [1.0] * 3
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            population_size=5,
            max_iterations=1,
            crossover_probability=0.0,
            rng=ZeroDraws(np.random.PCG64(4)),
        ),
    )
    assert np.all(np.sum(result.history[0].recombination_mask, axis=1) == 1)


def test_differential_evolution_records_draws_and_mutation_vectors() -> None:
    """Each DE record keeps the draws and vectors that explain its mutation and crossover.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A sphere on ``[-2, 2]^3`` with six members runs three generations. For each record, the
    recombination draws lie in ``[0, 1)``, and the mask is ``draw < CR`` (CR = 0.5) or the
    forced coordinate. The donors equal the projection of ``base + F * difference`` (F = 0.8)
    exactly, because the record properties repeat the float operations of the generation.

    Regression: the draws or vectors stop explaining the recorded decisions.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1), np.zeros((0, 3)), [-2.0] * 3, [2.0] * 3
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(population_size=6, max_iterations=3, rng=4),
    )
    assert len(result.history) == 3
    for record in result.history:
        assert isinstance(record, DifferentialEvolutionIteration)
        assert record.starting_population is not None
        factors = record.recombination_factors
        assert factors.shape == (6, 3)
        assert np.all((factors >= 0.0) & (factors < 1.0))
        forced = np.zeros((6, 3), dtype=bool)
        forced[np.arange(6), record.forced_coordinates] = True
        assert_array_equal(record.recombination_mask, (factors < 0.5) | forced)
        assert_array_equal(
            record.base_vectors, record.starting_population[record.donor_indices[:, 0]]
        )
        assert_array_equal(
            record.donor_vectors,
            problem.project(record.base_vectors + 0.8 * record.difference_vectors),
        )


def test_reused_cma_eigendecomposition_keeps_the_search_quality() -> None:
    """Reusing the floored CMA-ES eigenpairs converges like a fresh decomposition.

    Regression: ``reuse_eigendecomposition`` must sample from the same covariance, so the seeded
    search reaches the minimum of a scaled quadratic and stops on the same spread tests.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The floored eigenpairs of the update describe the assembled covariance up to rounding, so
    the offspring differ only at rounding level. The minimum ``(0.3, ..., 0.3)`` of the
    quadratic lies inside the box, and both runs converge to it.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - 0.3) ** 2 * np.arange(1, 7), axis=1),
        [[0.9] * 6],
        [-1.0] * 6,
        [1.0] * 6,
    )
    results = [
        covariance_matrix_adaptation(
            problem,
            options=CovarianceMatrixAdaptationOptions(
                max_iterations=300, rng=1, reuse_eigendecomposition=reuse
            ),
        )
        for reuse in (False, True)
    ]
    for result in results:
        assert result.status is OptimizationStatus.CONVERGED
        assert_allclose(result.point, np.full(6, 0.3), atol=1e-5)
    with pytest.raises(TypeError, match="boolean"):
        CovarianceMatrixAdaptationOptions(reuse_eigendecomposition=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "solver,controls,candidates",
    [
        (particle_swarm, ParticleSwarmOptions, "population"),
        (differential_evolution, DifferentialEvolutionOptions, "trial_vectors"),
        (genetic_algorithm, GeneticAlgorithmOptions, "mutated"),
    ],
)
def test_reuse_evaluated_designs_evaluates_each_distinct_design_once(
    solver: Callable[..., OptimizationResult],
    controls: type[PopulationOptions],
    candidates: str,
) -> None:
    """The exact-design store keeps a deterministic run and evaluates each design only once.

    Regression: ``reuse_evaluated_designs`` must not change the designs, values, or status of a
    deterministic run, must send no design twice to the callbacks, and must name an original
    observation of the same design for every reused row.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Population method under test. Cases: particle swarm, differential evolution, and the
        genetic algorithm.
    controls : type[PopulationOptions]
        Options class of that method.
    candidates : str
        Name of the iteration-record field that holds the evaluated candidate rows.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    All three coordinates are integers in [-3, 3], so the lattice has 343 designs and the
    projected candidates of 20 generations repeat often. The objective and the constraint
    are deterministic and row-independent, so a stored observation equals a new one, and the
    seeded random stream is the same in both runs.
    """
    evaluated: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the evaluated rows and return a separable quadratic.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 3).

        Returns
        -------
        FloatArray
            ``(x0 - 2)**2 + (x1 + 1)**2 + x2**2`` per row, minimum 0 at (2, -1, 0).
        """
        evaluated.append(points.copy())
        return (points[:, 0] - 2.0) ** 2 + (points[:, 1] + 1.0) ** 2 + points[:, 2] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.zeros((0, 3)),
        [-3.0, -3.0, -3.0],
        [3.0, 3.0, 3.0],
        integer_variables=np.array([0, 1, 2]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 2.5),
    )
    options = controls(population_size=8, max_iterations=20, rng=11)
    plain = solver(problem, options=options)
    evaluated.clear()
    stored = solver(problem, options=replace(options, reuse_evaluated_designs=True))
    assert isinstance(plain, PopulationOptimizationResult)
    assert isinstance(stored, PopulationOptimizationResult)
    assert plain.reused_design_rows is None
    assert stored.status is plain.status
    assert_array_equal(stored.point, plain.point)
    assert stored.objective_value == plain.objective_value
    assert_array_equal(stored.final_population, plain.final_population)
    assert stored.counts.objective < plain.counts.objective
    assert stored.reused_design_rows is not None and stored.reused_design_rows > 0
    rows = np.vstack(evaluated)
    assert np.unique(rows, axis=0).shape[0] == rows.shape[0]
    for record in stored.history:
        assert isinstance(
            record, ParticleSwarmIteration | DifferentialEvolutionIteration | GeneticIteration
        )
        origins = record.evaluation_origin
        assert record.evaluation_is_reused is not None and origins is not None
        for row in np.flatnonzero(record.evaluation_is_reused):
            generation, origin_row = origins[row]
            source = (
                stored.initial_population
                if generation == 0
                else getattr(stored.history[generation - 1], candidates)
            )
            assert generation <= record.iteration
            assert_array_equal(source[origin_row], getattr(record, candidates)[row])
    with pytest.raises(TypeError, match="boolean"):
        controls(reuse_evaluated_designs=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "solver,controls",
    [
        (particle_swarm, ParticleSwarmOptions),
        (differential_evolution, DifferentialEvolutionOptions),
        (genetic_algorithm, GeneticAlgorithmOptions),
        (covariance_matrix_adaptation, CovarianceMatrixAdaptationOptions),
    ],
)
def test_skip_infeasible_objectives_evaluates_only_feasible_rows(
    solver: Callable[..., OptimizationResult],
    controls: type[PopulationOptions] | type[CovarianceMatrixAdaptationOptions],
) -> None:
    """The objective skip keeps a tie-free seeded run and calls the objective at feasible rows.

    Regression: ``skip_infeasible_objectives`` must send only feasible designs to the objective,
    mark every skipped row with an unavailable value and a positive excess, and keep the
    designs and the status of a run without exact excess ties.

    Parameters
    ----------
    solver : Callable[..., OptimizationResult]
        Population method under test. Cases: particle swarm, differential evolution, the
        genetic algorithm, and CMA-ES.
    controls : type[PopulationOptions] | type[CovarianceMatrixAdaptationOptions]
        Options class of that method.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The feasible set is the disk ``x0**2 + x1**2 <= 1`` inside the box ``[-2, 2]**2``. Random
    continuous designs have distinct excess values, so feasible-first selection never reads an
    infeasible objective, and both runs draw the same random numbers.
    """
    objective_rows: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the rows and return the squared distance to (1.5, 1.5).

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            ``(x0 - 1.5)**2 + (x1 - 1.5)**2`` per row.
        """
        objective_rows.append(points.copy())
        return np.sum((points - 1.5) ** 2, axis=1)

    problem = OptimizationProblem.from_bounds(
        objective,
        [[-1.5, -1.5]],
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.sum(points**2, axis=1) - 1.0),
    )
    options = (
        controls(max_iterations=15, rng=4)
        if controls is CovarianceMatrixAdaptationOptions
        else controls(population_size=8, max_iterations=15, rng=4)
    )
    plain = solver(problem, options=options)
    objective_rows.clear()
    skipped = solver(problem, options=replace(options, skip_infeasible_objectives=True))
    assert skipped.status is plain.status
    assert_array_equal(skipped.point, plain.point)
    assert skipped.objective_value == plain.objective_value
    assert skipped.counts.constraints == plain.counts.constraints
    assert skipped.counts.objective < plain.counts.objective
    rows = np.vstack(objective_rows)
    assert np.all(np.sum(rows**2, axis=1) <= 1.0 + 1e-6)
    for record in skipped.history:
        assert isinstance(record, PopulationIteration)
        assert record.population_constraint_excess is not None
        infeasible = record.population_constraint_excess > 0.0
        assert np.all(np.isposinf(record.population_objectives[infeasible]))
        assert np.all(np.isfinite(record.population_objectives[~infeasible]))


def test_skip_infeasible_objectives_continues_without_a_feasible_member() -> None:
    """A population without a feasible member continues, and unsupported combinations fail.

    Regression: with ``skip_infeasible_objectives`` the genetic algorithm must not stop with
    NO_FINITE_CANDIDATE when every objective is unavailable, and the option must reject the
    scalar merit, a custom criterion, and a custom fitness function.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The constraint residual is one at every design, so no design is feasible and the objective
    never runs. Ranking by excess still has weights, so all three generations run, and the
    incumbent keeps the unavailable value positive infinity.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.zeros((0, 2)),
        [-1.0, -1.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    options = GeneticAlgorithmOptions(
        population_size=6, max_iterations=3, rng=2, skip_infeasible_objectives=True
    )
    result = genetic_algorithm(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.n_iterations == 3
    assert result.counts.objective == 0
    assert np.isposinf(result.objective_value)
    assert result.feasible is False
    with pytest.raises(ValueError, match="feasible-first"):
        GeneticAlgorithmOptions(
            constraint_selection="scalar-merit", skip_infeasible_objectives=True
        )
    with pytest.raises(ValueError, match="criterion"):
        genetic_algorithm(problem, options=options, convergence_function=lambda state: False)
    with pytest.raises(ValueError, match="normalized_fitness"):
        genetic_algorithm(problem, options=options, fitness_function=inverse_fitness)


def test_skip_infeasible_objectives_singleton_range_is_not_met() -> None:
    """With the objective skip, one evaluated row does not meet the population range criterion.

    Regression: with ``skip_infeasible_objectives`` and ``population_objective_range``, a
    feasible one-member population must not report CONVERGED from the zero range of one value,
    because the range of fewer than two evaluated rows is unavailable. Without the skip, the
    criterion keeps its plain singleton verdict.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The only particle is always feasible and moves by -0.1 per generation, because the inertia
    is one and the attraction terms are zero. The best objective therefore improves in every
    generation, so a convergence claim after one generation is false.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        [[0.8]],
        [-2.0],
        [2.0],
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )
    options = ParticleSwarmOptions(
        population_size=1, max_iterations=4, rng=7, inertia=1.0, cognitive=0.0, social=0.0
    )

    def run(skip: bool) -> OptimizationResult:
        """Run the one-particle swarm with the range criterion.

        Parameters
        ----------
        skip : bool
            Value of ``skip_infeasible_objectives``.

        Returns
        -------
        OptimizationResult
            Result of ``particle_swarm`` with a constant initial velocity of -0.1.
        """
        return particle_swarm(
            problem,
            options=replace(options, skip_infeasible_objectives=skip),
            velocity_sampling_function=lambda box, count, rng, payload: np.full((count, 1), -0.1),
            convergence_function=population_objective_range,
        )

    plain = run(False)
    assert plain.status is OptimizationStatus.CONVERGED
    assert plain.n_iterations == 1
    skipped = run(True)
    assert skipped.status is OptimizationStatus.MAX_ITERATIONS
    assert skipped.n_iterations == 4
    assert skipped.feasible is True
    assert_allclose(skipped.point, [0.4])


_THRESHOLD_METHODS = [
    (differential_evolution, DifferentialEvolutionOptions),
    (particle_swarm, ParticleSwarmOptions),
    (genetic_algorithm, GeneticAlgorithmOptions),
]


def _shifted_sphere_problem(*, constrained: bool) -> OptimizationProblem:
    """Return ``x0**2 + x1**2`` on ``[-5, 5]**2``, optionally subject to ``1 - x0 <= 0``.

    Parameters
    ----------
    constrained : bool
        True adds the inequality ``1 - x0 <= 0``, whose constrained minimum is 1 at ``(1, 0)``.

    Returns
    -------
    OptimizationProblem
        Problem with an empty start, so each method samples its whole population.
    """
    return OptimizationProblem(
        lambda points: points[:, 0] ** 2 + points[:, 1] ** 2,
        np.empty((0, 2)),
        Bounds([-5.0, -5.0], [5.0, 5.0]),
        NonlinearConstraints(inequality=lambda points: 1.0 - points[:, :1])
        if constrained
        else None,
    )


@pytest.mark.parametrize(("method", "controls"), _THRESHOLD_METHODS)
def test_population_objective_threshold_stops_at_a_feasible_design(
    method: Callable[..., OptimizationResult], controls: Callable[..., PopulationOptions]
) -> None:
    """A feasible best member at or below the threshold stops the run with success.

    Regression: the threshold does not stop the run, or it stops at an infeasible member.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Population method under test.
    controls : Callable[..., PopulationOptions]
        Options constructor of ``method``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The constrained minimum is 1 at ``(1, 0)``, so the threshold 1.5 is reachable only by a
    feasible design. Seed 1 reaches it after a few generations for each method (checked when
    the test was written), so ``n_iterations`` is below ``max_iterations``. Under
    ``"scalar-merit"`` without merit terms, the best member is the infeasible low-objective
    member near the origin, so the test must not stop there.
    """
    result = method(
        _shifted_sphere_problem(constrained=True),
        options=controls(rng=1, objective_threshold=1.5),
    )
    assert result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.success is True
    assert result.feasible is True
    assert result.objective_value <= 1.5
    assert 0 < result.n_iterations < controls().max_iterations
    scalar = method(
        _shifted_sphere_problem(constrained=True),
        options=controls(rng=1, objective_threshold=1.5, constraint_selection="scalar-merit"),
    )
    assert scalar.status is not OptimizationStatus.OBJECTIVE_THRESHOLD
    assert scalar.feasible is False


@pytest.mark.parametrize(("method", "controls"), _THRESHOLD_METHODS)
def test_infinite_objective_threshold_stops_after_initialization(
    method: Callable[..., OptimizationResult], controls: Callable[..., PopulationOptions]
) -> None:
    """A threshold of positive infinity stops at the first feasible best member with a finite merit.

    Regression: the threshold is not tested on the initial population.

    Parameters
    ----------
    method : Callable[..., OptimizationResult]
        Population method under test.
    controls : Callable[..., PopulationOptions]
        Options constructor of ``method``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Without constraints every member is feasible and has a finite merit, so the initial best
    member already reaches ``+inf``. No generation runs, and only the initial population is
    evaluated.
    """
    options = controls(rng=1, objective_threshold=np.inf)
    result = method(_shifted_sphere_problem(constrained=False), options=options)
    assert result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.success is True
    assert result.n_iterations == 0
    assert result.counts.objective == options.population_size


def test_population_objective_threshold_rejects_nan() -> None:
    """A NaN objective threshold is an input error.

    Regression: a NaN threshold is accepted and silently disables the test.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Every comparison with NaN is false, so a NaN threshold could never stop a run.
    """
    for controls in (DifferentialEvolutionOptions, ParticleSwarmOptions, GeneticAlgorithmOptions):
        with pytest.raises(ValueError, match=r"^objective_threshold must not be NaN\.$"):
            controls(objective_threshold=np.nan)
