# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check population methods: genetic algorithm, differential evolution, particle swarm, CMA-ES.

CMA-ES is the covariance matrix adaptation evolution strategy.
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
    """Return min x**2 on [0, 1] from the start 0.5."""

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
    """Return the first ``size`` rows of four fixed designs in [0, 1]."""

    population = np.array([[0.1], [0.9], [0.2], [0.8]])
    return population[:size].copy()


def _fixed_selection(fitness: FloatArray, _generator: Generator) -> NDArray[np.int64]:
    """Pair members (0, 1) and (2, 3) of a four-member population, ignoring fitness."""

    if fitness.shape != (4,):
        raise AssertionError("the deterministic selection expects four fitness values")
    return np.array([[0, 1], [2, 3]], dtype=np.int64)


def _never_converged(_state: PopulationState) -> bool:
    """Return False, so only the iteration budget ends the run."""

    return False


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return the squared distance to (0.25, -0.5) on [-2, 2]**2 from the given start rows."""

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
    """Return a scalar problem on [-2, 2] from the start 0, with objective x**2 by default."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


def test_fitness_transforms_apply_reciprocals_and_normalized_exponents() -> None:
    """Fitness transforms apply the exponent, avoid overflow, and give +inf zero weight."""

    # Inverse fitness is min(f) / f.
    assert_allclose(inverse_fitness(np.array([2.0, 4.0, 1.0])), [0.5, 0.25, 1.0])
    assert_allclose(inverse_fitness(np.array([1e-310, 2e-310])), [1.0, 0.5])
    # Normalized fitness is (max(f) - f) / (max(f) - min(f)) over the finite objectives.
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
    """Normalized fitness keeps the ranking of tiny and near-maximum objectives."""
    np.testing.assert_allclose(normalized_fitness(values), [1.0, 0.5, 0.0], atol=1e-12)


@pytest.mark.parametrize("exponent", [-1.0, np.inf])
def test_fitness_rejects_invalid_pressure(exponent: float) -> None:
    """Normalized fitness rejects a negative or infinite exponent."""
    with pytest.raises(ValueError, match="exponent"):
        normalized_fitness([0, 1], exponent=exponent)


def test_crossover_operators_preserve_parent_sum_bounds_and_exchange_values() -> None:
    """Arithmetic, heuristic, and exchange crossover keep their defining invariants."""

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
    # Complementary arithmetic weights preserve each parent-pair sum.
    assert_allclose(arithmetic_one + arithmetic_two, parent_one + parent_two)
    for child in (arithmetic_one, arithmetic_two):
        assert np.all(child >= np.minimum(parent_one, parent_two))
        assert np.all(child <= np.maximum(parent_one, parent_two))

    # The fitter parent has the higher fitness; the tie in row 2 takes parent two.
    # The second heuristic child lies on the ray from the worse parent to the fitter one.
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
    # Exchange only swaps coordinates, so each child coordinate comes from a parent.
    for child in (exchange_one, exchange_two):
        assert np.all(
            np.isclose(child, parent_one, rtol=0.0, atol=1e-12)
            | np.isclose(child, parent_two, rtol=0.0, atol=1e-12)
        )
    assert_allclose(exchange_one + exchange_two, parent_one + parent_two)


def test_heuristic_crossover_preserves_fitter_parent_and_extrapolates() -> None:
    """Heuristic crossover keeps the fitter parent, extrapolates, and rejects unpaired shapes."""
    first, second = heuristic_crossover(
        np.array([[1.0, 2.0]]),
        np.array([[0.0, 0.0]]),
        np.random.default_rng(4),
        fitness_one=np.array([2.0]),
        fitness_two=np.array([1.0]),
    )
    np.testing.assert_allclose(first, [[1.0, 2.0]], atol=1e-12)
    # The second child extrapolates from the fitter parent away from the other parent.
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
    """Mutations stay in bounds, and roulette selection never pairs a parent with itself."""

    parents = np.array([[1.0, 12.0], [3.0, 14.0], [5.0, 16.0]])
    lower = np.array([0.0, 10.0])
    upper = np.array([9.0, 20.0])
    uniform = uniform_mutation(parents, lower, upper, default_rng(21))
    assert np.all(uniform >= lower) and np.all(uniform <= upper)
    # Boundary mutation moves exactly one coordinate of each row to a bound.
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
    """Roulette selection rejects malformed fitness vectors and couple counts."""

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
    # A distinct pair needs at least two parents.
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
    """Equal independent generators reproduce the same roulette parent pairs."""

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
    """A generator rebuilt from the recorded initial state replays the same run."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.25) ** 2, axis=1),
        initial_design=np.empty((0, 2)),
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    seeded = solver(problem, options=controls(population_size=8, max_iterations=10, rng=11))
    state = seeded.initial_rng_state
    assert state is not None
    # The state is copied before the first draw, so a fresh generator replays the run.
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
    """Extreme weight scales keep roulette probabilities and distinct parents."""
    pairs = roulette_wheel_selection(
        scale * np.array([1.0, 1.0, 0.5]), np.random.default_rng(42), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert np.all((pairs >= 0) & (pairs <= 2))
    # Weights 1 : 1 : 0.5 give index zero the first-parent probability 1 / 2.5 = 0.4.
    assert np.mean(pairs[:, 0] == 0) == pytest.approx(0.4, abs=0.03)


def test_roulette_large_single_positive_weight_keeps_uniform_other_parent_fallback() -> None:
    """A single positive weight still gets distinct zero-weight partners, chosen uniformly."""
    pairs = roulette_wheel_selection(
        np.array([1e308, 0.0, 0.0]), np.random.default_rng(21), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] == 0)
    assert set(pairs[:, 1]) <= {1, 2}
    # The partner is uniform over the two remaining indices.
    assert np.mean(pairs[:, 1] == 1) == pytest.approx(0.5, abs=0.03)


def test_default_crossover_preserves_the_fitter_parent() -> None:
    """Default heuristic crossover keeps fitter parents and reuses their objective values."""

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
    # Fitter-parent copies repeat current rows, so only 4 initial rows + 2 children run.
    assert_array_equal(iteration.evaluation_is_reused, [True, False, True, False])
    assert result.counts.objective == 6


def test_callback_option_mappings_bind_all_four_operator_payloads() -> None:
    """Each operator callback receives its own options and the selected parents' fitness."""

    observed: dict[str, float | int | FloatArray] = {}

    def fitness_callback(values: FloatArray, *, exponent: float) -> FloatArray:
        """Record the exponent and return normalized fitness."""
        observed["fitness"] = exponent
        return normalized_fitness(values, exponent=exponent)

    def selection_callback(
        fitness: FloatArray,
        _generator: Generator,
        *,
        pairs: int,
    ) -> NDArray[np.int64]:
        """Record the pair count and return the two adjacent pairs."""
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
        """Record parent fitness and return complementary blends of the parents."""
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
        """Record the replacement value and return it for every coordinate."""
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
    # The selection callback pairs rows (0, 1) and (2, 3).
    expected_fitness = normalized_fitness(result.initial_population_objectives, exponent=2.0)
    assert_allclose(observed["fitness_one"], expected_fitness[[0, 2]], atol=1e-12)
    assert_allclose(observed["fitness_two"], expected_fitness[[1, 3]], atol=1e-12)
    assert_allclose(result.history[0].mutated, np.full((4, 1), 0.4), rtol=1e-12, atol=1e-12)


def test_custom_crossover_with_the_documented_signature_sets_offspring() -> None:
    """A custom crossover that ignores the fitness keywords supplies the recorded offspring."""

    observed = False

    def constant_crossover(
        parent_one: FloatArray,
        parent_two: FloatArray,
        _generator: Generator,
        *,
        fitness_one: FloatArray,
        fitness_two: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Record the call and return children filled with 0.3 and 0.4."""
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
    """Callback options that are not string-keyed mappings fail before optimization."""

    with pytest.raises(TypeError):
        genetic_algorithm(_unit_interval_problem(), fitness_options=42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        genetic_algorithm(
            _unit_interval_problem(),
            selection_options={1: "invalid"},  # type: ignore[dict-item]
        )


def test_zero_variation_rates_skip_empty_objective_evaluations() -> None:
    """Zero variation rates send no empty or repeated batches to the objective."""

    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Reject empty batches, record the batch size, and return x**2."""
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
    # Without variation, only the four initial rows need objective values.
    assert sum(calls) == 4
    assert result.counts.objective == sum(calls)
    for iteration in result.history:
        assert_array_equal(iteration.crossover_is_offspring, np.zeros(4, dtype=np.bool_))
        assert_array_equal(iteration.mutation_is_mutated, np.zeros(4, dtype=np.bool_))
        assert_allclose(iteration.population, result.initial_population, atol=1e-12)


def test_genetic_algorithm_accepts_large_injected_fitness_weights() -> None:
    """Injected finite fitness weights above one remain valid roulette weights."""
    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [[0.0], [0.25], [0.5], [1.0]], [0.0], [1.0]
    )
    # Roulette uses relative weights, so a finite common weight need not lie in [0, 1].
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
    """Parent indices that need truncation, wrapping, or broadcasting are rejected."""
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    with pytest.raises(ValueError, match="selection_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=1),
            selection_function=lambda fitness, generator: selection,
        )


@pytest.mark.parametrize("kind", ["fitness", "crossover", "mutation"])
def test_genetic_variation_rejects_singleton_broadcast(kind: str) -> None:
    """Singleton operator outputs are not broadcast across the requested rows."""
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
    """Empty selection and mutation batches leave the population unchanged."""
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
    """Wrong-width, extra-row, or nonfinite variation output fails before replacement."""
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
    """A final infeasible design reports INFEASIBLE, not convergence."""
    # The constraint fails everywhere. Scalar-merit selection sees zero excess, so the
    # callback stops the run, and the final check finds the design infeasible.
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
    """Genetic survivor replacement keeps bounded designs paired with their objective values."""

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
    """Differential and swarm histories keep bounded designs paired with their objectives."""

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
    """Differential evolution and particle swarm never lose the best-so-far objective."""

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
    """Seeded population methods reach the shifted-sphere minimum from a random start."""
    center = np.array([0.25, -0.5])
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum((points - center) ** 2, axis=1),
        np.empty((0, 2)),
        np.array([-2.0, -2.0]),
        np.array([2.0, 2.0]),
    )
    options = controls(population_size=20, max_iterations=200, rng=default_rng(1))
    result = solver(problem, options=options)
    # The start is random, and the search converges only stochastically: use a loose tolerance.
    assert_allclose(result.point, center, atol=5e-2)
    assert result.objective_value < 2.5e-3


@pytest.mark.parametrize("logged", [False, True])
def test_genetic_algorithm_keeps_declared_integer_coordinates(logged: bool) -> None:
    """Genetic algorithm candidates keep integer coordinates, also on the logged route."""
    observed: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record each evaluated batch and return the squared distance to (2, 0)."""
        observed.append(points.copy())
        return (points[:, 0] - 2.0) ** 2 + points[:, 1] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.array([0.2, 0.1]),
        np.array([0.0, -1.0]),
        np.array([4.0, 1.0]),
        integer_variables=np.array([0]),
    )
    # The logged route evaluates a copy of the problem, which must keep the integer declaration.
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
    """Custom sampling requests only the missing rows and keeps every supplied seed."""
    initial = np.array([[0.0], [0.25], [0.5], [0.75]])[:seed_count].copy()
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, initial, Bounds([0.0], [4.0]))
    requested = []

    def sampler(
        problem: OptimizationProblem,
        count: int,
        generator: Generator,
        options: Mapping[str, object],
    ) -> FloatArray:
        """Record the request and return rows at x = 3, worse than every seed."""
        requested.append(count)
        return np.full((count, 1), 3.0)

    result = solver(
        problem, options=controls(max_iterations=0, population_size=4), sampling_function=sampler
    )
    assert requested == ([] if seed_count == 4 else [4 - seed_count])
    # Generated rows at x = 3 have objective 9; any seed is better.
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
    """Sampling and convergence callbacks receive their own configured payloads."""

    sample_payloads = []
    convergence_payloads = []

    def sampler(
        problem: OptimizationProblem,
        size: int,
        _generator: Generator,
        payload: Mapping[str, str],
    ) -> FloatArray:
        """Record the payload and return an even grid over the bounds."""
        sample_payloads.append(payload)
        values = np.linspace(problem.bounds.lower[0], problem.bounds.upper[0], size)
        return values.reshape(-1, 1)

    def convergence(state: PopulationState, *, limit: int) -> bool:
        """Record the generation and payload, then request convergence."""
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
    # The seed 0.5 and a three-point grid on [-1, 1] form the initial population.
    assert_allclose(np.sort(result.initial_population[:, 0]), [-1.0, 0.0, 0.5, 1.0], atol=1e-12)


def test_custom_convergence_criterion_reads_population_state_and_stops_the_run() -> None:
    """A convergence criterion gets aligned read-only generation state and stops the run."""

    states: list[PopulationState] = []

    def stop_at_second_generation(state: PopulationState) -> bool:
        """Record each state and stop at generation two."""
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
    """Convergence predicates accept small objective changes and reject material variation."""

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
    """Return the state of a one-member population; None means no previous best."""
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
        # The change 0.05 exceeds 1e-6 but lies within 1e-3 * 100 = 0.1.
        (100.0, 99.95, 1e-6, 0.0, False),
        (100.0, 99.95, 0.0, 1e-3, True),
        (100.0, 99.0, 0.0, 1e-3, False),
        # Opposite best objectives at the float64 limit have the scaled change 2.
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
    """The best-change criterion applies the relative tolerance and validates it first."""
    state = _one_member_state(previous_best, current_best)
    decision = best_objective_change(
        state, tolerance=tolerance, relative_tolerance=relative_tolerance
    )
    assert decision is expected
    if relative_tolerance == 0.0:
        assert best_objective_change(state, tolerance=tolerance) is expected
    # An invalid relative tolerance raises also without a previous best.
    for invalid in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="relative_tolerance must be finite and nonnegative"):
            best_objective_change(state, tolerance=tolerance, relative_tolerance=invalid)


def test_de_zero_crossover_varies_one_forced_coordinate_and_reproduces_trace() -> None:
    """Differential crossover rate zero still takes one forced donor coordinate per trial."""

    calls: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch size and return the squared norm."""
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
    # Only trials that differ from their target are evaluated.
    assert sum(calls) == 4 + int(np.count_nonzero(np.any(changed, axis=1)))
    assert first.counts.objective == sum(calls)
    second = differential_evolution(problem, options=options)
    assert_allclose(first.final_population, second.final_population)


def test_particle_swarm_velocity_shapes_are_fractions_of_the_design_width() -> None:
    """Swarm velocity fractions limit displacements in design units; invalid limits fail."""

    # The box [-2, 2] has width 4, so a fraction r limits a displacement to 4 * r.
    # Clipping at a bound only shortens a displacement.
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
    """Crossing one swarm bound stops the displacement of that coordinate only."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 1], np.array([[-2.0, 0.0]]), np.full(2, -2.0), np.full(2, 2.0)
    )
    # Inertia one without attraction keeps the initial velocity. The limits point the first
    # coordinate out of the lower bound, which absorbs it, and the second inward.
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
    """A custom velocity sampler sets initial velocities and gets limits in design units."""
    received: list[tuple[FloatArray, int, Mapping[str, object]]] = []

    def zero_velocities(
        box: FloatArray, count: int, rng: Generator, options: Mapping[str, object]
    ) -> FloatArray:
        """Record the request and return zero velocities."""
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
    # The limits are the width 4 times the default fraction 0.2, in design units.
    assert_allclose(box, [[-0.8, -0.8], [0.8, 0.8]], atol=1e-12)
    assert count == 3
    assert payload == {"label": "zero"}
    first = result.history[0]
    assert isinstance(first, ParticleSwarmIteration)
    # Inertia one without attraction keeps the zero velocities, so no particle moves.
    assert_allclose(first.velocities, np.zeros((3, 2)), atol=0.0)
    assert_allclose(first.population, problem.initial_design, atol=0.0)
    with pytest.raises(ValueError, match="velocity limits"):
        particle_swarm(
            problem,
            options=options,
            velocity_sampling_function=lambda box, count, rng, options: np.ones((count, 2)),
        )


def test_one_member_population_converges_on_best_objective_change() -> None:
    """A one-member population does not converge from its zero objective spread."""

    # The mutation moves the member by -0.1 and improves the objective in every generation.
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
    """A population that the barrier rejects entirely stops with NO_FINITE_CANDIDATE."""

    # The violated inequality gives every barrier merit +inf, so no finite weight exists.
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
    """Age-forced infinite replacements stop the run but keep the finite incumbent."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0], [0.1]],  # Both lie inside the barrier domain x < 0.3.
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
            # Mutation moves both members to x = 1, where the barrier is infinite, and the
            # age limit 0 forces both replacements: the next generation has no finite weight.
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
    # The finite incumbent x = 0 has the merit 0 - ln(0.3).
    assert result.objective_value == pytest.approx(-np.log(0.3))
    assert result.feasible is True
    assert np.all(np.isposinf(result.final_population_objectives))


def test_default_population_criterion_receives_convergence_options() -> None:
    """Without a convergence_function, convergence_options configure the default criterion."""

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2, [[-1.0], [1.5]], [-2.0], [2.0]
    )
    options = GeneticAlgorithmOptions(population_size=2, max_iterations=5, rng=3)
    # The objective range on [-2, 2] is at most 4, so tolerance 100 stops after one generation.
    result = genetic_algorithm(problem, options=options, convergence_options={"tolerance": 100.0})
    assert result.status is OptimizationStatus.CONVERGED
    assert result.n_iterations == 1
    with pytest.raises(TypeError, match="tolerance"):
        genetic_algorithm(problem, options=options, convergence_options={"limit": 100.0})


def _feasible_first_problem() -> OptimizationProblem:
    """Return min x**2 on [-1, 1] subject to x >= 0.5, whose optimum is x = 0.5."""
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
    """Feasible-first selection finds the constrained optimum, and scalar merit does not."""
    problem = _feasible_first_problem()
    selected = method(problem, options=controls(rng=3, max_iterations=60))
    scalar = method(problem, options=controls(rng=3, constraint_selection="scalar-merit"))
    assert selected.feasible is True
    assert selected.point[0] == pytest.approx(0.5, abs=0.05)
    assert scalar.feasible is False


def test_infeasible_population_does_not_converge_on_objective_agreement() -> None:
    """Objective agreement among infeasible designs does not stop the run as converged."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.zeros(points.shape[0]),
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    # Every objective is equal, so the objective range is zero in the first generation.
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
    """Under feasible-first, an always-true criterion cannot stop an infeasible population."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.zeros(points.shape[0]),
        [[0.0]],
        [-1.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    # The constraint 1 <= 0 fails everywhere, so only the iteration limit can end the run.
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
    """Only scalar-merit selection accepts a penalty term, because only it reads the merit."""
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
    """A one-design box runs no generation and converges, also with an iteration limit of 0."""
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
    """A fixed box whose only design has an infinite merit reports NO_FINITE_CANDIDATE."""
    evaluation = EvaluationOptions(penalty_constant=1.0, inequality_barrier=logarithmic_barrier)
    options = controls(
        population_size=4, rng=2, constraint_selection="scalar-merit", evaluation=evaluation
    )
    # Residual 0 is feasible, but the barrier rejects the boundary, so the merit is +inf.
    # Residual -0.5 gives the finite merit 1 + ln 2.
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
    """Crossover rate zero takes only the forced coordinate, also for a zero uniform draw."""

    class ZeroDraws(np.random.Generator):
        """Generator whose uniform ``random`` draws are all zero."""

        def random(self, size: object = None, *args: object, **kwargs: object) -> FloatArray:
            """Return zeros of the requested shape."""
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
    # A zero draw is not below CR = 0, so only the forced coordinate comes from the donor.
    assert np.all(np.sum(result.history[0].recombination_mask, axis=1) == 1)


def test_differential_evolution_records_draws_and_mutation_vectors() -> None:
    """Differential evolution records keep the draws and vectors that explain each decision."""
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
        # The default crossover probability is 0.5.
        assert_array_equal(record.recombination_mask, (factors < 0.5) | forced)
        assert_array_equal(
            record.base_vectors, record.starting_population[record.donor_indices[:, 0]]
        )
        # The default mutation factor is F = 0.8. Records repeat the float operations exactly.
        assert_array_equal(
            record.donor_vectors,
            problem.project(record.base_vectors + 0.8 * record.difference_vectors),
        )


def test_reused_cma_eigendecomposition_keeps_the_search_quality() -> None:
    """Reusing floored CMA-ES eigenpairs reaches the minimum like a fresh decomposition."""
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
    # The minimum (0.3, ..., 0.3) lies inside the box, so both runs must reach it.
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
    """Design reuse keeps a deterministic run and sends each distinct design only once."""
    evaluated: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the rows and return a separable quadratic with minimum 0 at (2, -1, 0)."""
        evaluated.append(points.copy())
        return (points[:, 0] - 2.0) ** 2 + (points[:, 1] + 1.0) ** 2 + points[:, 2] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.zeros((0, 3)),
        [-3.0, -3.0, -3.0],
        [3.0, 3.0, 3.0],
        # 343 integer designs make repeats frequent; deterministic callbacks make reuse exact.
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
    """Skipping infeasible objectives keeps a tie-free run and evaluates only feasible rows."""
    objective_rows: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the rows and return the squared distance to (1.5, 1.5)."""
        objective_rows.append(points.copy())
        return np.sum((points - 1.5) ** 2, axis=1)

    problem = OptimizationProblem.from_bounds(
        objective,
        [[-1.5, -1.5]],
        [-2.0, -2.0],
        [2.0, 2.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.sum(points**2, axis=1) - 1.0),
    )
    # Random continuous designs have distinct excess values, so feasible-first selection
    # never reads an infeasible objective, and both runs draw the same numbers.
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
    """Objective skipping continues without a feasible member and rejects unsupported options."""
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
    # No design is feasible, so the objective never runs; excess ranking still gives weights.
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
    """With objective skipping, one evaluated row does not meet the population range criterion."""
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
        """Run the one-particle swarm with the range criterion and a -0.1 velocity."""
        return particle_swarm(
            problem,
            options=replace(options, skip_infeasible_objectives=skip),
            velocity_sampling_function=lambda box, count, rng, payload: np.full((count, 1), -0.1),
            convergence_function=population_objective_range,
        )

    # The particle improves in every generation, so convergence after one is false.
    # Without the skip, the range criterion keeps its plain singleton verdict.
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
    """Return ``x0**2 + x1**2`` on ``[-5, 5]**2``, optionally subject to ``1 - x0 <= 0``."""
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
    """A feasible best member at or below the threshold stops the run with success."""
    # The constrained minimum is 1 at (1, 0), so only a feasible design reaches 1.5.
    # Seed 1 reaches it within a few generations for each method.
    result = method(
        _shifted_sphere_problem(constrained=True),
        options=controls(rng=1, objective_threshold=1.5),
    )
    assert result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.success is True
    assert result.feasible is True
    assert result.objective_value <= 1.5
    assert 0 < result.n_iterations < controls().max_iterations
    # Scalar merit without merit terms selects the infeasible member near the origin.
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
    """A threshold of +inf stops after initialization when a finite feasible merit exists."""
    # Without constraints, every initial member is feasible and has a finite merit.
    options = controls(rng=1, objective_threshold=np.inf)
    result = method(_shifted_sphere_problem(constrained=False), options=options)
    assert result.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.success is True
    assert result.n_iterations == 0
    assert result.counts.objective == options.population_size


def test_population_objective_threshold_rejects_nan() -> None:
    """A NaN objective threshold is an input error, not a disabled test."""
    # Every comparison with NaN is false, so a NaN threshold could never stop a run.
    for controls in (DifferentialEvolutionOptions, ParticleSwarmOptions, GeneticAlgorithmOptions):
        with pytest.raises(ValueError, match=r"^objective_threshold must not be NaN\.$"):
            controls(objective_threshold=np.nan)
