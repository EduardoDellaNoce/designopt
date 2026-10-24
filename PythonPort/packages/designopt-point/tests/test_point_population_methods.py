"""Check genetic algorithm, differential evolution, and particle swarm optimization.

Literal populations expose fitness, parent selection, crossover, mutation, and survivor decisions.
Explicit random number generators reproduce runs without changing shared random state.
Every evaluated and retained population stays in the box and keeps declared integer coordinates.
Callback arguments and zero variation rates must keep operator inputs and evaluated work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import Generator, default_rng
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core.arrays import FloatArray
from designopt.point import (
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
from designopt.point.methods.differential_evolution import DifferentialEvolutionIteration
from designopt.point.methods.genetic_algorithm import GeneticIteration
from designopt.point.methods.particle_swarm import ParticleSwarmIteration
from designopt.point.methods.sampling_optimization import SamplingOptions
from designopt.point.options import LocalOptions, PopulationOptions
from designopt.point.problem import Bounds, NonlinearConstraints
from designopt.point.results import OptimizationResult, OptimizationStatus
from designopt.point.workflow_logging import ObjectiveLog


def _unit_interval_problem() -> OptimizationProblem:
    """Return a bounded scalar minimization problem with known ordering."""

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
) -> np.ndarray:
    """Return a fixed population for operator input and output tests."""

    population = np.array([[0.1], [0.9], [0.2], [0.8]])
    return population[:size].copy()


def _fixed_selection(fitness: np.ndarray, _generator: Generator) -> np.ndarray:
    """Pair adjacent members of a four-member population."""

    if fitness.shape != (4,):
        raise AssertionError("the deterministic selection expects four fitness values")
    return np.array([[0, 1], [2, 3]], dtype=np.int64)


def _never_converged(_state: PopulationState) -> bool:
    """Keep a test optimizer running until its iteration budget is exhausted."""

    return False


def _shifted_bowl(initial: object = np.array([[-1.5, 1.5]])) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl."""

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
    """Create a controlled one-dimensional local or population problem."""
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
    barrier-rejected positive infinity zero weight, and gives equal weights at exponent zero.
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
    """Finite objectives retain strict ordering without overflow or unit floors."""
    np.testing.assert_allclose(normalized_fitness(values), [1.0, 0.5, 0.0], atol=1e-12)


@pytest.mark.parametrize("exponent", [-1.0, np.inf])
def test_fitness_rejects_invalid_pressure(exponent: float) -> None:
    """Selection pressure is finite and nonnegative."""
    with pytest.raises(ValueError, match="exponent"):
        normalized_fitness([0, 1], exponent=exponent)


def test_crossover_operators_preserve_parent_sum_bounds_and_exchange_values() -> None:
    """Arithmetic, heuristic, and variable exchange retain their defining invariants."""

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
    """Paired matrices retain the fitter copy and extrapolate away from the other parent."""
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
    """Nonvectors, NaN or infinite values, negatives, zero totals, and bad counts fail."""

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

    The result copies the bit-generator state before the first random draw. A new generator of
    the recorded type with that state draws the same numbers, so the replayed run returns the
    same design and objective.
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
    """Weights in ratio 2:2:1 give first-parent probability 0.4 and distinct second parents."""
    pairs = roulette_wheel_selection(
        scale * np.array([1.0, 1.0, 0.5]), np.random.default_rng(42), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert np.all((pairs >= 0) & (pairs <= 2))
    assert np.mean(pairs[:, 0] == 0) == pytest.approx(0.4, abs=0.03)


def test_roulette_large_single_positive_weight_keeps_uniform_other_parent_fallback() -> None:
    """One positive weight selects the first parent and permits distinct zero-weight partners."""
    pairs = roulette_wheel_selection(
        np.array([1e308, 0.0, 0.0]), np.random.default_rng(21), number_of_couples=4000
    )
    assert np.all(pairs[:, 0] == 0)
    assert set(pairs[:, 1]) <= {1, 2}
    assert np.mean(pairs[:, 1] == 1) == pytest.approx(0.5, abs=0.03)


def test_default_crossover_preserves_the_fitter_parent() -> None:
    """The optimizer defaults to fitness-aware heuristic crossover.

    Heuristic crossover retains the fitter parent. The other child follows the parent-
    difference direction. The fitter-parent copies repeat current rows exactly, so they reuse
    the known values: four initial rows plus the two extrapolated children are evaluated.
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
    """Fitness, selection, crossover, and mutation receive separate keyword arguments."""

    observed: dict[str, object] = {}

    def fitness_callback(values: np.ndarray, *, exponent: float) -> np.ndarray:
        observed["fitness"] = exponent
        return normalized_fitness(values, exponent=exponent)

    def selection_callback(
        fitness: np.ndarray,
        _generator: Generator,
        *,
        pairs: int,
    ) -> np.ndarray:
        observed["selection"] = pairs
        assert fitness.shape == (4,)
        return np.array([[0, 1], [2, 3]], dtype=np.int64)[:pairs]

    def crossover_callback(
        parent_one: np.ndarray,
        parent_two: np.ndarray,
        _generator: Generator,
        *,
        fitness_one: np.ndarray,
        fitness_two: np.ndarray,
        blend: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        observed["crossover"] = blend
        observed["fitness_one"] = fitness_one.copy()
        observed["fitness_two"] = fitness_two.copy()
        return (
            blend * parent_one + (1.0 - blend) * parent_two,
            blend * parent_two + (1.0 - blend) * parent_one,
        )

    def mutation_callback(
        parents: np.ndarray,
        _lower: np.ndarray,
        _upper: np.ndarray,
        _generator: Generator,
        *,
        replacement: float,
    ) -> np.ndarray:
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
    """A crossover callback that ignores parent fitness still accepts the fitness keywords."""

    observed = False

    def constant_crossover(
        parent_one: np.ndarray,
        parent_two: np.ndarray,
        _generator: Generator,
        *,
        fitness_one: np.ndarray,
        fitness_two: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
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
    """Reject invalid callback argument containers before starting optimization."""

    with pytest.raises(TypeError):
        genetic_algorithm(_unit_interval_problem(), fitness_options=42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        genetic_algorithm(
            _unit_interval_problem(),
            selection_options={1: "invalid"},  # type: ignore[dict-item]
        )


def test_zero_variation_rates_skip_empty_objective_evaluations() -> None:
    """An unchanged population is not sent through the objective again.

    Without crossover or mutation, stored population objective values remain valid.
    """

    calls: list[int] = []

    def objective(points: np.ndarray) -> np.ndarray:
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
    """An injected fitness conversion can supply valid weights outside the default unit range."""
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
def test_genetic_selection_rejects_invalid_parent_pairs(selection: FloatArray) -> None:
    """Reject parent indices that require truncation, wrapping, or implicit repetition."""
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    with pytest.raises(ValueError, match="selection_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=1),
            selection_function=lambda fitness, generator: selection,
        )


@pytest.mark.parametrize("kind", ["fitness", "crossover", "mutation"])
def test_genetic_variation_rejects_singleton_broadcast(kind: str) -> None:
    """Each requested parent or mutation row must have its own finite output."""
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
    """Empty parent selection and mutation batches preserve the population."""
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
    """Exact requested output shape and finite values are mandatory for variation."""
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
    """Failed final feasibility is reported separately from generation completion."""
    result = genetic_algorithm(
        _bounded_problem(
            constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0]))
        ),
        options=GeneticAlgorithmOptions(
            population_size=4, max_iterations=1, rng=np.random.default_rng(2)
        ),
        convergence_function=lambda *args: True,
    )
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success
    assert "constraint" in result.message.casefold()


def test_genetic_survivor_updates_keep_bounded_populations_and_paired_objectives() -> None:
    """Two generations exercise survivor replacement and preserve consistent population history.

    Returned populations stay within bounds and retain the quadratic objective for each design.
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

    The start population is random, so the analytic minimum is not a supplied row.
    The tolerance is generous: a population search approaches the minimum only stochastically.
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

    The logged route evaluates a copy of the problem, which must keep the integer declaration.
    """
    observed: list[np.ndarray] = []

    def objective(points: np.ndarray) -> np.ndarray:
        """Retain every evaluated candidate before computing its analytic loss."""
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
    """Custom generated rows supplement empty, partial, and complete starts."""
    initial = np.array([[0.0], [0.25], [0.5], [0.75]])[:seed_count].copy()
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, initial, Bounds([0.0], [4.0]))
    requested = []

    def sampler(
        problem: OptimizationProblem,
        count: int,
        generator: Generator,
        options: Mapping[str, object],
    ) -> FloatArray:
        """Supply the requested missing population at an inferior feasible point."""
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
    """differential evolution (DE) exposes fixed sampling and convergence extension
    points.
    """

    sample_payloads = []
    convergence_payloads = []

    def sampler(
        problem: OptimizationProblem,
        size: int,
        _generator: object,
        payload: object,
    ) -> np.ndarray:
        sample_payloads.append(payload)
        values = np.linspace(problem.bounds.lower[0], problem.bounds.upper[0], size)
        return values.reshape(-1, 1)

    def convergence(state: PopulationState, *, limit: int) -> bool:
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
    """A criterion receives read-only generation state and its true result stops the run."""

    states: list[PopulationState] = []

    def stop_at_second_generation(state: PopulationState) -> bool:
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
    """Population and optimum convergence predicates reject a materially varying state."""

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


def test_de_zero_crossover_varies_one_forced_coordinate_and_reproduces_trace() -> None:
    """Crossover constant zero still takes the forced coordinate of each trial from its donor.

    DE/rand/1/bin forces one donor coordinate per trial, so a trial differs from its target in at
    most that coordinate. The donor rows of a target exclude the target. Only trials that differ
    from their target are evaluated, and an explicit generator reproduces the run.
    """

    calls: list[int] = []

    def objective(points: np.ndarray) -> np.ndarray:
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

    The design width is four, so a fraction r limits each displacement to 4 * r. Clipping at a
    bound only shortens a displacement toward zero. Negative symmetric fractions are rejected.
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

    With inertia one and no attraction, the velocity keeps its initial value. The fraction limits
    make the first velocity coordinate point out of the lower bound and the second point inward.
    The lower bound absorbs the first coordinate (zero displacement), while the second coordinate
    keeps moving by its velocity in every update.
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

    The ``velocity_sampling_function`` option supplies the sampler. The sampler returns zero
    velocities. With inertia one and no attraction, the velocity keeps its initial value, so no
    particle moves in the first update. The sampler receives the velocity box ``[lower; upper]``
    in design units (the width 4 times the fraction 0.2), the particle count, and its options.
    A sampled velocity outside the limits raises ValueError.
    """
    received: list[tuple[FloatArray, int, Mapping[str, object]]] = []

    def zero_velocities(
        box: FloatArray, count: int, rng: Generator, options: Mapping[str, object]
    ) -> FloatArray:
        """Record the request and return zero initial velocities."""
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

    A mutation that moves the member by -0.1 improves the objective in every generation, so the
    run continues to its iteration limit instead of claiming convergence after one generation.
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

    The violated inequality gives every logarithmic-barrier merit positive infinity, so the run
    stops before its first generation with NO_FINITE_CANDIDATE instead of raising.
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

    Both initial members lie inside the barrier domain x < 0.3 and have finite merits. Mutation
    moves both to x=1, where the logarithmic barrier is infinite. The age limit zero forces both
    replacements. The next generation has no finite selection weight, so the run stops after one
    generation. The iteration limit did not end it, and the finite incumbent x=0 is returned.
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

    The objective range
    of this bounded population is at most 4, so the tolerance 100 stops the run after the first
    generation. An option name that the default criterion does not know raises TypeError.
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
