"""Check genetic algorithm operator invariants and controlled workflow outcomes.

Literal populations expose fitness, parent selection, crossover, mutation, and survivor decisions.
Explicit random number generators reproduce selection without changing shared random state.
Callback arguments and zero variation rates must preserve operator inputs and evaluated work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Mapping

import numpy as np
from numpy.random import Generator, default_rng
from numpy.testing import assert_allclose, assert_array_equal

from designopt.point import (
    GeneticAlgorithmOptions,
    OptimizationProblem,
    PopulationState,
    arithmetic_crossover,
    boundary_mutation,
    genetic_algorithm,
    heuristic_crossover,
    inverse_fitness,
    normalized_fitness,
    roulette_wheel_selection,
    uniform_mutation,
    variable_exchange_crossover,
)
from designopt.point.methods.genetic_algorithm import GeneticIteration


def _problem() -> OptimizationProblem:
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


class GeneticAlgorithmLeafOperatorTests(unittest.TestCase):
    """Check genetic algorithm operators against manual values and defining invariants."""

    def test_fitness_transforms_apply_reciprocals_and_normalized_exponents(self) -> None:
        """Inverse fitness uses reciprocals. Normalized fitness applies the requested exponent."""

        assert_allclose(inverse_fitness(np.array([2.0, 4.0, 1.0])), [0.5, 0.25, 1.0])
        assert_allclose(
            normalized_fitness(np.array([2.0, 4.0, 1.0])),
            [2.0 / 3.0, 0.0, 1.0],
        )
        assert_allclose(normalized_fitness(np.array([3.0, 3.0])), [1.0, 1.0])
        assert_allclose(
            normalized_fitness(np.array([2.0, 4.0, 1.0]), exponent=2.0),
            np.array([2.0 / 3.0, 0.0, 1.0]) ** 2,
        )

    def test_crossover_operators_preserve_parent_sum_bounds_and_exchange_values(self) -> None:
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
            self.assertTrue(np.all(child >= np.minimum(parent_one, parent_two)))
            self.assertTrue(np.all(child <= np.maximum(parent_one, parent_two)))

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
        self.assertTrue(np.all((ray_ratio >= 0.0) & (ray_ratio <= 1.0)))

        exchange_one, exchange_two = variable_exchange_crossover(
            parent_one,
            parent_two,
            default_rng(19),
            fitness_one=fitness_one,
            fitness_two=fitness_two,
        )
        for child in (exchange_one, exchange_two):
            self.assertTrue(
                np.all(
                    np.isclose(child, parent_one, rtol=0.0, atol=1e-12)
                    | np.isclose(child, parent_two, rtol=0.0, atol=1e-12)
                )
            )
        assert_allclose(exchange_one + exchange_two, parent_one + parent_two)

    def test_mutations_and_selection_respect_bounds_and_parent_distinctness(self) -> None:
        """Mutations remain within bounds. Roulette selection uses distinct parents within each
        pair.
        """

        parents = np.array([[1.0, 12.0], [3.0, 14.0], [5.0, 16.0]])
        lower = np.array([0.0, 10.0])
        upper = np.array([9.0, 20.0])
        uniform = uniform_mutation(parents, lower, upper, default_rng(21))
        self.assertTrue(np.all(uniform >= lower) and np.all(uniform <= upper))
        boundary = boundary_mutation(parents, lower, upper, default_rng(22))
        changed = ~np.isclose(boundary, parents, rtol=0.0, atol=1e-12)
        assert_array_equal(np.sum(changed, axis=1), np.ones(3, dtype=np.int64))
        self.assertTrue(
            np.all(
                (
                    np.isclose(boundary, lower, rtol=0.0, atol=1e-12)
                    | np.isclose(boundary, upper, rtol=0.0, atol=1e-12)
                )[changed]
            )
        )

        selection = roulette_wheel_selection(
            np.array([1.0, 2.0, 3.0]),
            default_rng(23),
            number_of_couples=5.9,
        )
        self.assertEqual(selection.shape, (5, 2))
        self.assertTrue(np.all(selection[:, 0] != selection[:, 1]))
        self.assertTrue(np.all((selection >= 0) & (selection < 3)))
        self.assertEqual(
            roulette_wheel_selection(np.array([1.0]), default_rng(24), number_of_couples=0).shape,
            (0, 2),
        )

    def test_selection_rejects_invalid_fitness_and_couple_counts(self) -> None:
        """Nonvectors, NaN or infinite values, negatives, zero totals, and bad counts fail."""

        invalid_fitness = (
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([1.0, np.nan]),
            np.array([1.0 + 1.0j, 2.0]),
            np.array([1.0, -1.0]),
            np.array([0.0, 0.0]),
        )
        for values in invalid_fitness:
            with self.subTest(values=values), self.assertRaises(ValueError):
                roulette_wheel_selection(values, default_rng(25))
        with self.assertRaises(ValueError):
            roulette_wheel_selection(np.array([1.0]), default_rng(26), number_of_couples=1)
        for count in (-1, np.nan, np.inf, 1.0 + 1.0j):
            with self.subTest(count=count), self.assertRaises(ValueError):
                roulette_wheel_selection(
                    np.array([1.0, 2.0]),
                    default_rng(27),
                    number_of_couples=count,  # type: ignore[arg-type]
                )

    def test_explicit_generators_reproduce_roulette_selection(self) -> None:
        """Equal independent generators reproduce draws without shared random number generator
        (RNG)
        state.
        """

        fitness = np.array([1.0, 2.0, 3.0, 4.0])
        first = roulette_wheel_selection(fitness, default_rng(53), number_of_couples=6)
        second = roulette_wheel_selection(fitness, default_rng(53), number_of_couples=6)
        assert_array_equal(first, second)
        self.assertTrue(np.all((first >= 0) & (first < len(fitness))))
        self.assertTrue(np.all(first[:, 0] != first[:, 1]))


class GeneticAlgorithmWorkflowBehaviorTests(unittest.TestCase):
    """Check genetic algorithm defaults, callback options, and retained population decisions."""

    def test_default_crossover_preserves_the_fitter_parent(self) -> None:
        """The optimizer defaults to fitness-aware heuristic crossover.

        Heuristic crossover retains the fitter parent. The other child follows the parent-
        difference direction.
        """

        result = genetic_algorithm(
            _problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=4,
                crossover_rate=1.0,
                mutation_rate=0.0,
                generator=default_rng(31),
            ),
            sampling_function=_fixed_sampler,
            selection_function=_fixed_selection,
            convergence_function=_never_converged,
        )
        iteration = result.history[0]
        self.assertIsInstance(iteration, GeneticIteration)
        if not isinstance(iteration, GeneticIteration):
            self.fail("the GA must retain GeneticIteration records")
        assert_allclose(
            iteration.offspring[[0, 2]], np.array([[0.1], [0.2]]), rtol=1e-12, atol=1e-12
        )
        assert_array_equal(iteration.crossover_is_offspring, np.ones(4, dtype=np.bool_))
        assert_array_equal(iteration.mutation_is_mutated, np.zeros(4, dtype=np.bool_))
        self.assertEqual(iteration.crossover_factors.shape, (2,))
        self.assertEqual(iteration.mutation_factors.shape, (4,))
        self.assertEqual(iteration.survivor_is_new.shape, (4,))

    def test_callback_option_mappings_bind_all_four_operator_payloads(self) -> None:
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
            self.assertEqual(fitness.shape, (4,))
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
            _problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=4,
                crossover_rate=1.0,
                mutation_rate=1.0,
                generator=default_rng(32),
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
        self.assertAlmostEqual(observed["fitness"], 2.0, delta=1e-12)
        self.assertEqual(observed["selection"], 2)
        self.assertAlmostEqual(observed["crossover"], 0.25, delta=1e-12)
        self.assertAlmostEqual(observed["mutation"], 0.4, delta=1e-12)
        expected_fitness = normalized_fitness(result.initial_population_objectives, exponent=2.0)
        assert_allclose(observed["fitness_one"], expected_fitness[[0, 2]], atol=1e-12)
        assert_allclose(observed["fitness_two"], expected_fitness[[1, 3]], atol=1e-12)
        assert_allclose(result.history[0].mutated, np.full((4, 1), 0.4), rtol=1e-12, atol=1e-12)

    def test_custom_crossover_with_the_documented_signature_sets_offspring(self) -> None:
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
            _problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=4,
                crossover_rate=1.0,
                mutation_rate=0.0,
                generator=default_rng(33),
            ),
            selection_function=_fixed_selection,
            crossover_function=constant_crossover,
            sampling_function=_fixed_sampler,
            convergence_function=_never_converged,
        )
        self.assertTrue(observed)
        assert_allclose(
            np.sort(result.history[0].offspring[:, 0]), [0.3, 0.3, 0.4, 0.4], atol=1e-12
        )

    def test_callback_option_payloads_require_string_keyed_mappings(self) -> None:
        """Reject invalid callback argument containers before starting optimization."""

        with self.assertRaises(TypeError):
            genetic_algorithm(_problem(), fitness_options=42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            genetic_algorithm(
                _problem(),
                selection_options={1: "invalid"},  # type: ignore[dict-item]
            )

    def test_zero_variation_rates_skip_empty_objective_evaluations(self) -> None:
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
                generator=default_rng(34),
            ),
            sampling_function=_fixed_sampler,
            convergence_function=_never_converged,
        )
        self.assertTrue(calls)
        self.assertTrue(all(count > 0 for count in calls))
        self.assertEqual(sum(calls), 4)
        self.assertEqual(result.counts.objective, sum(calls))
        for iteration in result.history:
            assert_array_equal(iteration.crossover_is_offspring, np.zeros(4, dtype=np.bool_))
            assert_array_equal(iteration.mutation_is_mutated, np.zeros(4, dtype=np.bool_))
            assert_allclose(iteration.population, result.initial_population, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
