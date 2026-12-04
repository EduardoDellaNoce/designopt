"""Protect native genetic operator mathematics, explicit random streams, and callback composition."""

import unittest

import numpy as np

from designoptrs import (
    DesignBox, arithmetic_crossover, boundary_mutation, heuristic_crossover,
    inverse_fitness, normalized_fitness, optimize_population_domain,
    roulette_wheel_selection, uniform_mutation, variable_exchange_crossover,
)
from designoptrs.contracts import FloatArray


class NativeGeneticOperatorBehavior(unittest.TestCase):
    """Check public genetic outputs without treating variation as an optimization certificate."""

    def test_fitness_and_weighted_pairs_retain_safe_weights_distinct_indices_and_seed_replay(self) -> None:
        """Fitness scaling stays finite at extreme objectives, and weighted pairs keep distinct indices and replay by seed."""
        np.testing.assert_allclose(normalized_fitness([-1e308, 0.0, 1e308]), [1.0, 0.5, 0.0])
        np.testing.assert_array_equal(normalized_fitness([7.0, 7.0]), [1.0, 1.0])
        np.testing.assert_allclose(inverse_fitness([1e-310, 2e-310]), [1.0, 0.5])
        np.testing.assert_array_equal(normalized_fitness([2.0, np.inf, 1.0], exponent=0.0), [1.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            inverse_fitness([-2.0, -0.0, 0.0, 2.0])
        first = roulette_wheel_selection([0.0, 1.0], pairs=8, seed=17)
        self.assertEqual(first, roulette_wheel_selection([0.0, 1.0], pairs=8, seed=17))
        self.assertEqual(first, [(1, 0)] * 8)
        self.assertEqual(len(roulette_wheel_selection([1.0, 2.0, 3.0], seed=9)), 1)
        with self.assertRaises(ValueError):
            roulette_wheel_selection([-1.0, 1.0])
        with self.assertRaises(TypeError):
            roulette_wheel_selection([1.0, 1.0], pairs=True)
        with self.assertRaises(TypeError):
            normalized_fitness([1.0, 2.0], exponent=True)

    def test_crossover_and_mutation_preserve_native_shape_copy_and_geometric_contracts(self) -> None:
        """Complementary averages, coordinate exchange, extrapolation, and bounded replacements retain distinct behavior."""
        one = np.array([[0.1, 0.2], [0.3, 0.4]])
        two = np.array([[0.7, 0.8], [0.9, 1.0]])
        first, second = arithmetic_crossover(one, two, seed=19)
        np.testing.assert_allclose(first + second, one + two)
        self.assertTrue(np.all((first >= one) & (first <= two)))
        repeated, _ = arithmetic_crossover(one, two, seed=19)
        np.testing.assert_array_equal(first, repeated)
        exchanged, complement = variable_exchange_crossover(one, two, seed=2)
        self.assertTrue(np.all((exchanged == one) | (exchanged == two)))
        np.testing.assert_array_equal(exchanged + complement, one + two)
        fitter, extrapolated = heuristic_crossover(one, two, [2.0, 1.0], [1.0, 2.0], seed=3)
        np.testing.assert_array_equal(fitter, [one[0], two[1]])
        self.assertTrue(np.all(extrapolated[0] <= one[0]))
        self.assertTrue(np.all(extrapolated[1] >= two[1]))
        parents = np.array([[0.2, 2.0], [0.8, 2.0]])
        bounds = DesignBox([0.0, 2.0], [1.0, 2.0])
        for changed in (uniform_mutation(parents, bounds, seed=7), boundary_mutation(parents, bounds, seed=7)):
            self.assertEqual(changed.shape, parents.shape)
            self.assertTrue(np.all(bounds.contains(changed)))
            self.assertTrue(np.all(np.sum(changed != parents, axis=1) <= 1))
            changed[:] = 999.0
        np.testing.assert_array_equal(parents, [[0.2, 2.0], [0.8, 2.0]])
        empty, other = arithmetic_crossover(np.empty((0, 2)), np.empty((0, 2)))
        self.assertEqual((empty.shape, other.shape), ((0, 2), (0, 2)))
        with self.assertRaises(TypeError):
            boundary_mutation(parents, bounds, seed=True)

    def test_native_operator_adapters_compose_with_counted_genetic_workflows(self) -> None:
        """Captured hook adapters use native stream seeds while the enclosing solver retains actual model counts."""
        calls = 0
        selections = 0

        def scalar(point: FloatArray) -> float:
            """Count the original bounded quadratic callback."""
            nonlocal calls
            calls += 1
            return float((point[0] - 0.25) ** 2)

        def fitness(objectives: list[float | None]) -> list[float]:
            """Forward complete finite fixture observations to the native fitness utility."""
            values = [value for value in objectives if value is not None]
            self.assertEqual(len(values), len(objectives))
            return [float(value) for value in normalized_fitness(values)]

        def selection(weights: list[float], count: int, seed: int) -> list[tuple[int, int]]:
            """Forward the enclosing native stream seed to distinct weighted native parent selection."""
            nonlocal selections
            selections += 1
            return roulette_wheel_selection(weights, pairs=count, seed=seed)

        result = optimize_population_domain("genetic-algorithm", scalar, DesignBox([0.0], [1.0]),
            initial=[[0.1], [0.4], [0.7], [0.9]], seed=91,
            options={"population": {"population_size": 4, "max_iterations": 2, "population_tolerance": None}},
            operators={"fitness": fitness, "selection": selection})
        self.assertGreater(selections, 0)
        self.assertEqual(result["counts"]["objective"], calls)
        self.assertTrue(result["feasible"])
        self.assertEqual(result["status"], "max_iterations")
        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
