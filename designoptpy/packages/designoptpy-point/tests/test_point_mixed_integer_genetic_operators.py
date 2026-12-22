# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the mixed-integer operators of Deep et al. (2009), doi:10.1016/j.amc.2009.02.044."""

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    GeneticAlgorithmOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    genetic_algorithm,
    laplace_crossover,
    power_mutation,
)
from designoptpy.point.methods.genetic_algorithm import GeneticIteration


def test_laplace_shifts_both_parents_by_the_same_scaled_draw() -> None:
    """The displacement depends on absolute separation and the variable type."""
    first = np.array([[1.0, -2.0, 3.0]])
    second = np.array([[-3.0, 1.0, 3.0]])
    children = laplace_crossover(
        first, second, default_rng(3), integer_variables=[1], truncate=False
    )
    shift = default_rng(3).laplace(0.0, [0.15, 0.35, 0.15]) * [4, 3, 0]
    assert_allclose(children[0], first + shift)
    assert_allclose(children[1], second + shift)


def test_power_mutation_uses_the_distance_ratio_and_preserves_fixed_bounds() -> None:
    """The ratio of distances selects the bound independently of the power draw."""
    parents = np.array([[0.1, 0.4, 0.6, 1.0, 2.0]])
    lower = np.array([0.0, 0.0, 0.0, 0.0, 2.0])
    upper = np.array([1.0, 1.0, 1.0, 1.0, 2.0])
    children = power_mutation(parents, lower, upper, default_rng(4), exponent=2.0)
    rng = default_rng(4)
    fraction = rng.random(5) ** 2
    ratio = np.array([1 / 9, 2 / 3, 1.5, np.inf, np.inf])
    target = np.where(ratio < rng.random(5), lower, upper)
    assert_allclose(children, (1 - fraction) * parents + fraction * target)


def test_truncation_chooses_either_neighbor_with_equal_probability() -> None:
    """A small negative fraction can reach either integer, even after a tiny power step."""
    parents = np.full((4096, 1), -0.01)
    children = power_mutation(
        parents, np.array([-1.0]), np.array([0.0]), default_rng(7), integer_variables=[0]
    )
    assert np.all((children == -1) | (children == 0))
    assert np.mean(children) == pytest.approx(-0.5, abs=0.04)


def test_mixed_binary_problem_one() -> None:
    """Appendix problem 1 reaches (0.5, 1) with objective 2 after one truncation per proposal."""
    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Check the evaluated domain and count callback rows."""
        nonlocal rows
        rows += len(points)
        assert np.all(problem.domain_contains(points))
        return 2 * points[:, 0] + points[:, 1]

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 2)),
        [0, 0],
        [1.6, 1],
        integer_variables=[1],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.column_stack(
                (1.25 - x[:, 0] ** 2 - x[:, 1], x[:, 0] + x[:, 1] - 1.6)
            ),
            tolerance=0.0,
        ),
    )
    options = GeneticAlgorithmOptions(
        crossover="laplace",
        mutation="power",
        population_size=30,
        max_iterations=60,
        objective_threshold=2.00001,
        rng=4,
    )
    result = genetic_algorithm(problem, options=options)
    first = result.history[0]
    assert isinstance(first, GeneticIteration)
    assert np.any((first.offspring[:, 1] > 0) & (first.offspring[:, 1] < 1))
    assert np.all(problem.domain_contains(first.mutated))
    assert result.feasible and result.status == OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.counts.objective == rows
    assert_allclose(result.point, [0.5, 1], atol=5e-6)
    assert result.objective_value == pytest.approx(2, abs=1e-5)


def test_integer_quadratic_problem_five() -> None:
    """Appendix problem 5 reaches the integer minimizer (2, 0, 5) with objective -68."""

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the quadratic cost of the three integer variables."""
        x, y, z = points.T
        return x**2 + x * y + 2 * y**2 - 6 * x - 2 * y - 12 * z

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 3)),
        [0] * 3,
        [10] * 3,
        integer_variables=[0, 1, 2],
        constraints=NonlinearConstraints(
            inequality=lambda x: np.column_stack(
                (2 * x[:, 0] ** 2 + x[:, 1] ** 2 - 15, -x[:, 0] + 2 * x[:, 1] + x[:, 2] - 3)
            )
        ),
    )
    options = GeneticAlgorithmOptions(
        crossover="laplace",
        mutation="power",
        population_size=30,
        max_iterations=30,
        objective_threshold=-68,
        rng=4,
    )
    result = genetic_algorithm(problem, options=options)
    assert result.feasible and result.status == OptimizationStatus.OBJECTIVE_THRESHOLD
    assert_array_equal(result.point, [2, 0, 5])
    assert result.objective_value == -68


def test_genetic_operator_choices_reject_unknown_names() -> None:
    """Invalid operators fail before initialization."""
    with pytest.raises(ValueError, match="crossover"):
        GeneticAlgorithmOptions(crossover="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutation"):
        GeneticAlgorithmOptions(mutation="unknown")  # type: ignore[arg-type]
