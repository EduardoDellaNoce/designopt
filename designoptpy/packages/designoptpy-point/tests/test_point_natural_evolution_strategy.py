# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Natural evolution strategies on bounded and constrained problems."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from scipy.linalg import expm

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import sphere
from designoptpy.point.evaluation import EvaluationOptions, logarithmic_barrier
from designoptpy.point.methods.natural_evolution_strategy import (
    NaturalEvolutionStrategyIteration,
    NaturalEvolutionStrategyOptions,
    natural_evolution_strategy,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("covariance", ["full", "separable"])
def test_natural_gradient_update(covariance: Literal["full", "separable"]) -> None:
    """Match Wierstra et al. (2014), Algorithms 5 and 6, across successive updates."""
    problem = OptimizationProblem.from_bounds(sphere, [1, -1], [-2, -2], [2, 2])
    options = NaturalEvolutionStrategyOptions(
        covariance=covariance, rng=3, population_size=4, max_iterations=3
    )
    result = natural_evolution_strategy(problem, options=options)
    mean = np.array([0.75, 0.25])
    factor = options.initial_step_size * np.eye(2)
    weights = np.array([np.log(3), np.log(1.5), 0.0, 0.0])
    utilities = weights / np.sum(weights) - 0.25
    assert len(result.history) == 3
    for record in result.history:
        assert isinstance(record, NaturalEvolutionStrategyIteration)
        draws = record.natural_samples
        samples = mean + draws @ factor.T
        mirrored = 1 - np.abs(samples % 2 - 1)
        np.testing.assert_allclose(record.population, -2 + 4 * mirrored)
        order = np.argsort(record.population_objectives)
        np.testing.assert_allclose(record.utilities[order], utilities)
        ranked = draws[order]
        mean += factor @ (utilities @ ranked)
        np.testing.assert_allclose(record.mean, mean)
        gradient = np.einsum("i,ij,ik->jk", utilities, ranked, ranked)
        rate = (3 + np.log(2)) / (5 * np.sqrt(2))
        if covariance == "full":
            # The scale and shape rates coincide, so a single exponential suffices.
            factor = factor @ expm(0.5 * rate * 1.5 * gradient)
            assert np.linalg.det(record.shape_factor) == pytest.approx(1.0)
            expected = factor
        else:
            factor = factor @ np.diag(np.exp(0.5 * rate * np.diag(gradient)))
            expected = np.diag(factor)
        np.testing.assert_allclose(record.step_size * record.shape_factor, expected)


@pytest.mark.parametrize("covariance", ["full", "separable"])
def test_seeded_sphere_search(covariance: Literal["full", "separable"]) -> None:
    """Both variants approach the Sphere minimum without certifying it."""
    problem = OptimizationProblem.from_bounds(sphere, [1, 0, -1], [-2, 0, -2], [2, 0, 2])
    options = NaturalEvolutionStrategyOptions(covariance=covariance, rng=5, max_iterations=140)
    result = natural_evolution_strategy(problem, options=options)
    repeat = natural_evolution_strategy(problem, options=options)
    np.testing.assert_array_equal(result.final_population, repeat.final_population)
    assert result.objective_value < 1e-8
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.budget_exhausted and not result.success
    for record in result.history:
        assert isinstance(record, NaturalEvolutionStrategyIteration)
        np.testing.assert_array_equal(record.free_indices, [0, 2])
        assert np.all(problem.bounds.contains(record.population))


def test_constraint_observation_survives_a_budget_stop() -> None:
    """A denied generation keeps the feasible observation without a second constraint query."""
    batches: list[int] = []

    def inequality(points: FloatArray) -> FloatArray:
        """Only the second row in the first generation is feasible."""
        batches.append(len(points))
        residuals = np.ones(len(points))
        if len(batches) == 2:
            residuals[1] = -0.5
        return residuals

    problem = OptimizationProblem.from_bounds(
        sphere,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=17),
    )
    options = NaturalEvolutionStrategyOptions(rng=5, population_size=4, retain_evaluations=True)
    result = natural_evolution_strategy(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert batches == [1, 4]
    assert result.counts.objective == result.counts.constraints == sum(batches)
    assert result.counts.objective_batches == len(batches)
    np.testing.assert_array_equal(result.point, result.final_population[1])
    assert result.final_constraints is not None and result.feasible is True
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-0.5]])
    assert result.final_evaluation is not None
    assert result.final_evaluation.objective == result.objective_value


def test_rejected_generation_keeps_the_initial_observation() -> None:
    """A barrier that rejects all offspring leaves the finite incumbent in place."""
    problem = OptimizationProblem.from_bounds(
        sphere,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] ** 2 - 1e-12),
    )
    options = NaturalEvolutionStrategyOptions(
        rng=5,
        constraint_selection="scalar-merit",
        evaluation=EvaluationOptions(penalty_constant=1, inequality_barrier=logarithmic_barrier),
    )
    result = natural_evolution_strategy(problem, options=options)
    assert result.status is OptimizationStatus.NO_FINITE_CANDIDATE and not result.success
    assert np.all(np.isposinf(result.final_population_objectives))
    assert np.isfinite(result.objective_value) and result.feasible
    np.testing.assert_array_equal(result.point, [0])


def test_tied_ranks_and_thinned_history() -> None:
    """A flat objective leaves the distribution unchanged and callbacks see every generation."""
    observed: list[int] = []

    def stop(iteration: IterationRecord) -> bool:
        """Stop after three generations."""
        observed.append(iteration.iteration)
        return iteration.iteration == 3

    problem = OptimizationProblem.from_bounds(lambda x: np.ones(len(x)), [0], [-1], [1])
    options = NaturalEvolutionStrategyOptions(rng=0, stop_callback=stop, history_stride=5)
    result = natural_evolution_strategy(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED
    assert observed == [1, 2, 3]
    assert [record.iteration for record in result.history] == [1, 3]
    last = result.history[-1]
    assert isinstance(last, NaturalEvolutionStrategyIteration)
    np.testing.assert_array_equal(last.utilities, np.zeros(4))
    np.testing.assert_array_equal(last.mean, [0.5])
    assert last.step_size == options.initial_step_size
    assert not last.shape_factor.flags.writeable


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_fixed_box_limit(limit: int) -> None:
    """Only an evaluation below the cap completes the fixed box sweep."""
    problem = OptimizationProblem.from_bounds(sphere, [1], [1], [1])
    options = NaturalEvolutionStrategyOptions(max_evaluations=limit)
    result = natural_evolution_strategy(problem, options=options)
    assert result.counts.objective == min(limit, 1)
    assert result.n_iterations == 0 and not result.success
    if limit == 0:
        assert np.isnan(result.objective_value) and result.feasible is None
    if limit < 2:
        assert result.status is OptimizationStatus.MAX_EVALUATIONS
    else:
        assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED
        assert not result.budget_exhausted


def test_invalid_distribution_controls() -> None:
    """Reject an unknown covariance, a single rank and an infinite scale."""
    with pytest.raises(ValueError, match="covariance"):
        NaturalEvolutionStrategyOptions(covariance="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="population_size"):
        NaturalEvolutionStrategyOptions(population_size=1)
    with pytest.raises(ValueError, match="initial_step_size"):
        NaturalEvolutionStrategyOptions(initial_step_size=np.inf)
