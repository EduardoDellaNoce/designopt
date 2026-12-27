# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check self-adaptive differential evolution against its mutation and selection rules."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    DifferentialEvolutionOptions,
    EvaluationBudget,
    OptimizationProblem,
    OptimizationStatus,
    differential_evolution,
)
from designoptpy.point.benchmarks import sphere
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration


def _sphere() -> OptimizationProblem:
    """Return a sphere problem with a random starting population."""
    return OptimizationProblem.from_bounds(sphere, np.empty((0, 2)), [-10.0] * 2, [10.0] * 2)


def test_jde_only_inherits_controls_of_successful_trials() -> None:
    """Rejected proposals cannot replace a member's mutation factor or crossover probability."""
    problem = _sphere()
    options = DifferentialEvolutionOptions(
        control="jde", retain_adaptation=True, population_size=16, max_iterations=12, rng=17
    )
    factors = np.full(16, options.mutation_factor)
    probabilities = np.full(16, options.crossover_probability)
    for step in differential_evolution(problem, options=options).history:
        assert isinstance(step, DifferentialEvolutionIteration)
        controls = step.adaptation
        assert controls is not None
        assert_array_equal(
            step.donor_vectors,
            problem.project(
                step.base_vectors + controls.mutation_factors[:, None] * step.difference_vectors
            ),
        )
        mask = step.recombination_factors < controls.crossover_probabilities[:, None]
        mask[np.arange(16), step.forced_coordinates] = True
        assert_array_equal(step.recombination_mask, mask)
        factors[step.accepted] = controls.mutation_factors[step.accepted]
        probabilities[step.accepted] = controls.crossover_probabilities[step.accepted]
        assert_array_equal(controls.member_mutation_factors, factors)
        assert_array_equal(controls.member_crossover_probabilities, probabilities)
    assert np.any(factors != options.mutation_factor)
    assert np.any(probabilities != options.crossover_probability)


def test_sade_uses_the_four_qin_strategies() -> None:
    """Each strategy uses its own donor equation and only three use binomial crossover."""
    problem = _sphere()
    options = DifferentialEvolutionOptions(
        control="sade", retain_adaptation=True, population_size=8, max_iterations=1, rng=17
    )
    step = differential_evolution(problem, options=options).history[0]
    assert isinstance(step, DifferentialEvolutionIteration)
    controls = step.adaptation
    population = step.starting_population
    assert controls is not None and controls.attraction_factors is not None
    assert population is not None and step.strategy_indices is not None
    best = population[np.argmin(sphere(population))]
    assert_array_equal(np.bincount(step.strategy_indices), [2, 2, 2, 2])
    for i, strategy in enumerate(step.strategy_indices):
        x = population[i]
        indices = step.donor_indices[i]
        assert i not in indices and len(set(indices)) == 5
        a, b, c, d, e = population[indices]
        f = controls.mutation_factors[i]
        cr = controls.crossover_probabilities[i]
        if strategy == 0:
            donor = a + f * (b - c)
        elif strategy == 1:
            donor = x + f * (best - x) + f * (a - b) + f * (c - d)
        elif strategy == 2:
            donor = a + f * (b - c) + f * (d - e)
        else:
            k = controls.attraction_factors[i]
            assert 0.0 <= k < 1.0 and np.isnan(cr)
            donor = x + k * (a - x) + f * (b - c)
            assert step.forced_coordinates[i] == -1
            assert_array_equal(step.trial_vectors[i], step.donor_vectors[i])
        assert_allclose(step.donor_vectors[i], np.clip(donor, -10.0, 10.0), atol=1e-14)
        if strategy != 3:
            assert 0.0 <= cr <= 1.0
            mask = step.recombination_factors[i] < cr
            mask[step.forced_coordinates[i]] = True
            assert_array_equal(step.recombination_mask[i], mask)


def test_sade_learns_from_the_previous_period_only() -> None:
    """Strategy success fractions and crossover medians use a rolling window of accepted trials."""
    options = DifferentialEvolutionOptions(
        control="sade",
        learning_period=2,
        retain_adaptation=True,
        population_size=8,
        max_iterations=10,
        rng=17,
    )
    attempts: list[list[int]] = []
    successes: list[list[int]] = []
    draws: list[list[FloatArray]] = []
    means = np.full(3, 0.5)
    for step in differential_evolution(_sphere(), options=options).history:
        assert isinstance(step, DifferentialEvolutionIteration)
        controls, strategies = step.adaptation, step.strategy_indices
        assert controls is not None and strategies is not None
        probabilities = np.full(4, 0.25)
        if len(attempts) >= 2:
            counts = np.sum(attempts[-2:], axis=0)
            wins = np.sum(successes[-2:], axis=0)
            rates = np.array([wins[k] / counts[k] if counts[k] else 0 for k in range(4)])
            probabilities = (rates + 0.01) / (rates.sum() + 0.04)
            for k in range(3):
                samples = np.concatenate((draws[-2][k], draws[-1][k]))
                if samples.size:
                    means[k] = np.median(samples)
        assert_allclose(controls.strategy_probabilities, probabilities)
        assert_allclose(controls.crossover_means, means)
        attempts.append([int(np.sum(strategies == k)) for k in range(4)])
        accepted = strategies[step.accepted]
        successes.append([int(np.sum(accepted == k)) for k in range(4)])
        cr = controls.crossover_probabilities[step.accepted]
        draws.append([cr[accepted == k] for k in range(3)])
        assert_array_equal(controls.strategy_attempts, attempts[-2:])
        assert_array_equal(controls.strategy_successes, successes[-2:])


@pytest.mark.parametrize("control", ["jde", "sade"])
def test_adaptation_is_independent_of_history_and_stops_at_the_budget(
    control: Literal["jde", "sade"],
) -> None:
    """A thinned run repeats a seeded search and a denied generation changes no member."""
    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Check the bounds of each batch and count the observed designs."""
        nonlocal rows
        assert np.all(np.abs(points) <= 10.0)
        rows += len(points)
        return sphere(points)

    problem = replace(_sphere(), objective=objective)
    options = DifferentialEvolutionOptions(
        control=control,
        learning_period=2 if control == "sade" else 50,
        population_size=8,
        rng=17,
    )
    result = differential_evolution(problem, options=options)
    assert result.objective_value < 1e-5
    assert result.counts.objective == rows
    assert result.history[-1].adaptation is None
    thinned = replace(options, retain_adaptation=True, history_stride=3, history_limit=1)
    replay = differential_evolution(problem, options=thinned)
    assert_array_equal(replay.final_population, result.final_population)
    assert replay.counts == result.counts
    rows = 0
    limited = replace(problem, evaluation_budget=EvaluationBudget(total=options.population_size))
    denied = differential_evolution(limited, options=options)
    assert denied.status == OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.counts.objective == rows == options.population_size
    assert not denied.history
    assert_array_equal(denied.initial_population, denied.final_population)


def test_invalid_adaptation_options_name_the_field() -> None:
    """Incompatible controls and undersized SaDE populations fail before sampling."""
    with pytest.raises(ValueError, match="control"):
        DifferentialEvolutionOptions(control="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="population_size"):
        DifferentialEvolutionOptions(control="sade", population_size=5)
    with pytest.raises(ValueError, match="learning_period"):
        DifferentialEvolutionOptions(control="sade", learning_period=0)
    with pytest.raises(ValueError, match="mutation_factor"):
        DifferentialEvolutionOptions(control="sade", mutation_factor=0.4)
    with pytest.raises(TypeError, match="retain_adaptation"):
        DifferentialEvolutionOptions(retain_adaptation=1)  # type: ignore[arg-type]
