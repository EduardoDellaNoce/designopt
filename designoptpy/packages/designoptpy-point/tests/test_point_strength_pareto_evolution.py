# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check strength Pareto evolution, archive selection and qualification."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import pareto_reference_front, zdt
from designoptpy.point.methods.multiobjective import nondominated_mask
from designoptpy.point.methods.strength_pareto_evolution import (
    StrengthParetoEvolutionIteration,
    StrengthParetoEvolutionOptions,
    strength_pareto_evolution,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def _tradeoff(points: FloatArray) -> FloatArray:
    """Make every distinct design on the line a different tradeoff."""
    return np.column_stack((points[:, 0], -points[:, 0]))


def test_truncation_compares_later_neighbors_and_updates_after_each_removal() -> None:
    """Stale distances or a single neighbor rank remove a different pair."""
    # Rows 1, 3 and 4 tie on the first three distances. The fourth removes
    # design 3. Design 4 then loses its closest neighbor, so design 1 goes next.
    problem = OptimizationProblem.from_bounds(_tradeoff, [[0], [1], [3], [4], [6], [8]], [0], [8])
    options = StrengthParetoEvolutionOptions(population_size=6, archive_size=4, max_iterations=0)
    result = strength_pareto_evolution(problem, options=options)
    assert_array_equal(np.sort(result.pareto_designs[:, 0]), [0, 4, 6, 8])
    assert result.n_iterations == 0


def test_fitness_fills_the_archive_and_only_its_members_reproduce() -> None:
    """Dominated parents fill vacancies but must stay out of the reported front."""
    # Only (0, 0) dominates (1, 3) and (4, 1). The farther second neighbor
    # gives (4, 1) the lower density and the last archive slot.
    problem = OptimizationProblem.from_bounds(
        lambda x: x, [[0, 0], [1, 3], [4, 1], [2, 4], [3, 5]], [0, 0], [4, 5]
    )
    options = StrengthParetoEvolutionOptions(
        population_size=5,
        archive_size=2,
        crossover_rate=0,
        mutation_rate=0,
        retain_pool=True,
        max_iterations=1,
        rng=3,
    )
    result = strength_pareto_evolution(problem, options=options)
    step = result.history[0]
    assert isinstance(step, StrengthParetoEvolutionIteration)
    assert step.pool_objectives is not None
    assert_array_equal(step.pool_objectives[:2], [[0, 0], [4, 1]])
    assert all(tuple(x) in {(0, 0), (4, 1)} for x in step.offspring)
    # Each copy of (0, 0) dominates every copy of (4, 1).
    best = step.pool_objectives[:, 0] == 0
    count = int(best.sum())
    assert_array_equal(step.strength, np.where(best, 7 - count, 0))
    assert_array_equal(step.raw_fitness, np.where(best, 0, count * (7 - count)))
    copies = np.where(best, count, 7 - count)
    assert_allclose(step.density, np.where(copies >= 3, 0.5, 1 / (2 + np.sqrt(17))))
    assert_array_equal(step.population_objectives, step.pool_objectives[step.selected_indices])
    assert_array_equal(result.pareto_designs, [[0, 0]])
    assert not step.raw_fitness.flags.writeable


def test_front_tracks_the_zitzler_deb_thiele_reference_with_a_seed() -> None:
    """The archive must retain both extremes and find interior tradeoffs on ZDT1."""
    problem = OptimizationProblem.from_bounds(zdt, [[0, 0], [1, 0]], [0, 0], [1, 1])
    options = StrengthParetoEvolutionOptions(
        population_size=24,
        archive_size=12,
        max_iterations=30,
        rng=71,
    )
    result = strength_pareto_evolution(problem, options=options)
    replay = strength_pareto_evolution(problem, options=options)
    assert_array_equal(result.pareto_designs, replay.pareto_designs)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success and result.feasible
    assert result.counts.objective == 31 * 24
    assert result.counts.objective_batches == 31
    assert np.all(nondominated_mask(result.pareto_objectives))
    positions = result.pareto_designs[:, :1]
    assert positions.min() == 0 and positions.max() == 1
    assert np.any((positions > 0.3) & (positions < 0.7))
    assert_allclose(result.pareto_objectives, pareto_reference_front("ZDT1", positions), atol=1e-3)


def test_recheck_filters_the_front_and_preserves_the_original_constraints() -> None:
    """A changed feasibility verdict must leave the mating observations intact."""
    batches: list[int] = []

    def inequality(points: FloatArray) -> FloatArray:
        batches.append(len(points))
        return points[:, 0] - (1.25 if len(batches) == 1 else 0.25)

    problem = OptimizationProblem.from_bounds(
        _tradeoff,
        [[0.1], [1.3], [2.4], [3.0]],
        [0],
        [3],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=inequality, tolerance=0.75),
    )
    options = StrengthParetoEvolutionOptions(population_size=4, max_iterations=0)
    result = strength_pareto_evolution(problem, options=options)
    assert batches == [4, 3]
    assert result.counts.constraints == sum(batches)
    assert result.final_population_constraints is not None
    assert_array_equal(
        result.final_population_constraints.inequality, result.final_population - 1.25
    )
    assert_array_equal(np.sort(result.pareto_designs[:, 0]), [0, 1])
    assert result.constraint_violation == 0.75


def test_budget_denials_preserve_the_last_complete_archive_and_loop_status() -> None:
    """A denied initial batch or final check must not imply feasibility."""
    problem = OptimizationProblem.from_bounds(
        _tradeoff,
        [[0], [1]],
        [0],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: -x),
        evaluation_budget=EvaluationBudget(total=4),
    )
    options = StrengthParetoEvolutionOptions(
        population_size=2, max_iterations=0, max_evaluations=0, rng=3
    )
    empty = strength_pareto_evolution(problem, options=options)
    assert empty.counts.objective == empty.counts.constraints == 0
    assert empty.final_population_objectives.shape == (2, 0)
    assert empty.feasible is None and empty.status is OptimizationStatus.MAX_EVALUATIONS
    limited = strength_pareto_evolution(problem, options=replace(options, max_evaluations=5))
    assert limited.counts.objective == limited.counts.constraints == 2
    assert limited.status is OptimizationStatus.MAX_EVALUATIONS
    assert limited.solver_status is OptimizationStatus.MAX_ITERATIONS
    assert not limited.success and limited.feasible is None
    assert len(limited.pareto_designs) == 2
    interrupted = strength_pareto_evolution(
        replace(problem, constraints=None),
        options=replace(options, max_evaluations=4, max_iterations=3),
    )
    assert interrupted.status is OptimizationStatus.MAX_EVALUATIONS
    assert interrupted.n_iterations == 1
    assert_array_equal(interrupted.final_population, interrupted.history[-1].population)


def test_callback_sees_each_generation_even_with_thinned_history() -> None:
    """An empty feasible front must preserve the callback stop."""
    generations: list[int] = []

    def stop(step: StrengthParetoEvolutionIteration) -> bool:
        generations.append(step.iteration)
        return step.iteration == 4

    problem = OptimizationProblem.from_bounds(
        _tradeoff, [0], [0], [1], constraints=NonlinearConstraints(inequality=lambda x: x + 1)
    )
    options = StrengthParetoEvolutionOptions(
        population_size=4,
        archive_size=2,
        history_stride=3,
        history_limit=2,
        rng=2,
        stop_callback=stop,
    )
    result = strength_pareto_evolution(problem, options=options)
    assert generations == [1, 2, 3, 4]
    assert [step.iteration for step in result.history] == [3, 4]
    assert result.pareto_objectives.shape == (0, 2)
    assert result.status is OptimizationStatus.STOPPED and result.feasible is False


def test_invalid_capacity_and_unrepresentable_distances_are_rejected() -> None:
    """An oversized archive or infinite distance must not enter parent selection."""
    with pytest.raises(ValueError, match="archive_size"):
        StrengthParetoEvolutionOptions(population_size=2, archive_size=3)
    problem = OptimizationProblem.from_bounds(
        lambda x: _tradeoff(x) * 1e308, [[-1], [1]], [-1], [1]
    )
    with pytest.raises(ValueError, match="distances"):
        strength_pareto_evolution(
            problem, options=StrengthParetoEvolutionOptions(population_size=2)
        )
