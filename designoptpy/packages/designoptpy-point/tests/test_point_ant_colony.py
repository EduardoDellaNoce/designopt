# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check rank sampling, archive updates and observation accounting in ant colony search."""

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import branin, sphere
from designoptpy.point.evaluation import EvaluationOptions, logarithmic_barrier
from designoptpy.point.methods.ant_colony import (
    AntColonyIteration,
    AntColonyOptions,
    ant_colony,
)
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_branin_minimum_has_no_optimality_certificate() -> None:
    """Reaching a Branin minimum does not turn the generation limit into a success."""
    problem = OptimizationProblem.from_bounds(branin, [0, 0], [-5, 0], [10, 15])
    result = ant_colony(problem, options=AntColonyOptions(rng=7, history_limit=1))
    assert result.objective_value == pytest.approx(5 / (4 * np.pi), abs=1e-7)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success and result.budget_exhausted


@pytest.mark.parametrize("rotate", [False, True])
def test_gaussian_widths_follow_the_chosen_archive_member(rotate: bool) -> None:
    """Each ant uses one ranked center and excludes itself from every mean distance."""
    problem = OptimizationProblem.from_bounds(
        sphere, [[1, 4, 8], [0, 4, 1], [1, 4, 6]], [0, 4, 0], [1, 4, 8]
    )
    options = AntColonyOptions(
        archive_size=3, ants=5, q=1 / 3, xi=3, rotate=rotate, rng=3, max_iterations=1
    )
    result = ant_colony(problem, options=options)
    step = result.history[0]
    assert isinstance(step, AntColonyIteration)
    weights = np.exp([0, -0.5, -2])
    np.testing.assert_allclose(step.rank_probabilities, weights / weights.sum())
    assert not step.standard_deviations.flags.writeable
    assert np.all(problem.bounds.contains(step.trials))
    assert step.starting_population is not None
    archive = step.starting_population[:, [0, 2]] / [1, 8]
    for i, center in enumerate(step.center_indices):
        offsets = archive - archive[center]
        if rotate:
            assert step.directions is not None
            basis = step.directions[i]
            np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-14)
            offsets = offsets @ basis.T
        else:
            assert step.directions is None
        expected = options.xi * np.abs(np.delete(offsets, center, axis=0)).mean(axis=0)
        np.testing.assert_allclose(step.standard_deviations[i], expected)
    combined = np.vstack((step.starting_population, step.trials))
    np.testing.assert_allclose(step.population_objectives, np.sort(sphere(combined))[:3])
    replay = ant_colony(problem, options=options)
    np.testing.assert_array_equal(replay.final_population, result.final_population)


def test_partial_generation_keeps_the_accepted_constraint_observation() -> None:
    """Repeated designs with different witnesses keep the first feasible observation on a tie."""
    batches: list[int] = []

    def constraint(points: FloatArray) -> FloatArray:
        np.testing.assert_array_equal(points, np.full_like(points, 0.5))
        batches.append(len(points))
        return np.full(len(points), [1.0, -0.2, -0.1][len(batches) - 1])

    problem = OptimizationProblem.from_bounds(
        sphere,
        [[0.5], [0.5]],
        [-1e16],
        [1e16],
        constraints=NonlinearConstraints(inequality=constraint),
        evaluation_budget=EvaluationBudget(total=11),
    )
    options = AntColonyOptions(archive_size=2, ants=2, rng=4, retain_evaluations=True)
    result = ant_colony(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert batches == [2, 2, 1]
    assert result.counts.objective == result.counts.constraints == 5
    assert result.counts.objective_batches == result.counts.constraint_batches == 3
    assert result.problem is problem and result.feasible
    assert result.final_constraints is not None and result.final_evaluation is not None
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-0.2]])
    assert result.final_evaluation.objective == result.objective_value
    denied = ant_colony(problem, options=replace(options, max_evaluations=0))
    assert denied.counts.objective == denied.counts.constraints == 0
    assert np.isnan(denied.objective_value) and denied.feasible is None
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS


def test_callback_sees_each_generation_despite_thinning() -> None:
    """A callback stops at a generation that the stride alone would discard."""
    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        seen.append(record.iteration)
        return record.iteration == 3

    problem = OptimizationProblem.from_bounds(sphere, np.empty((0, 1)), [-1], [1])
    options = AntColonyOptions(
        archive_size=4, ants=2, rng=2, stop_callback=stop, history_stride=2, history_limit=1
    )
    result = ant_colony(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and seen == [1, 2, 3]
    assert [record.iteration for record in result.history] == [3]
    assert result.n_iterations == 3


def test_fixed_box_evaluates_only_one_design() -> None:
    """A completed fixed sweep has no success claim and respects an exact budget limit."""
    problem = OptimizationProblem.from_bounds(sphere, [1], [1], [1])
    result = ant_colony(problem)
    assert result.counts.objective == 1 and result.n_iterations == 0
    assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED
    assert not result.success and not result.budget_exhausted
    limited = ant_colony(problem, options=AntColonyOptions(max_evaluations=1))
    assert limited.status is OptimizationStatus.MAX_EVALUATIONS


def test_unavailable_merits_do_not_supply_a_ranked_center() -> None:
    """A barrier with no interior observation cannot start the Gaussian mixture."""
    problem = OptimizationProblem.from_bounds(
        sphere,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda points: np.zeros(len(points))),
    )
    options = AntColonyOptions(
        rng=3,
        archive_size=3,
        constraint_selection="scalar-merit",
        evaluation=EvaluationOptions(penalty_constant=1, inequality_barrier=logarithmic_barrier),
    )
    result = ant_colony(problem, options=options)
    assert result.n_iterations == 0 and result.objective_value == np.inf
    assert result.status is OptimizationStatus.NO_FINITE_CANDIDATE and not result.success


def test_sampling_requires_other_members_and_positive_scales() -> None:
    """Undefined mean distances and nonpositive or infinite scales fail before sampling."""
    with pytest.raises(ValueError, match="archive_size"):
        AntColonyOptions(archive_size=1)
    with pytest.raises(ValueError, match="q"):
        AntColonyOptions(q=0)
    with pytest.raises(ValueError, match="xi"):
        AntColonyOptions(xi=np.inf)
