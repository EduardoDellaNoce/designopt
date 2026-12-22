# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reference-point preference and clearing in Pareto search."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    ParetoSearchOptions,
    pareto_search,
)
from designoptpy.point.problem import EvaluationBudget


def _fixed_front(front: FloatArray) -> OptimizationProblem:
    """Supply the first four objective rows for the parents and the rest for offspring."""
    batches = iter((front[:4], front[4:]))
    return OptimizationProblem.from_bounds(lambda x: next(batches), [[0.0]], [0.0], [1.0])


def test_best_distance_rank_favors_each_point_regardless_of_objective_units() -> None:
    """A distant aspiration point competes equally with a nearby one after scaling."""
    # On (x, 1-x), the closest members have x=1/4 and x=1 respectively.
    # The next closest members have x=1/8 and x=7/8. The third column is constant.
    x = np.array([0, 0.125, 0.25, 0.5, 0.625, 0.875, 1])
    front = np.column_stack((x, 1 - x, np.ones_like(x)))
    for scale in (np.ones(3), np.array([128, 0.125, 1])):
        values = front * scale
        problem = _fixed_front(values)
        points = np.array([[0, 0.5, 0], [2, -1, 1]]) * scale
        options = ParetoSearchOptions(
            population_size=4,
            offspring_size=3,
            survival="reference-points",
            aspiration_points=points,
            rng=2,
            stop_callback=lambda record: record.preference_ranks is not None,
        )
        points[:] = 0
        result = pareto_search(problem, options=options)
        assert result.status is OptimizationStatus.STOPPED and not result.success
        assert result.counts.objective == 7
        assert_array_equal(result.pareto_objectives, values)
        record = result.history[0]
        assert record.preference_ranks is not None and not record.preference_ranks.flags.writeable
        assert_array_equal(record.preference_ranks, [1, 1, 2, 2])
        assert_array_equal(record.population_objectives, values[[2, 6, 1, 5]])
        assert record.cleared is not None and not record.cleared.any()
        assert record.niche_indices is None


def test_distant_aspiration_point_preserves_the_order_of_close_distances() -> None:
    """A large common distance must not hide the preference for the closest offspring."""
    x = np.linspace(0, 1, 5)
    options = ParetoSearchOptions(
        population_size=4,
        offspring_size=1,
        max_iterations=1,
        survival="reference-points",
        aspiration_points=np.array([[1e16, 0]]),
        epsilon=0,
        rng=2,
    )
    record = pareto_search(_fixed_front(np.column_stack((x, 1 - x))), options=options).history[0]
    assert_array_equal(record.preference_ranks, [1, 2, 3, 4])
    assert_array_equal(record.population_objectives[:, 0], [1, 0.75, 0.5, 0.25])


def test_clearing_uses_inclusive_manhattan_radius_and_fills_remaining_places() -> None:
    """Clearing keeps one random representative per group before reusing a neighbor."""
    # First pair at distance 1/2, second pair at 1/4. The gaps between
    # groups are 5/8 in Manhattan distance but less than 1/2 in Euclidean distance.
    x = np.array([0, 0.25, 0.5625, 0.6875, 1])
    front = np.column_stack((x, 1 - x))
    representatives: set[float] = set()
    for seed in range(8):
        problem = _fixed_front(front)
        options = ParetoSearchOptions(
            population_size=4,
            offspring_size=1,
            max_iterations=1,
            survival="reference-points",
            aspiration_points=np.array([[0, 1]]),
            epsilon=0.5,
            rng=seed,
        )
        record = pareto_search(problem, options=options).history[0]
        assert record.cleared is not None and not record.cleared.flags.writeable
        assert_array_equal(record.cleared, [False, False, False, True])
        survivors = record.population_objectives[:, 0]
        assert set(survivors[[0, 3]]) == {0, 0.25}
        assert survivors[1] in (0.5625, 0.6875)
        assert survivors[2] == 1
        representatives.add(survivors[0])
    assert representatives == {0, 0.25}


def test_cleared_feasible_rows_precede_infeasible_rows_and_survive_a_budget_stop() -> None:
    """Unobserved infeasible objectives never enter preference ranking or clearing."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.hstack((x, 1 - x)),
        [[0.0], [0.25], [0.75], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x - 0.5),
        evaluation_budget=EvaluationBudget(total=8),
    )
    options = ParetoSearchOptions(
        population_size=4,
        offspring_size=1,
        crossover_rate=0,
        mutation_rate=0,
        survival="reference-points",
        aspiration_points=np.array([[1.0, 0.0]]),
        epsilon=2,
        skip_infeasible_objectives=True,
        rng=9,
    )
    result = pareto_search(problem, options=options)
    assert result.history == pareto_search(problem, options=options).history
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective + result.counts.constraints == 8
    first = result.history[0]
    assert first.preference_ranks is not None
    feasible = first.population_violations == 0
    assert_array_equal(first.preference_ranks > 0, feasible)
    assert_array_equal(np.isnan(first.population_objectives[:, 0]), ~feasible)
    assert_array_equal(first.cleared, feasible & (np.arange(4) > 0))
    assert first.population[np.count_nonzero(feasible), 0] == 0.75


def test_reference_points_and_radius_require_valid_dimensions_values_and_mode() -> None:
    """Invalid preferences fail at construction or when the objective width becomes known."""
    with pytest.raises(ValueError, match="aspiration_points"):
        ParetoSearchOptions(survival="reference-points")
    with pytest.raises(ValueError, match="aspiration_points"):
        ParetoSearchOptions(aspiration_points=np.eye(2))
    with pytest.raises(ValueError, match="epsilon"):
        ParetoSearchOptions(survival="reference-directions", epsilon=0)
    options = ParetoSearchOptions(survival="reference-points", aspiration_points=np.eye(2))
    for invalid in (np.empty((0, 2)), np.zeros((1, 1)), np.array([[0, np.inf]]), np.zeros(2)):
        with pytest.raises(ValueError, match="aspiration_points"):
            replace(options, aspiration_points=invalid)
    for radius in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="epsilon"):
            replace(options, epsilon=radius)
    problem = OptimizationProblem.from_bounds(lambda x: np.hstack((x, x)), [[0.0]], [0.0], [1.0])
    with pytest.raises(ValueError, match="aspiration_points"):
        pareto_search(problem, options=replace(options, aspiration_points=np.eye(3)))
