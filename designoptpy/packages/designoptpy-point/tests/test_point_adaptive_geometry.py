# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check adaptive geometry estimation in Pareto search."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    ParetoSearchOptions,
    pareto_search,
)
from designoptpy.point.problem import EvaluationBudget
from designoptpy.point.results import ParetoIteration


def _survivors(objectives: FloatArray) -> ParetoIteration:
    """Supply four parents and one child with prescribed objectives."""
    batches = iter((objectives[:4], objectives[4:]))
    problem = OptimizationProblem.from_bounds(lambda x: next(batches), [[0.0]], [0.0], [1.0])
    options = ParetoSearchOptions(
        survival="adaptive-geometry",
        population_size=4,
        offspring_size=1,
        front_tolerance=0.0,
        rng=7,
        stop_callback=lambda record: record.survival_scores is not None,
    )
    result = pareto_search(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.counts.objective == 5
    return result.history[0]


def test_flat_front_updates_the_two_nearest_neighbors_after_each_choice() -> None:
    """Panichella's Figure 1 gives p=1 and selects D before C despite C's central location."""
    # A, B, C, F and D in Figure 1 of Panichella (2019), doi:10.1145/3321707.3321839.
    front = np.array([[0, 1], [1, 0], [0.5, 0.5], [0.9, 0.25], [0.2, 0.7]])
    record = _survivors(front)
    assert record.geometry_exponent == pytest.approx(1.0)
    assert_array_equal(record.population_objectives, front[[0, 1, 4, 2]])
    # Initially all three interior members have diversity 2. Selecting D
    # reduces C's neighbor distances to 0.5 and 1 while its proximity stays 1.
    scores = record.survival_scores
    assert scores is not None and not scores.flags.writeable
    assert_array_equal(scores[:2], np.finfo(float).max)
    assert_allclose(scores[2:], [2 / 0.9, 1.5])
    assert_array_equal(record.pareto_objectives, front)


def test_curved_front_sets_the_distance_on_later_fronts() -> None:
    """The half-power fit reverses the Manhattan ordering on the second front."""
    values = np.array([[0, 1], [1, 0], [0.25, 0.25], [0.6, 0.6], [0.25, 1]])
    values = np.column_stack((values * [128, 0.25] + [-4, 1], np.ones(5)))
    record = _survivors(values)
    assert record.geometry_exponent == pytest.approx(0.5)
    assert_array_equal(record.population_objectives, values[[0, 1, 2, 4]])
    assert record.survival_scores is not None
    assert_allclose(record.survival_scores[2:], [2 + np.sqrt(3), 1 / 2.25])


def test_fit_uses_the_axis_intercepts_of_the_extreme_rows() -> None:
    """Each span is two but the plane has intercepts of three and the fit is spherical."""
    values = np.array([[2, 1, 0], [0, 2, 1], [1, 0, 2], [np.sqrt(3)] * 3, [3, 3, 3]])
    record = _survivors(values)
    assert record.geometry_exponent == pytest.approx(2.0)
    assert_array_equal(record.population_objectives, values[:4])


def test_degenerate_front_ignores_skipped_rows_and_preserves_a_budget_stop() -> None:
    """Duplicate objectives supply no curvature and infeasible members keep violation order."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros((len(x), 2)),
        [[0.0], [0.25], [0.75], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x - 0.5),
        evaluation_budget=EvaluationBudget(total=8),
    )
    options = ParetoSearchOptions(
        survival="adaptive-geometry",
        population_size=4,
        offspring_size=1,
        crossover_rate=0,
        mutation_rate=0,
        skip_infeasible_objectives=True,
        rng=9,
    )
    result = pareto_search(problem, options=options)
    assert result.history == pareto_search(problem, options=options).history
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    record = result.history[0]
    assert record.geometry_exponent is None
    assert record.survival_scores is not None
    feasible = record.population_violations == 0
    assert_array_equal(np.isnan(record.population_objectives[:, 0]), ~feasible)
    assert_array_equal(record.survival_scores[~feasible], -record.population_violations[~feasible])
    assert_array_equal(record.survival_scores[feasible], np.finfo(float).max)
