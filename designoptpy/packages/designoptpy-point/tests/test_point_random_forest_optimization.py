# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check forest trial selection, exploration and observation budgets."""

from dataclasses import replace
from math import erfc, exp, pi, sqrt

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import mixed_integer_linear, sphere
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.random_forest_optimization import (
    RandomForestIteration,
    RandomForestOptions,
    random_forest_optimization,
)
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_forest_finds_the_integer_capacity_minimum_without_certifying_it() -> None:
    """The merit must prefer the constrained minimum to cheaper infeasible designs."""
    reference = mixed_integer_linear()
    # The reference solution (1, 3) remains optimal on the integer grid.
    problem = replace(reference.problem, integer_variables=np.array([0, 1]))
    options = RandomForestOptions(
        initial_evaluations=2,
        n_trees=6,
        max_evaluations=20,
        evaluation=EvaluationOptions(inequality_merit_weight=3.0),
        rng=1,
    )
    result = random_forest_optimization(problem, options=options)
    assert np.all(problem.domain_contains(result.observed_points))
    np.testing.assert_array_equal(result.point, reference.design)
    assert result.objective_value == reference.value and result.feasible
    np.testing.assert_array_equal(result.final_constraints.inequality, [[0.0]])
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == len(result.observed_points) == 20
    replay = random_forest_optimization(problem, options=options)
    assert replay.history == result.history


def test_local_and_pool_scores_survive_large_merits() -> None:
    """Even when a variance would overflow, the score must equal the normal expected gain."""
    scale = 1e308
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] * scale, [[-1.0], [0.0], [1.0]], [-1.0], [1.0]
    )
    options = RandomForestOptions(
        initial_evaluations=3,
        n_trees=8,
        random_candidates=1,
        max_iterations=3,
        random_interval=3,
        rng=2,
    )
    result = random_forest_optimization(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.model_fits == 2 and result.counts.objective == 6
    first, second, last = result.history
    assert isinstance(first, RandomForestIteration) and isinstance(second, RandomForestIteration)
    assert {first.source, second.source} == {"local", "pool"}
    for step in (first, second):
        assert step.predicted_mean is not None and step.predicted_standard_deviation is not None
        deviation = step.predicted_standard_deviation / scale
        assert 0 < deviation <= 1
        delta = -1.0 - step.predicted_mean / scale
        z = delta / deviation
        expected = delta * erfc(-z / sqrt(2)) / 2 + deviation * exp(-z * z / 2) / sqrt(2 * pi)
        assert step.expected_improvement == pytest.approx(scale * expected)
    assert isinstance(last, RandomForestIteration) and last.source == "random"
    assert last.expected_improvement is None and last.acquisition_rows == 0
    assert result.acquisition_rows == first.acquisition_rows + second.acquisition_rows


@pytest.mark.parametrize(
    "values, missing, scale",
    [
        (np.array([-1e-20, 0.0, 1e-20, 1e308]), 1, 1e-20),
        (np.array([-1.7e308, 1.7e308, 0.0, 1.7e308]), 2, 1.7e308),
    ],
)
def test_extreme_merits_preserve_improvement(
    values: FloatArray, missing: int, scale: float
) -> None:
    """Prevent global scaling and overflow in the predicted decrease from erasing a gain."""
    problem = OptimizationProblem.from_bounds(
        lambda x: values[x[:, 0].astype(int)],
        [[x] for x in range(4) if x != missing],
        [0],
        [3],
        integer_variables=[0],
    )
    options = RandomForestOptions(initial_evaluations=3, n_trees=8, max_iterations=1, rng=0)
    step = random_forest_optimization(problem, options=options).history[0]
    assert isinstance(step, RandomForestIteration)
    np.testing.assert_array_equal(step.trial_point, [missing])
    assert step.predicted_standard_deviation is not None
    assert 0 < step.predicted_standard_deviation <= scale
    assert step.expected_improvement is not None and 0 < step.expected_improvement < scale


def test_stop_callback_sees_each_complete_observation_before_budget_exit() -> None:
    """Thinning must not hide a callback or allow an incomplete constraint evaluation."""
    rows: list[float] = []
    seen: list[int] = []

    def constraint(points: FloatArray) -> FloatArray:
        rows.extend(points[:, 0])
        return -np.ones(len(points))

    def stop(step: IterationRecord) -> bool:
        seen.append(step.iteration)
        return step.iteration == 3

    problem = OptimizationProblem.from_bounds(
        sphere, [0.5], [0], [1], constraints=NonlinearConstraints(inequality=constraint)
    )
    options = RandomForestOptions(
        initial_evaluations=2,
        max_evaluations=11,
        history_limit=1,
        stop_callback=stop,
        rng=4,
    )
    result = random_forest_optimization(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED
    assert seen == [1, 2, 3] and len(result.history) == 1
    assert result.counts.constraints == result.counts.objective == len(rows) == 5
    np.testing.assert_array_equal(rows, result.observed_points[:, 0])


def test_forest_must_allow_tree_disagreement_and_model_guided_trials() -> None:
    """Reject controls that disable uncertainty estimates or all model searches."""
    with pytest.raises(ValueError, match="n_trees"):
        RandomForestOptions(n_trees=1)
    with pytest.raises(ValueError, match="random_interval"):
        RandomForestOptions(random_interval=1)
