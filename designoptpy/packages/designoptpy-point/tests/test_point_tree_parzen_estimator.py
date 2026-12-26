# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the quantile split, kernel scores and evaluation budget of the Parzen search."""

import numpy as np
import pytest
from scipy.special import ndtr

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import branin, sphere
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.tree_parzen_estimator import (
    TreeParzenEstimatorIteration,
    TreeParzenEstimatorOptions,
    tree_parzen_estimator,
)
from designoptpy.point.problem import NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_seeded_search_approaches_the_branin_minimum_without_certifying_it() -> None:
    """A low observed merit cannot turn the evaluation limit into a success."""
    problem = OptimizationProblem.from_bounds(branin, [0, 1], [-5, 0], [10, 15])
    options = TreeParzenEstimatorOptions(rng=42, history_stride=10)
    result = tree_parzen_estimator(problem, options=options)
    assert result.objective_value == pytest.approx(10 / (8 * np.pi), abs=0.1)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == options.max_evaluations
    assert result.n_iterations == options.max_evaluations - options.n_startup
    assert result.model_fits == 2 * result.n_iterations
    assert result.acquisition_rows == options.n_candidates * result.n_iterations
    assert np.all(problem.domain_contains(result.observed_points))
    replay = tree_parzen_estimator(problem, options=options)
    assert replay.history == result.history


def test_integer_scores_use_bin_masses_and_rank_by_penalized_merit() -> None:
    """The candidate with the largest discrete mass ratio receives the only trial row."""
    seen: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        seen.extend(points[:, 0])
        return points[:, 0]

    problem = OptimizationProblem.from_bounds(
        objective,
        [[100], [102]],
        [99.2],
        [102.9],
        integer_variables=[0],
        constraints=NonlinearConstraints(inequality=lambda x: 102 - x[:, 0]),
    )
    options = TreeParzenEstimatorOptions(
        rng=7,
        n_startup=2,
        max_evaluations=7,
        evaluation=EvaluationOptions(inequality_merit_weight=2),
    )
    result = tree_parzen_estimator(problem, options=options)
    step = result.history[0]
    assert isinstance(step, TreeParzenEstimatorIteration)
    np.testing.assert_array_equal(step.ranked_indices, [1, 0])
    assert step.split_index == 1
    assert step.candidate_points is not None and step.log_ratios is not None
    assert np.all(problem.domain_contains(step.candidate_points))

    # Each group has one endpoint kernel and the same prior at the box center.
    def masses(center: float, deviation: float) -> FloatArray:
        cumulative: FloatArray = ndtr((np.arange(99.5, 103.5) - center) / deviation)
        probabilities: FloatArray = np.diff(cumulative) / (cumulative[-1] - cumulative[0])
        return probabilities

    prior = masses(101, 3)
    ratios = (masses(102, 1) + prior) / (masses(100, 1) + prior)
    indices = step.candidate_points[:, 0].astype(int) - 100
    np.testing.assert_allclose(step.log_ratios, np.log(ratios[indices]), atol=1e-14)
    assert step.trial_index == int(np.argmax(ratios[indices]))
    assert seen == [100, 102, 102]
    assert result.counts.objective == result.counts.constraints == 3
    assert result.feasible and result.final_constraints is not None
    assert result.status is OptimizationStatus.MAX_EVALUATIONS


def test_tied_merits_preserve_observation_order_through_history_thinning() -> None:
    """Equal merits still yield the requested quantile and one callback for every trial."""
    splits: list[int] = []

    def stop(step: IterationRecord) -> bool:
        assert isinstance(step, TreeParzenEstimatorIteration)
        np.testing.assert_array_equal(step.ranked_indices, np.arange(3 + step.iteration))
        splits.append(step.split_index)
        assert step.candidate_points is None and step.log_ratios is None
        return step.iteration == 3

    problem = OptimizationProblem.from_bounds(
        lambda x: np.zeros(len(x)), [0, 0], [-1, -2], [1, 2], integer_variables=[1]
    )
    options = TreeParzenEstimatorOptions(
        gamma=0.25,
        n_startup=4,
        multivariate=False,
        rng=3,
        stop_callback=stop,
        history_limit=1,
        retain_candidates=False,
    )
    result = tree_parzen_estimator(problem, options=options)
    assert splits == [1, 2, 2]
    assert result.status is OptimizationStatus.STOPPED and result.n_iterations == 3
    assert len(result.history) == 1 and result.history[0].iteration == 3
    assert np.all(problem.domain_contains(result.observed_points))


def test_partial_startup_never_fits_a_density() -> None:
    """A short budget evaluates the supplied prefix and leaves no acquisition work."""
    problem = OptimizationProblem.from_bounds(sphere, [[1], [0]], [-1], [1])
    options = TreeParzenEstimatorOptions(max_evaluations=1, gamma=0.1)
    result = tree_parzen_estimator(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    np.testing.assert_array_equal(result.observed_points, [[1]])
    assert result.model_fits == result.acquisition_rows == result.n_iterations == 0


def test_integer_bin_precision_is_checked_before_the_first_callback() -> None:
    """Unrepresentable half-unit edges invalidate the model even for a short budget."""

    def unexpected(points: FloatArray) -> FloatArray:
        pytest.fail("The objective ran before validation.")

    problem = OptimizationProblem.from_bounds(unexpected, [0], [0], [2**52], integer_variables=[0])
    with pytest.raises(ValueError, match="Integer"):
        tree_parzen_estimator(problem, options=TreeParzenEstimatorOptions(max_evaluations=1))


def test_invalid_split_and_batch_options_name_the_field() -> None:
    """An invalid quantile or an undersized batch cannot reach the first fit."""
    with pytest.raises(ValueError, match="gamma"):
        TreeParzenEstimatorOptions(gamma=0.3)
    with pytest.raises(ValueError, match="n_startup"):
        TreeParzenEstimatorOptions(n_startup=1)
    with pytest.raises(ValueError, match="n_candidates"):
        TreeParzenEstimatorOptions(n_candidates=0)
