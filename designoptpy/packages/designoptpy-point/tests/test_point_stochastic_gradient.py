# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Projected mini-batch updates, sample accounting and full-gradient evidence."""

import math
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.point.methods.stochastic_gradient import (
    StochasticGradientOptions,
    _Updates,
    stochastic_gradient,
)
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import IterationRecord, OptimizationStatus
from designoptpy.point.stochastic import StochasticProblem


def _quadratic() -> StochasticProblem:
    """Return one sample with unit curvature and minimizer two."""
    return StochasticProblem(
        lambda x, i: 0.5 * (x[:, 0] - 2) ** 2,
        lambda x, i: x - 2,
        n_samples=1,
        initial_design=np.array([0.0]),
    )


def test_regression_qualifies_only_with_a_full_gradient() -> None:
    """A denied qualification cannot promote an exact least-squares solution."""
    features = np.array([1.0, 2.0, -1.0])
    targets = np.array([3.0, 4.0, -1.0])
    problem = StochasticProblem(
        lambda x, i: 0.5 * (x[:, 0] * features[i] - targets[i]) ** 2,
        lambda x, i: ((x[:, 0] * features[i] - targets[i]) * features[i])[:, None],
        n_samples=3,
        initial_design=np.array([0.0]),
        evaluation_budget=EvaluationBudget(total=15),
    )
    options = StochasticGradientOptions(max_iterations=1, learning_rate=0.5, rng=3)
    result = stochastic_gradient(problem, options=options)
    assert result.success and result.status is OptimizationStatus.CONVERGED
    assert result.projected_gradient_norm == 0
    np.testing.assert_array_equal(result.point, [2.0])
    assert result.objective_value == pytest.approx(1 / 3)
    assert (result.counts.objective, result.counts.gradient) == (6, 9)
    denied = stochastic_gradient(problem, options=replace(options, max_evaluations=14))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.projected_gradient_norm is None
    assert denied.objective_value == result.objective_value
    assert (denied.counts.objective, denied.counts.gradient) == (6, 6)
    unchecked = stochastic_gradient(
        problem, options=replace(options, final_stationarity_check=False)
    )
    assert unchecked.status is OptimizationStatus.MAX_ITERATIONS and not unchecked.success
    assert unchecked.counts.gradient == 3


def test_seeded_epoch_includes_the_short_batch_and_weights_its_loss() -> None:
    """The last short batch contributes every row once to the update and the mean."""
    batches: list[list[int]] = []

    def gradient(x: FloatArray, indices: IntArray) -> FloatArray:
        batches.append(indices.tolist())
        return x - indices[:, None]

    problem = StochasticProblem(
        lambda x, i: 0.5 * (x[:, 0] - i) ** 2,
        gradient,
        n_samples=5,
        initial_design=np.array([0.0]),
    )
    options = StochasticGradientOptions(
        batch_size=3, learning_rate=1.0, max_iterations=2, rng=42, record_full_objective=True
    )
    result = stochastic_gradient(problem, options=options)
    assert result.history == stochastic_gradient(problem, options=options).history
    assert batches[:6] == batches[6:]
    for start in (1, 3):
        first, last = batches[start : start + 2]
        assert len(first) == 3 and len(last) == 2
        assert sorted(first + last) == list(range(5))
    first, last = batches[1:3]
    losses = [i**2 / 2 for i in first] + [(np.mean(first) - i) ** 2 / 2 for i in last]
    record = result.history[0]
    assert record.mean_batch_loss == pytest.approx(np.mean(losses))
    assert record.point[0] == np.mean(last)
    assert record.objective_value == pytest.approx(1 + 0.5 * (np.mean(last) - 2) ** 2)
    assert (result.counts.objective, result.counts.gradient) == (20, 20)


def test_two_updates_on_a_quadratic() -> None:
    """Carry each rule's state across epochs and correct the initial bias of Adam."""
    options = StochasticGradientOptions(
        max_iterations=2, learning_rate=0.5, momentum=0.5, beta1=0.5, beta2=0.5, epsilon=1
    )
    rms_first = 1 / (math.sqrt(2) + 1)
    rms_gradient = rms_first - 2
    rms_second = 1 + rms_gradient**2 / 2
    adam = 1 / 3 + (8 / 9) / (math.sqrt(86 / 27) + 1)
    expected = (
        (options, 1.5),
        (replace(options, schedule="cosine"), 1.25),
        (replace(options, update="momentum"), 2.0),
        (replace(options, update="nesterov"), 1.75),
        (replace(options, update="adagrad"), 1 / 3 + (5 / 6) / (math.sqrt(61 / 9) + 1)),
        (
            replace(options, update="rmsprop"),
            rms_first - 0.5 * rms_gradient / (math.sqrt(rms_second) + 1),
        ),
        (replace(options, update="adam"), adam),
        (replace(options, update="amsgrad"), adam),
    )
    for settings, endpoint in expected:
        result = stochastic_gradient(_quadratic(), options=settings)
        assert result.point[0] == pytest.approx(endpoint), settings.update
        if settings.update != "momentum":
            assert result.status is OptimizationStatus.STALLED


def test_reddi_online_counterexample() -> None:
    """Reddi, Kale and Kumar (2018), Theorem 1, drives Adam to the wrong bound."""
    # https://arxiv.org/pdf/1904.09237#page=10
    # The paper omits bias correction and the denominator offset in Algorithms 1 and 2.
    c = 3
    options = StochasticGradientOptions(beta1=0, beta2=1 / (1 + c**2))
    adam_point = np.array([1.0])
    amsgrad_point = adam_point.copy()
    adam = _Updates(adam_point, options)
    amsgrad = _Updates(amsgrad_point, options)
    # After 500 cycles the final two negative gradients can move AMSGrad
    # away from -1 by at most 1 / sqrt(1499 * 0.9 * 3**2) < 0.01.
    for t in range(1, 1501):
        gradient = np.array([float(c) if t % 3 == 1 else -1.0])
        rate = 0.5 / math.sqrt(t)
        adam_point = np.clip(adam_point - rate * adam._adam(gradient, 0), -1, 1)
        amsgrad_point = np.clip(amsgrad_point - rate * amsgrad._amsgrad(gradient, 0), -1, 1)
    assert adam_point[0] == 1
    assert amsgrad_point[0] < -0.99


def test_projected_lookahead_and_callback_priority() -> None:
    """All Nesterov samples stay in bounds and thinning preserves callback priority."""
    observed: list[int] = []

    def stop(record: IterationRecord) -> bool:
        observed.append(record.iteration)
        return record.iteration == 3

    problem = replace(_quadratic(), bounds=Bounds(np.array([0.0]), np.array([1.0])))
    options = StochasticGradientOptions(
        update="nesterov",
        learning_rate=0.5,
        max_iterations=3,
        schedule="inverse-time",
        stop_callback=stop,
        history_limit=1,
    )
    result = stochastic_gradient(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert observed == [1, 2, 3]
    assert len(result.history) == 1
    assert result.history[0].learning_rate == pytest.approx(1 / 6)
    assert np.isnan(result.objective_value)
    qualified = stochastic_gradient(problem, options=replace(options, stop_callback=None))
    assert qualified.success and qualified.point[0] == 1


@pytest.mark.parametrize("stop", [False, True])
def test_denied_epoch_loss_preserves_the_update_and_callback(stop: bool) -> None:
    """The last batch completes even if no sample remains for the optional loss."""
    seen: list[int] = []

    def callback(row: IterationRecord) -> bool:
        seen.append(row.iteration)
        return stop

    options = StochasticGradientOptions(
        learning_rate=1.0, max_evaluations=3, record_full_objective=True, stop_callback=callback
    )
    result = stochastic_gradient(_quadratic(), options=options)
    assert result.status is (
        OptimizationStatus.STOPPED if stop else OptimizationStatus.MAX_EVALUATIONS
    )
    assert not result.success and result.n_iterations == 1 and seen == [1]
    (epoch,) = result.history
    assert epoch.point[0] == result.point[0] == 2.0
    assert np.isnan(epoch.objective_value) and np.isnan(result.objective_value)
    assert (result.counts.objective, result.counts.gradient) == (1, 2)


def test_budget_interrupts_a_batch_without_a_completed_epoch() -> None:
    """An interrupted update has no endpoint evidence or history record."""
    problem = replace(_quadratic(), n_samples=3)
    options = StochasticGradientOptions(batch_size=2, max_evaluations=8, rng=3)
    result = stochastic_gradient(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert (result.counts.objective, result.counts.gradient) == (3, 5)
    assert result.n_iterations == 0 and not result.history
    assert np.isnan(result.objective_value)
    denied = stochastic_gradient(problem, options=replace(options, max_evaluations=0))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and denied.feasible is None
    assert denied.counts.gradient == denied.counts.objective == 0


def test_projection_cannot_hide_overflow() -> None:
    """An overflowing trial must not clip to a stationary endpoint."""
    problem = replace(_quadratic(), bounds=Bounds(np.array([0.0]), np.array([1.0])))
    result = stochastic_gradient(problem, options=StochasticGradientOptions(learning_rate=1e308))
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success and result.point[0] == 0


def test_reject_invalid_batch_and_moment_settings() -> None:
    """The error names the setting that would make a batch or moment invalid."""
    with pytest.raises(ValueError, match="batch_size"):
        StochasticGradientOptions(batch_size=0)
    with pytest.raises(ValueError, match="beta2"):
        StochasticGradientOptions(beta2=1.0)
