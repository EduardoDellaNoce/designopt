# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check sample means, work limits, and full-gradient evidence."""

import math

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import EvaluationBudgetExceededError, OptimizationStatus
from designoptpy.point.stochastic import StochasticProblem, _StochasticEvaluator


def test_batch_means_preserve_sample_order_and_multiplicity() -> None:
    """Each callback sees one independent design row per supplied sample index."""
    targets = np.array([[1.0, 1.0], [0.0, -1.0], [3.0, 4.0]])
    point = np.array([1.0, 1.0])
    indices = np.array([2, 0, 2])

    def gradient(points: FloatArray, samples: IntArray) -> FloatArray:
        np.testing.assert_array_equal(points, np.ones((3, 2)))
        np.testing.assert_array_equal(samples, [2, 0, 2])
        points -= targets[samples]
        samples[:] = 0
        return points

    problem = StochasticProblem(
        lambda x, i: 0.5 * ((x - targets[i]) ** 2).sum(axis=1, keepdims=True),
        gradient,
        3,
        point[None, :],
    )
    evaluator = _StochasticEvaluator(problem)
    np.testing.assert_allclose(evaluator.gradient(point, indices), [-4 / 3, -2.0])
    assert evaluator.objective(point, indices) == pytest.approx(13 / 3)
    assert evaluator.objective(point) == 3.0
    counts = evaluator.counts()
    assert (counts.objective, counts.objective_batches, counts.gradient) == (6, 2, 3)
    point[:] = 0
    np.testing.assert_array_equal(problem.initial_design, [1.0, 1.0])
    assert not problem.initial_design.flags.writeable


def test_full_gradient_sets_scale_and_projects_after_averaging() -> None:
    """Only the mean gradient determines which bound blocks descent."""
    targets = np.array([-12.0, 4.0])
    problem = StochasticProblem(
        lambda x, i: 0.5 * (x[:, 0] - targets[i]) ** 2,
        lambda x, i: x - targets[i, None],
        2,
        np.array([10.0]),
        Bounds(np.array([0.0]), np.array([10.0])),
    )
    evaluator = _StochasticEvaluator(problem)
    scale = evaluator.initial_stationarity_scale()
    assert scale == 14.0
    assert evaluator.qualify(np.array([0.0]), scale, 0.01) == (OptimizationStatus.CONVERGED, 0.0)
    assert evaluator.qualify(np.array([3.0]), scale, 0.5) == (OptimizationStatus.CONVERGED, 7.0)
    assert evaluator.qualify(np.array([4.0]), scale, 0.5) == (OptimizationStatus.STALLED, 8.0)
    counts = evaluator.counts()
    assert (counts.objective, counts.gradient) == (0, 8)


@pytest.mark.parametrize(("budget", "cap"), [(5, 6), (6, 5)])
def test_denied_stationarity_pass_spends_no_partial_batch(budget: int, cap: int) -> None:
    """A full loss and a full gradient consume separate rows under the tighter limit."""
    calls: list[int] = []

    def gradient(points: FloatArray, samples: IntArray) -> FloatArray:
        calls.append(samples.size)
        return points

    point = np.array([0.0])
    problem = StochasticProblem(
        lambda x, i: 0.5 * x[:, 0] ** 2,
        gradient,
        2,
        point,
        evaluation_budget=EvaluationBudget(budget),
    )
    evaluator = _StochasticEvaluator(problem, max_evaluations=cap)
    scale = evaluator.initial_stationarity_scale()
    assert scale == 1.0
    assert evaluator.objective(point) == 0.0
    with pytest.raises(EvaluationBudgetExceededError) as denied:
        evaluator.qualify(point, scale, 1e-6)
    assert denied.value.status == OptimizationStatus.MAX_EVALUATIONS
    assert denied.value.callback_kind == "gradient"
    assert denied.value.requested_rows == 2
    assert calls == [2]
    np.testing.assert_array_equal(evaluator.gradient(point, np.array([1])), [0.0])
    assert calls == [2, 1]
    assert evaluator.counts().gradient == 3


@pytest.mark.parametrize(
    ("slopes", "tolerance", "status", "norm"),
    [
        (
            [1e-6, 1e-6, math.nextafter(1e-6, math.inf)],
            1e-6,
            OptimizationStatus.STALLED,
            math.nextafter(1e-6, math.inf),
        ),
        ([math.ulp(0.0), 0.0], 0.0, OptimizationStatus.NUMERICAL_ERROR, math.inf),
        ([math.ulp(0.0), -math.ulp(0.0)], 0.0, OptimizationStatus.CONVERGED, 0.0),
    ],
)
def test_full_gradient_preserves_threshold_and_zero(
    slopes: list[float], tolerance: float, status: OptimizationStatus, norm: float
) -> None:
    """Rounding a nonzero mean down to the threshold must not certify stationarity."""
    point = np.zeros(1)
    values = np.array(slopes)
    problem = StochasticProblem(
        lambda x, i: values[i] * x[:, 0], lambda x, i: values[i, None], len(slopes), point
    )
    evaluator = _StochasticEvaluator(problem)
    assert evaluator.qualify(point, 1.0, tolerance) == (status, norm)
    assert evaluator.counts().gradient == len(slopes)


def test_sample_rows_are_checked_before_aggregation() -> None:
    """An aggregate, a missing axis, or a nonfinite component cannot stand for sample rows."""
    point = np.array([0.0])
    problem = StochasticProblem(lambda x, i: x.sum(axis=0), lambda x, i: x[:, 0], 2, point)
    evaluator = _StochasticEvaluator(problem)
    with pytest.raises(ValueError, match="objective"):
        evaluator.objective(point)
    with pytest.raises(ValueError, match="gradient"):
        evaluator.gradient(point, np.array([0]))
    with pytest.raises(ValueError, match="sample_indices"):
        evaluator.gradient(point, np.array([2]))
    invalid = StochasticProblem(problem.objective, lambda x, i: np.full_like(x, np.inf), 2, point)
    with pytest.raises(ValueError, match="finite"):
        _StochasticEvaluator(invalid).initial_stationarity_scale()


@pytest.mark.parametrize(
    ("slopes", "expected"),
    [
        (np.array([1e16, 3.0, -1e16]), 1.0),
        (np.array([1e308, 1e308, 1e-100, -1e308, -1e308]), 2e-101),
    ],
)
def test_cancellation_and_large_sample_losses(slopes: FloatArray, expected: float) -> None:
    """Cancellation must preserve a small gradient, and a representable mean may have a huge sum."""
    point = np.array([0.0])
    problem = StochasticProblem(
        lambda x, i: 1e308 + slopes[i] * x[:, 0],
        lambda x, i: slopes[i, None],
        slopes.size,
        point,
    )
    evaluator = _StochasticEvaluator(problem)
    assert evaluator.objective(point) == 1e308
    assert evaluator.qualify(point, 1.0, expected / 2) == (OptimizationStatus.STALLED, expected)
