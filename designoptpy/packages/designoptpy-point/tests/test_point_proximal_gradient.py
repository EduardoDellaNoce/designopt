# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Composite steps, momentum, accounting and evidence at the returned design."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.composite import CompositeProblem, prox_box, prox_l1
from designoptpy.point.methods.proximal_gradient import ProximalGradientOptions, proximal_gradient
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import IterationRecord, OptimizationStatus


def _lasso() -> CompositeProblem:
    """Return a lasso with orthogonal columns and unequal column lengths."""
    diagonal = np.array([4.0, 1.0, 2.0])
    target = np.array([4.0, -3.0, 0.4])
    return CompositeProblem(
        lambda x: 0.5 * np.sum((diagonal * x - target) ** 2, axis=1),
        lambda x: diagonal * (diagonal * x - target),
        prox_l1,
        lambda x: np.abs(x).sum(axis=1),
        np.zeros(3),
    )


def test_lasso_acceleration() -> None:
    """FISTA reaches a known gap sooner than ISTA on an orthogonal lasso."""
    problem = _lasso()
    ista = proximal_gradient(problem, options=ProximalGradientOptions(acceleration="none"))
    fista = proximal_gradient(problem)
    # Soft threshold each column's inner product with the target, then divide by its norm².
    optimum = np.array([15.0 / 16.0, -2.0, 0.0])
    minimum = 0.96875 + 2.5 + 0.08
    for result in (ista, fista):
        assert result.success and result.feasible
        np.testing.assert_allclose(result.point, optimum, atol=2e-5)
        assert result.objective_value == pytest.approx(minimum, abs=1e-9)
        assert result.history[0].lipschitz == 16.0
        assert result.history[0].backtracks == 4
        assert result.mapping_threshold == pytest.approx(1e-6 * np.hypot(15.0, 2.0))
        assert result.mapping_norm == pytest.approx(abs(result.point[1] + 2.0))
        np.testing.assert_allclose(result.merit_function(result.point), [result.objective_value])
    fast = np.flatnonzero(fista.objective_history - minimum <= 1e-5)
    slow = np.flatnonzero(ista.objective_history - minimum <= 1e-5)
    assert fast[0] < slow[0]


def test_restart_rules() -> None:
    """The mapping can oppose momentum before the objective rises."""
    problem = CompositeProblem(
        lambda x: 0.5 * (x[:, 0] - 2.0) ** 2,
        lambda x: x - 2.0,
        prox_l1,
        lambda x: np.abs(x[:, 0]),
        np.zeros(1),
    )
    options = ProximalGradientOptions(initial_lipschitz=3.0, max_iterations=8)
    function = proximal_gradient(problem, options=options)
    gradient = proximal_gradient(problem, options=replace(options, restart="gradient"))
    plain = proximal_gradient(problem, options=replace(options, restart="none"))
    assert not any(record.restarted for record in plain.history)
    sixth = gradient.history[5]
    assert (sixth.model_point - sixth.point) @ (sixth.point - sixth.starting_point) > 0
    assert sixth.objective_value < gradient.history[4].objective_value
    assert sixth.restarted and not function.history[5].restarted
    np.testing.assert_array_equal(gradient.history[6].model_point, sixth.point)
    seventh = function.history[6]
    assert seventh.restarted and seventh.objective_value > sixth.objective_value
    np.testing.assert_array_equal(function.history[7].model_point, seventh.point)


def test_box_restart_and_work() -> None:
    """An extrapolation beyond the box resets momentum before either smooth callback."""
    box = Bounds(np.zeros(1), np.ones(1))
    calls = {"smooth": 0, "term": 0, "gradient": 0, "prox": 0}

    def smooth(x: FloatArray) -> FloatArray:
        assert box.contains(x).all()
        calls["smooth"] += len(x)
        return 0.5 * (x[:, 0] - 1.05) ** 2

    def term(x: FloatArray) -> FloatArray:
        calls["term"] += len(x)
        return np.zeros(len(x))

    def gradient(x: FloatArray) -> FloatArray:
        assert box.contains(x).all()
        calls["gradient"] += len(x)
        return x - 1.05

    def project(v: FloatArray, step: float) -> FloatArray:
        calls["prox"] += len(v)
        return prox_box(v, step, bounds=box)

    problem = CompositeProblem(smooth, gradient, project, term, np.zeros(1), box)
    options = ProximalGradientOptions(initial_lipschitz=2.0, restart="none", max_iterations=4)
    result = proximal_gradient(problem, options=options)
    assert result.success and result.mapping_norm == 0.0
    np.testing.assert_array_equal(result.point, [1.0])
    assert result.history[-2].restarted
    assert result.history[-2].mapping_norm == pytest.approx(
        2.0 * (1.0 - result.history[-2].point[0])
    )
    assert result.counts.objective == calls["smooth"] == calls["term"]
    assert result.counts.gradient == calls["gradient"]
    assert result.counts.subproblems == calls["prox"]


def test_denied_trials_preserve_last_observation() -> None:
    """Budget stops keep the accepted point and count rejected backtracking trials."""
    problem = replace(_lasso(), evaluation_budget=EvaluationBudget(3))
    empty = proximal_gradient(problem, options=ProximalGradientOptions(max_evaluations=0))
    assert empty.status is OptimizationStatus.MAX_EVALUATIONS and empty.feasible is None
    assert np.isnan(empty.objective_value) and empty.mapping_norm is None
    result = proximal_gradient(problem, options=ProximalGradientOptions(max_evaluations=4))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0 and result.counts.objective == 3
    assert result.feasible and result.mapping_norm == pytest.approx(np.hypot(15.0, 2.0))
    np.testing.assert_array_equal(result.point, problem.initial_design)


def test_stop_precedes_convergence() -> None:
    """A callback sees every step and can stop even at the exact minimum."""
    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        seen.append(record.iteration)
        return bool(record.point[0] == 0.0)

    problem = CompositeProblem(
        lambda x: np.zeros(len(x)),
        np.zeros_like,
        prox_l1,
        lambda x: np.abs(x[:, 0]),
        np.array([4.0]),
    )
    options = ProximalGradientOptions(
        acceleration="none", stop_callback=stop, history_stride=3, history_limit=2
    )
    result = proximal_gradient(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.mapping_norm == 0.0 and seen == [1, 2, 3, 4]
    assert [record.iteration for record in result.history] == [3, 4]


def test_unavailable_mapping_at_accepted_point() -> None:
    """A nonzero smooth step lost at a large endpoint cannot certify convergence."""
    problem = CompositeProblem(
        lambda x: 0.5 * (x[:, 0] - 1e16) ** 2 + 0.25 * (x[:, 0] - 1e16),
        lambda x: x - 1e16 + 0.25,
        lambda v, step: v,
        lambda x: np.zeros(len(x)),
        np.zeros(1),
    )
    result = proximal_gradient(problem)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
    assert result.mapping_norm == np.inf and result.history[-1].mapping_norm == np.inf
    np.testing.assert_array_equal(result.point, [1e16])


def test_lost_shrinkage_during_backtracking() -> None:
    """A smaller proximal threshold can round away after a rejected trial."""
    problem = CompositeProblem(
        lambda x: 2.0 * (x[:, 0] - 1.0) ** 2,
        lambda x: 4.0 * (x - 1.0),
        partial(prox_l1, weight=1e-16),
        lambda x: 1e-16 * np.abs(x[:, 0]),
        np.ones(1),
    )
    result = proximal_gradient(problem, options=ProximalGradientOptions(mapping_tolerance=0.0))
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS and not result.success
    assert result.counts.objective == 2 and result.n_iterations == 0
    np.testing.assert_array_equal(result.point, [1.0])


def test_invalid_model_controls() -> None:
    """The initial step and the curvature multiplier must support backtracking."""
    with pytest.raises(ValueError, match="initial_lipschitz"):
        ProximalGradientOptions(initial_lipschitz=1e-320)
    with pytest.raises(ValueError, match="backtracking_factor"):
        ProximalGradientOptions(backtracking_factor=1.0)
    with pytest.raises(ValueError, match="mapping_tolerance"):
        ProximalGradientOptions(mapping_tolerance=np.inf)
