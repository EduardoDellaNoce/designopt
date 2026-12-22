# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check implicit filtering steps and the evidence for a stencil failure."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    EvaluationOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    logarithmic_barrier,
)
from designoptpy.point.benchmarks import sphere
from designoptpy.point.methods.implicit_filtering import (
    ImplicitFilteringIteration,
    ImplicitFilteringOptions,
    implicit_filtering,
)
from designoptpy.point.results import IterationRecord


def test_backtracking_then_inverse_curvature_reaches_the_quadratic_minimum() -> None:
    """The first half step descends. The next step uses the exact inverse curvature 1/3."""
    problem = OptimizationProblem.from_bounds(
        lambda x: 1.5 * (x[:, 0] - 0.375) ** 2, [0.625], [0.0], [1.0]
    )
    options = ImplicitFilteringOptions(initial_scale=1 / 32, minimum_scale=1 / 32)
    result = implicit_filtering(problem, options=options)
    first, second, last = result.history
    assert isinstance(first, ImplicitFilteringIteration)
    assert isinstance(second, ImplicitFilteringIteration)
    assert isinstance(last, ImplicitFilteringIteration)
    np.testing.assert_array_equal(first.gradient, [0.75])
    assert first.step_size == 0.5 and first.line_search_evaluations == 2
    np.testing.assert_array_equal(first.point, [0.25])
    assert second.update_applied and second.step_size == 1.0
    np.testing.assert_allclose(second.point, [0.375])
    assert last.stencil_failure and result.success
    assert result.counts.gradient == 3


def test_fixed_and_bounded_axes_keep_the_sphere_reference_minimum() -> None:
    """A fixed axis contributes no probes and a bound supplies a one-sided difference."""
    batches: list[FloatArray] = []

    def objective(points: FloatArray) -> FloatArray:
        batches.append(points.copy())
        return sphere(points)

    problem = OptimizationProblem.from_bounds(objective, [1.0, 0.0, 0.6], [0.0] * 3, [1, 0, 1])
    result = implicit_filtering(problem, options=ImplicitFilteringOptions(retain_stencil=True))
    first = result.history[0]
    assert isinstance(first, ImplicitFilteringIteration)
    np.testing.assert_allclose(first.gradient, [1.875, 0.0, 1.2])
    assert first.stencil_points is not None and not first.stencil_points.flags.writeable
    np.testing.assert_array_equal(first.stencil_points, batches[1])
    assert result.success and result.objective_value == 0.0
    np.testing.assert_array_equal(result.point, np.zeros(3))
    rows = np.vstack(batches)
    assert np.all(problem.bounds.contains(rows))
    assert (result.counts.objective, result.counts.objective_batches) == (len(rows), len(batches))


def test_only_a_complete_failure_at_the_minimum_scale_can_converge() -> None:
    """Reaching the final scale alone gives no evidence, and a callback can override success."""
    scales: list[float] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, ImplicitFilteringIteration)
        assert record.stencil_failure
        scales.append(record.scale)
        return record.scale == 0.1

    problem = OptimizationProblem.from_bounds(sphere, [0.0], [-1.0], [1.0])
    options = ImplicitFilteringOptions(initial_scale=0.5, minimum_scale=0.1, history_limit=1)
    stopped = implicit_filtering(problem, options=replace(options, stop_callback=stop))
    assert stopped.status is OptimizationStatus.STOPPED and not stopped.success
    assert scales == [0.5, 0.25, 0.125, 0.1]
    assert stopped.n_iterations == 4 and len(stopped.history) == 1
    denied = implicit_filtering(problem, options=replace(options, max_evaluations=8))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.counts.objective == 7 and denied.n_iterations == 3
    complete = implicit_filtering(problem, options=replace(options, max_evaluations=9))
    assert complete.success and complete.n_iterations == 4


def test_denied_line_search_keeps_the_stencil_observation() -> None:
    """A denied trial cannot replace the accepted residuals or complete the iteration."""
    calls: list[int] = []

    def inequality(points: FloatArray) -> FloatArray:
        calls.append(len(points))
        return points[:, 0] - len(calls)

    problem = OptimizationProblem.from_bounds(
        sphere,
        [0.5],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        evaluation_budget=EvaluationBudget(total=7),
    )
    result = implicit_filtering(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0 and result.problem is problem
    assert result.counts.objective == 4 and result.counts.constraints == 3
    assert calls == [1, 2]
    np.testing.assert_array_equal(result.point, [0.375])
    assert result.final_constraints is not None and result.feasible
    np.testing.assert_array_equal(result.final_constraints.inequality, [[-1.625]])


def test_unavailable_stencil_cannot_support_convergence() -> None:
    """Rounding on one free axis and a saturated barrier both invalidate the evidence."""
    options = ImplicitFilteringOptions(initial_scale=0.125, minimum_scale=0.125)
    problem = OptimizationProblem.from_bounds(sphere, [1e16, 0.0], [1e16, -1.0], [1e16 + 2.0, 1.0])
    collapsed = implicit_filtering(problem, options=options)
    assert collapsed.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    barrier = EvaluationOptions(penalty_constant=1.0, inequality_barrier=logarithmic_barrier)
    constrained = OptimizationProblem.from_bounds(
        sphere, [0.0], [-1.0], [1.0], constraints=NonlinearConstraints(inequality=lambda x: x - 0.1)
    )
    saturated = implicit_filtering(constrained, options=replace(options, evaluation=barrier))
    assert saturated.status is OptimizationStatus.NUMERICAL_ERROR and not saturated.success


def test_scale_limits_reject_unusable_stencils() -> None:
    """The scale schedule needs a finite start and a positive attainable endpoint."""
    with pytest.raises(ValueError, match="initial_scale"):
        ImplicitFilteringOptions(initial_scale=np.inf)
    with pytest.raises(ValueError, match="minimum_scale"):
        ImplicitFilteringOptions(initial_scale=0.1, minimum_scale=0.2)
