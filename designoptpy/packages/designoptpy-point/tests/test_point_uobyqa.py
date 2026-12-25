# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check complete quadratic interpolation and the resolution test in UOBYQA."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
)
from designoptpy.point.benchmarks import more_garbow_hillstrom, sphere
from designoptpy.point.methods.uobyqa import UobyqaIteration, UobyqaOptions, uobyqa
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("number", [1, 5, 7], ids=["Rosenbrock", "Beale", "helical valley"])
def test_reference_minimum_at_final_resolution(number: int) -> None:
    """A failed trial on the trust boundary must allow progress to the final resolution."""
    case = more_garbow_hillstrom(number)
    options = UobyqaOptions()
    result = uobyqa(case.problem.to_optimization_problem(), options=options)
    assert result.status is OptimizationStatus.CONVERGED and result.success
    np.testing.assert_allclose(result.point, case.design, atol=1e-5)
    assert result.objective_value == pytest.approx(case.value, abs=1e-10)
    last = result.history[-1]
    assert isinstance(last, UobyqaIteration)
    assert last.radius == options.final_radius and last.interpolation_points is None


def test_complete_model_retains_mixed_curvature_and_geometry_steps() -> None:
    """The model must interpolate a coupled quadratic before and after sample replacements."""
    batches: list[FloatArray] = []
    hessian = np.array([[4.0, 1.0], [1.0, 2.0]])

    def quadratic(points: FloatArray) -> FloatArray:
        batches.append(points.copy())
        return 0.5 * np.sum(points * (points @ hessian), axis=1)

    problem = OptimizationProblem.from_bounds(quadratic, [3, -2], [-np.inf] * 2, [np.inf] * 2)
    result = uobyqa(problem, options=UobyqaOptions(retain_model=True, final_radius=0.01))
    assert result.success and result.final_constraints is not None
    assert result.counts.objective == len(np.vstack(batches))
    assert result.counts.objective_batches == len(batches)
    assert result.counts.gradient == result.counts.hessian == 0
    assert result.counts.subproblems > 0
    geometry = False
    for record in result.history:
        assert isinstance(record, UobyqaIteration)
        assert record.interpolation_points is not None and record.interpolation_values is not None
        assert record.interpolation_points.shape == (6, 2)
        assert not record.interpolation_values.flags.writeable
        assert record.model_gradient is not None and record.model_hessian is not None
        np.testing.assert_allclose(record.model_gradient, hessian @ record.model_center, atol=1e-10)
        np.testing.assert_allclose(record.model_hessian, hessian, atol=1e-10)
        if record.step_kind == "geometry":
            geometry = True
            assert record.trial_point is not None and record.replaced_index is not None
            assert record.denominator is not None and record.denominator > 0
            assert np.linalg.norm(record.trial_point - record.model_center) <= 1.001 * record.radius
    assert geometry


def test_interrupted_initialization_keeps_best_observation() -> None:
    """A partial set supplies an incumbent but cannot support a model or a success claim."""
    problem = OptimizationProblem.from_bounds(sphere, [-2.0], [-np.inf], [np.inf])
    denied = uobyqa(replace(problem, evaluation_budget=EvaluationBudget(total=0)))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.counts.objective == 0 and np.isnan(denied.objective_value)
    assert denied.feasible is None and denied.final_constraints is None
    partial = uobyqa(problem, options=UobyqaOptions(max_evaluations=2))
    assert partial.status is OptimizationStatus.MAX_EVALUATIONS and not partial.success
    assert partial.counts.objective == 2 and partial.n_iterations == 0
    assert partial.objective_value == 1 and partial.initial_objective_value == 4
    np.testing.assert_array_equal(partial.point, [-1])
    assert partial.final_constraints is not None and partial.problem is problem
    start = uobyqa(problem, options=UobyqaOptions(max_iterations=0))
    assert start.status is OptimizationStatus.MAX_ITERATIONS and start.counts.objective == 1


def test_final_trial_and_callback_precede_success() -> None:
    """A denied short trial or a callback stop overrides the final radius test."""
    problem = OptimizationProblem.from_bounds(sphere, [0.25], [-np.inf], [np.inf])
    options = UobyqaOptions(final_radius=1.0)
    denied = uobyqa(problem, options=replace(options, max_evaluations=3))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert denied.objective_value == 0.25**2
    completed = uobyqa(problem, options=options)
    assert completed.success and completed.objective_value == pytest.approx(0.0)

    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, UobyqaIteration)
        seen.append(record.iteration)
        return record.step_kind == "converged"

    stopped = uobyqa(
        problem, options=UobyqaOptions(stop_callback=stop, history_stride=3, history_limit=1)
    )
    assert stopped.status is OptimizationStatus.STOPPED and not stopped.success
    assert seen == list(range(1, stopped.n_iterations + 1))
    assert len(stopped.history) == 1 and stopped.history[0].iteration == seen[-1]


def test_unavailable_model_cannot_support_convergence() -> None:
    """Rounding and out-of-range curvature must stop before an unreliable model is used."""
    problem = OptimizationProblem.from_bounds(sphere, [1e16], [-np.inf], [np.inf])
    rounded = uobyqa(problem)
    assert rounded.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS and not rounded.success
    steep = OptimizationProblem.from_bounds(
        lambda x: 1e308 * np.abs(x[:, 0]), [0], [-np.inf], [np.inf]
    )
    failed = uobyqa(steep)
    assert failed.status is OptimizationStatus.NUMERICAL_ERROR and not failed.success


def test_unconstrained_problem_and_radius_requirements() -> None:
    """Finite bounds, constraints and invalid resolution schedules must fail explicitly."""
    with pytest.raises(ValueError, match="bounds"):
        uobyqa(OptimizationProblem.from_bounds(sphere, [0], [-np.inf], [1]))
    constrained = OptimizationProblem.from_bounds(
        sphere, [0], [-np.inf], [np.inf], constraints=NonlinearConstraints(inequality=sphere)
    )
    with pytest.raises(ValueError, match="constraints"):
        uobyqa(constrained)
    with pytest.raises(ValueError, match="initial_radius"):
        UobyqaOptions(initial_radius=np.inf)
    with pytest.raises(ValueError, match="final_radius"):
        UobyqaOptions(initial_radius=0.1, final_radius=0.2)
    with pytest.raises(ValueError, match="max_evaluations"):
        UobyqaOptions(max_evaluations=0)
