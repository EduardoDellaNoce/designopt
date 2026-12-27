# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check NEWUOA's local models, radius decisions and observed results."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods.newuoa import NewuoaIteration, NewuoaOptions, newuoa
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("number", [1, 5, 7])
def test_published_minima(number: int) -> None:
    """Rosenbrock, Beale and helical valley reach the Moré-Garbow-Hillstrom minima."""
    case = more_garbow_hillstrom(number)
    result = newuoa(case.problem.to_optimization_problem())
    assert result.success
    assert_allclose(result.point, case.design, atol=1e-5)
    assert result.objective_value == pytest.approx(case.value, abs=1e-10)
    final = result.history[-1]
    assert isinstance(final, NewuoaIteration)
    assert final.radius == NewuoaOptions().final_radius
    assert final.model_hessian is None
    assert result.counts.gradient == result.counts.hessian == 0


def _quadratic() -> OptimizationProblem:
    """Use unequal diagonal curvature so a fresh minimum-norm fit can lose information."""
    return OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 2) ** 2 + 3 * (x[:, 1] - 1) ** 2,
        [0, 0],
        [-np.inf, -np.inf],
        [np.inf, np.inf],
    )


@pytest.mark.parametrize("count", [4, None, 6])
def test_interpolation_and_retained_curvature(count: int | None) -> None:
    """The updated partial model preserves known curvature while fitting new observations."""
    options = NewuoaOptions(n_interpolation_points=count, retain_model=True)
    result = newuoa(_quadratic(), options=options)
    assert result.success
    assert_allclose(result.point, [2, 1], atol=1e-6)
    assert any(isinstance(h, NewuoaIteration) and h.step_kind == "geometry" for h in result.history)
    for record in result.history:
        assert isinstance(record, NewuoaIteration)
        assert record.trust_radius >= record.radius >= options.final_radius
        points = record.interpolation_points
        values = record.interpolation_values
        assert points is not None and values is not None
        assert points.shape == (count or 5, 2)
        assert not points.flags.writeable and not values.flags.writeable
        assert record.model_gradient is not None and record.model_hessian is not None
        step = points - record.model_center
        change = np.sum(step * (record.model_gradient + 0.5 * step @ record.model_hessian), axis=1)
        assert_allclose(change, values - values.min(), atol=1e-12)
        if count is None:
            assert_allclose(record.model_hessian, np.diag([2, 6]), atol=1e-7)
        if record.replaced_index is not None:
            assert record.denominator is not None and record.denominator > 0
        if record.step_kind == "trust-region":
            assert record.trial_point is not None
            assert np.linalg.norm(record.trial_point - record.model_center) <= (
                record.trust_radius + 1e-14
            )


@pytest.mark.parametrize("budget", [0, 2, 5])
def test_budget_interrupts_initialization_or_trial(budget: int) -> None:
    """A denied row preserves the best admitted sample and its constraint witness."""
    observed: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        values = -points[:, 0]
        observed.extend(values.tolist())
        return values

    problem = replace(_quadratic(), objective=objective, evaluation_budget=EvaluationBudget(budget))
    result = newuoa(problem, options=NewuoaOptions(max_evaluations=5))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == len(observed) == budget
    assert result.n_iterations == 0
    if budget:
        assert result.final_constraints is not None and result.feasible
        assert result.objective_value == min(observed) == -result.point[0]
    else:
        assert result.final_constraints is None and result.feasible is None
        assert np.isnan(result.objective_value)


def test_iteration_limit_and_stop_priority() -> None:
    """A zero limit keeps only the start and callback stops take priority over convergence."""
    result = newuoa(_quadratic(), options=NewuoaOptions(max_iterations=0))
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.counts.objective == 1
    assert not result.history
    seen: list[NewuoaIteration] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, NewuoaIteration)
        seen.append(record)
        return record.step_kind == "converged"

    options = NewuoaOptions(stop_callback=stop, history_stride=3, history_limit=1)
    result = newuoa(_quadratic(), options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.history == (seen[-1],)
    assert len(seen) == result.n_iterations > 1


def test_reject_unsupported_domains_and_sample_counts() -> None:
    """A finite bound, constraints or an impossible model size must not change the problem."""
    problem = _quadratic()
    with pytest.raises(ValueError, match="finite bounds"):
        newuoa(replace(problem, bounds=Bounds(np.array([0, -np.inf]), np.full(2, np.inf))))
    with pytest.raises(ValueError, match="constraints"):
        newuoa(replace(problem, constraints=NonlinearConstraints(inequality=lambda x: x[:, 0])))
    with pytest.raises(ValueError, match="constraints"):
        newuoa(replace(problem, linear_constraints=LinearConstraints(dimension=2)))
    for count in (3, 7):
        with pytest.raises(ValueError, match="n_interpolation_points"):
            newuoa(problem, options=NewuoaOptions(n_interpolation_points=count))
    with pytest.raises(ValueError, match="final_radius"):
        NewuoaOptions(initial_radius=0.1, final_radius=1.0)


def test_rounded_initial_step() -> None:
    """A displacement below coordinate precision cannot establish convergence."""
    problem = replace(_quadratic(), initial_design=np.array([[1e30, 0.0]]))
    result = newuoa(problem)
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success and result.counts.objective == 1
