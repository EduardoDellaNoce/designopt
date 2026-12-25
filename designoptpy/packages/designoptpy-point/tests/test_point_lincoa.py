# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check LINCOA's feasible trust steps and off-face interpolation samples."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.lincoa import LincoaIteration, LincoaOptions, lincoa
from designoptpy.point.problem import (
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("number", [9, 24, 28, 37])
def test_published_minima(number: int) -> None:
    """Linear equalities and active inequalities preserve the Hock-Schittkowski solutions."""
    case = hock_schittkowski(number)
    result = lincoa(case.problem)
    assert result.success and result.feasible
    assert_allclose(result.point, case.design, atol=1e-6)
    assert result.objective_value == pytest.approx(case.value, rel=1e-10, abs=1e-10)
    assert result.final_constraints is not None and result.final_constraints.feasible()[0]
    assert result.counts.gradient == result.counts.hessian == 0
    final = result.history[-1]
    assert isinstance(final, LincoaIteration)
    assert final.radius == LincoaOptions().final_radius
    assert final.model_hessian is None


def _two_faces() -> OptimizationProblem:
    """The first descent ray hits x = 0.1 before x + y = 0.4. Only the latter stays active."""
    return OptimizationProblem.from_bounds(
        lambda x: np.sum((x - [0.3, 0.7]) ** 2, axis=1),
        [0, 0],
        [-1, -1],
        [1, 1],
        linear_constraints=LinearConstraints(
            2, np.array([[1, 0], [1, 1]]), np.array([0.1, 0.4]), tolerance=0.0
        ),
    )


def test_trust_step_releases_a_blocking_row() -> None:
    """A trust step can add both rows and release the first without leaving the feasible set."""
    problem = _two_faces()
    result = lincoa(problem, options=LincoaOptions(retain_model=True))
    assert result.success and result.counts.subproblems > 0
    assert_allclose(result.point, [0.0, 0.4], atol=1e-8)
    released = outside = False
    for record in result.history:
        assert isinstance(record, LincoaIteration)
        assert record.constraints.feasible()[0]
        if record.trial_point is None:
            continue
        assert problem.bounds.contains(record.trial_point)[0]
        feasible = problem.evaluate_constraints(record.trial_point).feasible()[0]
        if record.step_kind == "geometry":
            outside |= not feasible
            continue
        assert feasible
        assert np.linalg.norm(record.trial_point - record.model_center) <= (
            record.trust_radius + 1e-14
        )
        if record.active_set_changes >= 3:
            released = True
            assert_allclose(record.trial_point, [0.0, 0.4], atol=1e-8)
    assert released and outside


def test_narrow_box_and_fixed_coordinate() -> None:
    """Every evaluation stays in the box and each retained quadratic fits its sample values."""
    evaluated: list[FloatArray] = []

    def objective(x: FloatArray) -> FloatArray:
        evaluated.extend(x)
        return (x[:, 0] - 0.03) ** 2

    problem = OptimizationProblem.from_bounds(objective, [0, 2], [0, 2], [0.25, 2])
    result = lincoa(problem, options=LincoaOptions(retain_model=True, n_interpolation_points=3))
    assert result.success
    assert result.counts.objective == len(evaluated)
    assert problem.bounds.contains(evaluated).all()
    assert_allclose(result.point, [0.03, 2])
    for record in result.history:
        assert isinstance(record, LincoaIteration)
        points, values = record.interpolation_points, record.interpolation_values
        assert points is not None and values is not None and points.shape == (3, 1)
        assert not points.flags.writeable and not values.flags.writeable
        assert record.model_gradient is not None and record.model_hessian is not None
        offset = points - record.model_center
        change = np.sum(
            offset * (record.model_gradient + 0.5 * offset @ record.model_hessian), axis=1
        )
        assert_allclose(values, (record.model_center[0] - 0.03) ** 2 + change, atol=1e-14)


def test_fixed_box_and_rounded_step_give_distinct_results() -> None:
    """Only a genuinely fixed box can converge without separate interpolation points."""
    for upper in (1e30, np.inf):
        problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1e30], [1e30], [upper])
        result = lincoa(problem)
        assert result.feasible and result.counts.objective == 1
        if np.isfinite(upper):
            assert result.success and result.counts.subproblems == 0
        else:
            assert not result.success
            assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS


@pytest.mark.parametrize("budget", [0, 3, 5])
def test_budget_preserves_the_feasible_center(budget: int) -> None:
    """A denied row never promotes a better infeasible initialization sample."""
    observed: list[FloatArray] = []
    problem = _two_faces()

    def objective(x: FloatArray) -> FloatArray:
        observed.extend(x)
        return np.sum((x - [0.3, 0.7]) ** 2, axis=1)

    problem = replace(problem, objective=objective, evaluation_budget=EvaluationBudget(budget))
    result = lincoa(problem, options=LincoaOptions(max_evaluations=5))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == len(observed) == budget
    if budget:
        assert result.final_constraints is not None and result.feasible
        assert_allclose(result.point, [0, 0])
        assert result.objective_value == pytest.approx(0.58)
    else:
        assert result.final_constraints is None and result.feasible is None
        assert np.isnan(result.objective_value)


def test_iteration_limit_and_stop_priority() -> None:
    """A zero limit keeps only the start and a callback stop takes priority over convergence."""
    result = lincoa(_two_faces(), options=LincoaOptions(max_iterations=0))
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.counts.objective == 1 and not result.history
    seen: list[LincoaIteration] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, LincoaIteration)
        seen.append(record)
        return record.step_kind == "converged"

    options = LincoaOptions(stop_callback=stop, history_stride=3, history_limit=1)
    result = lincoa(_two_faces(), options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.history == (seen[-1],)
    assert len(seen) == result.n_iterations > 1


def test_reject_invalid_problem_and_options() -> None:
    """LINCOA rejects infeasible starts, unsupported constraints and invalid model settings."""
    problem = _two_faces()
    with pytest.raises(ValueError, match="feasible initial"):
        lincoa(replace(problem, initial_design=np.array([1.0, 0.0])))
    with pytest.raises(ValueError, match="nonlinear constraints"):
        lincoa(replace(problem, constraints=NonlinearConstraints(inequality=lambda x: x[:, 0])))
    with pytest.raises(ValueError, match="n_interpolation_points"):
        lincoa(problem, options=LincoaOptions(n_interpolation_points=7))
    with pytest.raises(ValueError, match="final_radius"):
        LincoaOptions(initial_radius=0.1, final_radius=1.0)
