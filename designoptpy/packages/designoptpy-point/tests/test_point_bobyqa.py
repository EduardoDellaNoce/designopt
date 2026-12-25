# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check BOBYQA's box steps, interpolation geometry and observed results."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods import bobyqa as solver
from designoptpy.point.methods._quadratic_interpolation import _initial_points
from designoptpy.point.methods.bobyqa import BobyqaIteration, BobyqaOptions, bobyqa
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("number", [1, 5, 7])
def test_bounded_reference_minima(number: int) -> None:
    """Added bounds preserve the published Moré-Garbow-Hillstrom minima."""
    case = more_garbow_hillstrom(number)
    problem = case.problem.to_optimization_problem()
    extent = np.full(len(case.design), 10.0)
    result = bobyqa(replace(problem, bounds=Bounds(-extent, extent)))
    assert result.success and result.feasible
    assert_allclose(result.point, case.design, atol=1e-5)
    assert result.objective_value == pytest.approx(case.value, abs=1e-10)
    final = result.history[-1]
    assert isinstance(final, BobyqaIteration)
    assert final.radius == BobyqaOptions().final_radius
    assert final.model_hessian is None
    assert result.counts.gradient == result.counts.hessian == 0


@pytest.mark.parametrize("count", [4, None, 6])
def test_bounded_trials_and_models(count: int | None) -> None:
    """Both step types respect bounds and omit fixed coordinates from the model."""
    lower = np.array([-1.0, 7.0, -2.0])
    upper = np.array([1.0, 7.0, 2.0])
    observed = 0

    def objective(x: FloatArray) -> FloatArray:
        nonlocal observed
        assert np.all((lower <= x) & (x <= upper))
        observed += len(x)
        return (x[:, 0] - 2) ** 2 + 3 * (x[:, 2] + 0.25) ** 2

    problem = OptimizationProblem.from_bounds(objective, [-0.95, 7, 2], lower, upper)
    options = BobyqaOptions(retain_model=True, n_interpolation_points=count)
    result = bobyqa(problem, options=options)
    assert result.success and result.final_constraints is not None
    assert result.counts.objective == observed
    assert_allclose(result.point, [1, 7, -0.25], atol=2e-6)
    kinds = set()
    for record in result.history:
        assert isinstance(record, BobyqaIteration)
        kinds.add(record.step_kind)
        assert record.trust_radius >= record.radius >= options.final_radius
        points = record.interpolation_points
        values = record.interpolation_values
        assert points is not None and values is not None
        assert points.shape == (count or 5, 3)
        assert not points.flags.writeable and not values.flags.writeable
        assert record.model_gradient is not None and record.model_hessian is not None
        assert record.model_gradient[1] == 0 and not record.model_hessian[1].any()
        steps = points - record.model_center
        change = np.sum(
            steps * (record.model_gradient + 0.5 * steps @ record.model_hessian), axis=1
        )
        assert_allclose(change, values - values.min(), atol=1e-11)
        if record.trial_point is not None:
            length = np.linalg.norm(record.trial_point - record.model_center)
            assert length <= record.trust_radius + 1e-14
    assert {"trust-region", "geometry"} <= kinds


def test_search_continues_on_a_box_face() -> None:
    """After one coordinate hits a bound, the trust step adjusts the coupled coordinate."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 2) ** 2 + (x[:, 0] + x[:, 1] - 2) ** 2,
        [0, 0],
        [-2, -2],
        [1.5, 2],
    )
    options = BobyqaOptions(n_interpolation_points=6, max_iterations=1)
    result = bobyqa(problem, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert_allclose(result.point, [1.5, 0.5], atol=1e-12)


def _quadratic() -> OptimizationProblem:
    """The minimizer lies off the first coordinate axis."""
    return OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2 + (x[:, 1] - 2) ** 2, [0, 0], [-3, -3], [3, 3]
    )


@pytest.mark.parametrize("budget", [6, 100])
def test_rescue_of_collinear_samples(monkeypatch: pytest.MonkeyPatch, budget: int) -> None:
    """RESCUE retains independent observations and recovers the missing direction."""

    def collinear(
        start: FloatArray, first: FloatArray, second: FloatArray, count: int
    ) -> FloatArray:
        # Force actual rank loss once. Leave the model and its rank test intact.
        monkeypatch.setattr(solver, "_initial_points", _initial_points)
        return np.array([[0, 0], [1, 0], [-1, 0], [2, 0], [-2, 0]], dtype=float)

    monkeypatch.setattr(solver, "_initial_points", collinear)
    options = BobyqaOptions(retain_model=True, max_evaluations=budget)
    result = bobyqa(_quadratic(), options=options)
    if budget == 6:
        assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
        assert result.counts.objective == budget
        assert result.final_constraints is not None
        assert_allclose(result.point, [0, 1])
        return
    assert result.success
    assert_allclose(result.point, [0, 2], atol=1e-6)
    rebuilt = result.history[0]
    assert isinstance(rebuilt, BobyqaIteration) and rebuilt.step_kind == "rescue"
    assert rebuilt.rescue_evaluations == 2
    assert rebuilt.interpolation_points is not None
    assert np.linalg.matrix_rank(rebuilt.interpolation_points - rebuilt.model_center) == 2


@pytest.mark.parametrize("budget", [0, 2, 5])
def test_budget_preserves_admitted_observations(budget: int) -> None:
    """A denied initialization or trial row preserves only the observed evidence."""
    problem = replace(_quadratic(), evaluation_budget=EvaluationBudget(budget))
    result = bobyqa(problem)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0 and result.counts.objective == budget
    if budget:
        assert result.final_constraints is not None and result.feasible
        assert result.objective_value == (4 if budget == 2 else 1)
    else:
        assert result.final_constraints is None and result.feasible is None
        assert np.isnan(result.objective_value)


def test_iteration_limit_and_stop_priority() -> None:
    """A zero limit keeps the start and a callback stop takes priority over convergence."""
    result = bobyqa(_quadratic(), options=BobyqaOptions(max_iterations=0))
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.counts.objective == 1 and not result.history
    seen: list[BobyqaIteration] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, BobyqaIteration)
        seen.append(record)
        return record.step_kind == "converged"

    options = BobyqaOptions(stop_callback=stop, history_stride=3, history_limit=1)
    result = bobyqa(_quadratic(), options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.history == (seen[-1],)
    assert len(seen) == result.n_iterations > 1


def test_fixed_box_and_rounded_steps() -> None:
    """A fixed box has a solution but a step below coordinate precision cannot prove one."""
    problem = _quadratic()
    fixed = replace(problem, bounds=Bounds(np.zeros(2), np.zeros(2)))
    result = bobyqa(fixed)
    assert result.success and result.counts.objective == 1
    assert result.n_iterations == result.counts.subproblems == 0
    large = replace(
        problem,
        bounds=Bounds(np.array([0, -3]), np.array([2e30, 3])),
        initial_design=np.array([[1e30, 0.0]]),
    )
    result = bobyqa(large)
    assert result.status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert not result.success and result.counts.objective == 1


def test_reject_unsupported_domains_and_sample_counts() -> None:
    """Invalid domains and impossible model sizes fail before evaluation."""
    problem = _quadratic()
    with pytest.raises(ValueError, match="finite bounds"):
        bobyqa(replace(problem, bounds=Bounds(np.full(2, -np.inf), np.full(2, 3))))
    with pytest.raises(ValueError, match="initial_radius"):
        bobyqa(problem, options=BobyqaOptions(initial_radius=3.1))
    with pytest.raises(ValueError, match="constraints"):
        bobyqa(replace(problem, constraints=NonlinearConstraints(inequality=lambda x: x[:, 0])))
    with pytest.raises(ValueError, match="constraints"):
        bobyqa(replace(problem, linear_constraints=LinearConstraints(dimension=2)))
    for count in (3, 7):
        with pytest.raises(ValueError, match="n_interpolation_points"):
            bobyqa(problem, options=BobyqaOptions(n_interpolation_points=count))
    fixed = replace(
        problem,
        bounds=Bounds(np.zeros(2), np.zeros(2)),
        objective=lambda x: pytest.fail("A fixed box cannot supply three distinct samples."),
    )
    with pytest.raises(ValueError, match="n_interpolation_points"):
        bobyqa(fixed, options=BobyqaOptions(n_interpolation_points=3))
    with pytest.raises(ValueError, match="final_radius"):
        BobyqaOptions(initial_radius=0.1, final_radius=1.0)
