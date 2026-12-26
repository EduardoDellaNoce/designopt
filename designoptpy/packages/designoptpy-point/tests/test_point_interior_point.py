# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the interior-point step, feasibility restoration and convergence evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import Bounds, NonlinearConstraints, OptimizationProblem, OptimizationStatus
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.constrained import StationarityOptions
from designoptpy.point.methods.interior_point import (
    InteriorPointIteration,
    InteriorPointOptions,
    interior_point,
)
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("number", [71, 72, 76, 100, 106])
def test_published_minimum_and_active_set(number: int) -> None:
    """A small objective error alone must not qualify a Hock-Schittkowski solution."""
    case = hock_schittkowski(number)
    result = interior_point(case.problem)
    assert result.status is OptimizationStatus.CONVERGED and result.success
    assert result.objective_value == pytest.approx(case.value, abs=1e-6)
    assert result.kkt is not None and result.kkt.scaled_error <= 1e-6
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    assert result.final_constraints is not None and result.final_constraints.feasible()[0]
    active: set[str] = set()
    for prefix, distance in (
        ("lower", result.point - case.problem.bounds.lower),
        ("upper", case.problem.bounds.upper - result.point),
        ("g", -result.final_constraints.inequality[0]),
    ):
        active.update(f"{prefix}{i + 1}" for i in np.flatnonzero(np.abs(distance) <= 1e-6))
    assert active == set(case.active_set)


def test_negative_curvature_requires_a_primal_shift() -> None:
    """A concave quadratic needs corrected inertia to descend toward the nearest bound."""
    problem = OptimizationProblem.from_bounds(lambda x: -(x[:, 0] ** 2), [1.0], [-2.0], [2.0])
    result = interior_point(problem, hessian_function=lambda x, y, w: -2 * np.eye(1))
    assert result.success
    np.testing.assert_allclose(result.point, [2.0], atol=1e-6)
    assert any(isinstance(i, InteriorPointIteration) and i.delta_w > 0 for i in result.history)


def test_dependent_equalities_use_dual_regularization() -> None:
    """Duplicate equality gradients must not make a consistent Newton system unsolvable."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 2) ** 2,
        np.zeros(1),
        Bounds(np.array([-3.0]), np.array([3.0])),
        NonlinearConstraints(equality=lambda x: np.column_stack((x[:, 0] - 1, 2 * x[:, 0] - 2))),
    )
    result = interior_point(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [1.0], atol=1e-6)
    assert any(isinstance(i, InteriorPointIteration) and i.delta_c > 0 for i in result.history)


def test_restoration_identifies_an_infeasible_stationary_candidate() -> None:
    """Restoration verifies violation stationarity before reporting local infeasibility."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 2) ** 2,
        np.zeros(1),
        Bounds(np.array([-3.0]), np.array([3.0])),
        NonlinearConstraints(equality=lambda x: 1 + (x[:, 0] - 1) ** 2),
    )
    result = interior_point(problem)
    assert result.status is OptimizationStatus.INFEASIBLE and not result.success
    assert "infeasible stationary candidate" in result.message
    assert any(isinstance(i, InteriorPointIteration) and i.restoration for i in result.history)
    np.testing.assert_allclose(result.point, [1.0], atol=1e-6)
    assert result.constraint_violation == pytest.approx(1.0)


@pytest.mark.parametrize("hessian", ["bfgs", "lbfgs"])
def test_adaptive_barrier_with_damped_updates(hessian: Literal["bfgs", "lbfgs"]) -> None:
    """Damped secants and affine probing must preserve the constrained optimum."""
    case = hock_schittkowski(71)
    options = InteriorPointOptions(mu_strategy="adaptive", hessian=hessian, memory=2)
    result = interior_point(case.problem, options=options)
    assert result.success and result.objective_value == pytest.approx(case.value, abs=1e-6)
    assert result.counts.hessian == 0 and result.counts.subproblems > result.n_iterations
    for item in result.history:
        assert isinstance(item, InteriorPointIteration)
        assert np.all(case.problem.bounds.lower < item.point)
        assert np.all(item.point < case.problem.bounds.upper)
        assert 0 < item.primal_step <= 1 and 0 < item.dual_step <= 1


def test_verification_failure_blocks_convergence() -> None:
    """Passing the scaled residual test cannot replace the independent linear program."""
    problem = hock_schittkowski(71).problem
    options = InteriorPointOptions(stationarity=StationarityOptions(simplex_max_iterations=0))
    result = interior_point(problem, options=options)
    assert result.kkt is not None and result.kkt.scaled_error <= options.tolerance
    assert result.status is OptimizationStatus.STALLED and not result.success
    assert result.stationarity_evidence is not None and not result.stationarity_evidence.stationary


def test_denied_verification_keeps_accepted_observation() -> None:
    """A pushed start needs a counted gradient at the original design to verify stationarity."""
    problem = hock_schittkowski(71).problem
    options = InteriorPointOptions(max_evaluations=10000)
    reference = interior_point(problem, options=options)
    assert reference.success
    rows = reference.counts.objective + reference.counts.constraints
    result = interior_point(problem, options=replace(options, max_evaluations=rows - 1))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert "stationarity" in result.message
    assert result.stationarity_evidence is None
    np.testing.assert_array_equal(result.point, reference.point)
    assert result.counts.objective + result.counts.constraints <= rows - 1


def test_callback_and_fixed_coordinate_without_retained_history() -> None:
    """History limits must not suppress a callback or move fixed coordinates."""
    records: list[IterationRecord] = []

    def objective(x: FloatArray) -> FloatArray:
        assert np.all(x[:, 1] == 3)
        return (x[:, 0] - 2) ** 2

    def stop(record: IterationRecord) -> bool:
        records.append(record)
        return True

    problem = OptimizationProblem.from_bounds(objective, [0.0, 3.0], [0.0, 3.0], [4.0, 3.0])
    options = InteriorPointOptions(history_limit=0, stop_callback=stop)
    result = interior_point(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.history
    assert len(records) == result.n_iterations == 1
    np.testing.assert_array_equal(records[0].point, result.point)


@pytest.mark.parametrize("target", [1.0, 1.08])
def test_small_barrier_keeps_multipliers_positive(target: float) -> None:
    """Rounding the fraction or its product must not erase positive multipliers."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - target) ** 2, [1.0], [0.0], [2.0]
    )
    result = interior_point(
        problem,
        options=InteriorPointOptions(initial_mu=1e-20),
        gradient_function=lambda f, x: 2 * (x - target),
        hessian_function=lambda x, y, w: 2 * np.eye(1),
    )
    assert result.status is OptimizationStatus.CONVERGED and result.success
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary


def test_barrier_options_reject_invalid_controls() -> None:
    """An invalid barrier or update control must name the field before model work."""
    with pytest.raises(ValueError, match="bound_push"):
        InteriorPointOptions(bound_push=0.5)
    with pytest.raises(ValueError, match="initial_mu"):
        InteriorPointOptions(initial_mu=np.inf)
    with pytest.raises(ValueError, match="memory"):
        InteriorPointOptions(memory=0)
