# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the Byrd-Omojokun step, barrier and independent convergence evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import NonlinearConstraints, OptimizationProblem, OptimizationStatus
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.constrained import StationarityOptions
from designoptpy.point.methods.trust_region_sqp import (
    TrustRegionSqpIteration,
    TrustRegionSqpOptions,
    trust_region_sqp,
)
from designoptpy.point.results import IterationRecord


@pytest.mark.parametrize("number", [15, 18, 71, 72, 76, 100, 106])
def test_reference_value_and_active_set(number: int) -> None:
    """The merit reduction alone cannot qualify a Hock-Schittkowski solution."""
    case = hock_schittkowski(number)
    result = trust_region_sqp(case.problem)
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
    assert result.radius > 0
    last = result.history[-1]
    assert isinstance(last, TrustRegionSqpIteration)
    assert result.reduction_ratio == last.reduction_ratio


def test_normal_step_alone_can_raise_the_objective() -> None:
    """Dependent equality rows can force a pure normal step against the objective."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0.0],
        [-np.inf],
        [np.inf],
        constraints=NonlinearConstraints(
            equality=lambda x: np.column_stack((x[:, 0] - 2, 2 * x[:, 0] - 4))
        ),
    )
    result = trust_region_sqp(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [2], atol=1e-6)
    first = result.history[0]
    assert isinstance(first, TrustRegionSqpIteration)
    np.testing.assert_allclose(first.normal_step, [0.8 * first.radius])
    assert first.accepted and first.mu == 0
    for item in result.history:
        assert isinstance(item, TrustRegionSqpIteration)
        assert not np.any(item.tangential_step)
        assert item.predicted_reduction > 0


def test_tangent_preserves_linearized_feasibility_and_radius() -> None:
    """Negative curvature must stop at the remaining radius in the null space."""
    problem = OptimizationProblem.from_bounds(
        lambda x: -(x[:, 1] ** 2) - x[:, 1],
        [0.0, 0.0],
        [-np.inf] * 2,
        [np.inf] * 2,
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 0.6),
    )
    result = trust_region_sqp(problem, options=TrustRegionSqpOptions(max_iterations=1))
    first = result.history[0]
    assert isinstance(first, TrustRegionSqpIteration)
    np.testing.assert_allclose(first.normal_step, [0.6, 0.0], atol=1e-8)
    np.testing.assert_allclose(first.tangential_step, [0.0, 0.8], atol=1e-8)
    assert first.accepted and result.radius > first.radius
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success


def test_stationary_start_needs_no_primal_step() -> None:
    """An equality multiplier or a change of barrier weight can suffice at the start."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [1.0],
        [-np.inf],
        [np.inf],
        constraints=NonlinearConstraints(equality=lambda x: x[:, 0] - 1),
    )
    result = trust_region_sqp(problem)
    assert result.success and result.n_iterations == 0
    centered = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [0.0], [-1.0], [1.0])
    result = trust_region_sqp(centered)
    assert result.success and result.point[0] == 0.0


def test_stationary_violation_is_not_convergence() -> None:
    """A positive minimum of the violation needs evidence before a local infeasibility report."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 2) ** 2,
        [0.0],
        [-3.0],
        [3.0],
        constraints=NonlinearConstraints(equality=lambda x: 1 + (x[:, 0] - 1) ** 2),
    )
    result = trust_region_sqp(problem)
    assert result.status is OptimizationStatus.INFEASIBLE and not result.success
    assert "infeasible stationary candidate" in result.message
    np.testing.assert_allclose(result.point, [1.0], atol=1e-6)


@pytest.mark.parametrize("hessian", ["sr1", "bfgs"])
def test_adaptive_barrier_with_secants(hessian: Literal["sr1", "bfgs"]) -> None:
    """Affine probing and secant models must preserve the constrained optimum."""
    case = hock_schittkowski(71)
    options = TrustRegionSqpOptions(hessian=hessian, mu_strategy="adaptive")
    result = trust_region_sqp(case.problem, options=options)
    assert result.success and result.objective_value == pytest.approx(case.value, abs=1e-6)
    assert result.counts.hessian == 0 and result.counts.subproblems > result.n_iterations
    for item in result.history:
        assert isinstance(item, TrustRegionSqpIteration)
        assert np.all(case.problem.bounds.lower < item.point)
        assert np.all(item.point < case.problem.bounds.upper)
        assert 0 < item.step_fraction <= 1


def test_failed_or_denied_verification_blocks_convergence() -> None:
    """Neither a failed verification nor its row budget may leave a convergence claim."""
    problem = hock_schittkowski(71).problem
    options = TrustRegionSqpOptions(
        max_evaluations=10000, stationarity=StationarityOptions(simplex_max_iterations=0)
    )
    failed = trust_region_sqp(problem, options=options)
    assert failed.kkt is not None and failed.kkt.scaled_error <= options.tolerance
    assert failed.status is OptimizationStatus.STALLED and not failed.success
    assert failed.stationarity_evidence is not None and not failed.stationarity_evidence.stationary
    cap = failed.counts.objective + failed.counts.constraints - 1
    denied = trust_region_sqp(problem, options=replace(options, max_evaluations=cap))
    assert denied.status is OptimizationStatus.MAX_EVALUATIONS and not denied.success
    assert "stationarity" in denied.message and denied.stationarity_evidence is None
    assert denied.counts.objective + denied.counts.constraints <= cap
    np.testing.assert_array_equal(denied.point, failed.point)


def test_callback_observes_bounded_steps_without_history() -> None:
    """Thinning must preserve callbacks and fixed coordinates at every evaluation."""
    rows: list[float] = []
    records: list[IterationRecord] = []

    def objective(x: FloatArray) -> FloatArray:
        assert np.all(x[:, 1] == 3)
        assert np.all((x[:, 0] >= 0) & (x[:, 0] <= 1))
        rows.extend(x[:, 0])
        return (x[:, 0] - 2) ** 2

    def stop(record: IterationRecord) -> bool:
        records.append(record)
        return True

    problem = OptimizationProblem.from_bounds(objective, [0.0, 3.0], [0.0, 3.0], [1.0, 3.0])
    result = trust_region_sqp(
        problem, options=TrustRegionSqpOptions(history_limit=0, stop_callback=stop)
    )
    assert result.status is OptimizationStatus.STOPPED and not result.history
    assert result.counts.objective == len(rows)
    assert len(records) == result.n_iterations == 1
    np.testing.assert_array_equal(records[0].point, result.point)


def test_invalid_radius_and_barrier_parameters() -> None:
    """Invalid scales must fail before model evaluation."""
    with pytest.raises(ValueError, match="initial_radius"):
        TrustRegionSqpOptions(initial_radius=0.0)
    with pytest.raises(ValueError, match="maximum_radius"):
        TrustRegionSqpOptions(maximum_radius=0.1)
    with pytest.raises(ValueError, match="initial_mu"):
        TrustRegionSqpOptions(initial_mu=np.inf)
