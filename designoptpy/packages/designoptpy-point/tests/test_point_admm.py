# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the alternating direction method of multipliers (ADMM) and its evidence."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import (
    AdmmIteration,
    AdmmOptions,
    Bounds,
    QuadraticProgram,
    solve_quadratic_program,
)
from designoptpy.point.benchmarks import maros_meszaros
from designoptpy.point.results import IterationRecord, OptimizationStatus


@pytest.mark.parametrize("name", ["HS21", "HS35", "HS51"])
def test_polishing_certifies_reference_minima(name: str) -> None:
    """Bounds, mixed rows and equalities retain the Maros-Meszaros optima and offsets."""
    case = maros_meszaros(name)
    result = solve_quadratic_program(case.problem, np.zeros(len(case.design)), method="admm")
    assert result.status is OptimizationStatus.OPTIMAL and result.success and result.feasible
    assert_allclose(result.point, case.design, atol=1e-10)
    assert result.objective_value == pytest.approx(case.value, abs=1e-10)
    proof = result.optimality_certificate
    assert proof is not None and proof.certified
    assert proof.dual_lower_bound == pytest.approx(case.value, abs=1e-10)
    assert result.counts.objective == result.counts.constraints == 0
    assert result.counts.subproblems == result.n_iterations + 1
    assert result.elapsed_seconds is not None and result.elapsed_seconds >= 0


def test_unpolished_residuals_describe_the_returned_point() -> None:
    """Both residuals pass in caller units even when the stricter feasibility check fails."""
    problem = maros_meszaros("HS35").problem
    result = solve_quadratic_program(
        problem, [0, 0, 0], method="admm", options=AdmmOptions(polish=False)
    )
    assert result.status is OptimizationStatus.CONVERGED and result.success
    assert result.optimality_certificate is None and not result.feasible
    assert result.counts.subproblems == result.n_iterations
    last = result.history[-1]
    assert isinstance(last, AdmmIteration)
    assert_allclose(result.point, last.point)
    normal = np.array([1.0, 1.0, 2.0])
    reaction = normal * result.inequality_multipliers[0]
    stationarity = 2 * problem.quadratic @ result.point + problem.linear + reaction
    assert last.primal_residual == pytest.approx(abs(normal @ result.point - 3.0))
    assert last.dual_residual == pytest.approx(np.max(np.abs(stationarity)))
    assert result.primal_residual == last.primal_residual <= last.primal_limit
    assert result.dual_residual == last.dual_residual <= last.dual_limit


def test_wrong_active_set_keeps_the_qualified_candidate() -> None:
    """An early stop misses the active bound and the unconstrained optimum violates x <= 1."""
    problem = QuadraticProgram(np.eye(1), np.array([-4.0]), 0.0, Bounds(-np.ones(1), np.ones(1)))
    options = AdmmOptions(absolute_tolerance=4, relaxation=0.1)
    result = solve_quadratic_program(problem, [0], method="admm", options=options)
    assert result.status is OptimizationStatus.CONVERGED
    assert result.optimality_certificate is None
    assert result.point[0] < 1 and result.feasible
    assert_allclose(result.point, result.history[-1].point)
    assert result.dual_residual == pytest.approx(abs(2 * result.point[0] - 4))


@pytest.mark.parametrize(
    "linear,gap,options",
    [
        (-1.0, 1.0, AdmmOptions()),
        (0.0, 1e-12, AdmmOptions(absolute_tolerance=1e-16, relative_tolerance=0.0)),
    ],
)
def test_separating_difference_proves_primal_infeasibility(
    linear: float, gap: float, options: AdmmOptions
) -> None:
    """A verified contradiction excludes feasibility even inside the point tolerance."""
    problem = QuadraticProgram(
        np.eye(1),
        np.array([linear]),
        0.0,
        Bounds(np.array([-np.inf]), np.array([np.inf])),
        np.array([[1.0], [-1.0]]),
        np.array([0.0, -gap]),
    )
    result = solve_quadratic_program(problem, [0], method="admm", options=options)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success and not result.feasible
    proof = result.infeasibility_certificate
    assert proof is not None and proof.contradiction > 0
    assert proof.inequality_multipliers[0] == proof.inequality_multipliers[1] > 0
    assert result.optimality_certificate is None


@pytest.mark.parametrize("start", [0.0, 1.0])
def test_descent_direction_needs_a_verified_origin(start: float) -> None:
    """A direction of unbounded descent alone cannot establish primal feasibility."""
    problem = QuadraticProgram(
        np.zeros((2, 2)),
        np.array([-1.0, 0.0]),
        0.0,
        Bounds(np.full(2, -np.inf), np.full(2, np.inf)),
        equality_matrix=np.array([[0.0, 1.0]]),
        equality_rhs=np.array([1.0]),
    )
    result = solve_quadratic_program(problem, [0, start], method="admm")
    assert not result.success and result.optimality_certificate is None
    if start == 1:
        assert result.status is OptimizationStatus.UNBOUNDED
        assert result.feasible and result.point[1] == pytest.approx(1.0)
        assert result.dual_infeasibility_ray is None
        ray = result.unbounded_ray
    else:
        assert result.status is OptimizationStatus.DUAL_INFEASIBLE
        assert result.unbounded_ray is None
        ray = result.dual_infeasibility_ray
    assert ray is not None and ray[0] > 0 and ray[1] == 0


def test_tiny_positive_curvature_prevents_an_unbounded_claim() -> None:
    """A nearly linear objective can reach its iteration limit without a recession ray."""
    problem = QuadraticProgram(
        np.array([[1e-20]]), np.array([-1.0]), 0.0, Bounds(np.array([-np.inf]), np.array([np.inf]))
    )
    result = solve_quadratic_program(
        problem, [0], method="admm", options=AdmmOptions(max_iterations=1, retain_history=False)
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.budget_exhausted and result.n_iterations == 1 and not result.history
    assert result.dual_infeasibility_ray is result.unbounded_ray is None
    assert result.optimality_certificate is None


def test_nonfinite_system_keeps_a_numerical_stop() -> None:
    """An unrepresentable Hessian gives no qualified step or certificate."""
    problem = QuadraticProgram(
        np.array([[1e308]]), np.zeros(1), 0.0, Bounds(-np.ones(1), np.ones(1))
    )
    result = solve_quadratic_program(problem, [0], method="admm")
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
    assert result.n_iterations == 0 and result.primal_residual is result.dual_residual is None
    assert result.optimality_certificate is None


def test_callback_sees_each_step_before_convergence() -> None:
    """History limits never suppress the callback or override its stop at convergence."""
    problem = maros_meszaros("HS35").problem
    seen: list[int] = []

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, AdmmIteration)
        seen.append(record.iteration)
        return record.primal_residual <= record.primal_limit and (
            record.dual_residual <= record.dual_limit
        )

    options = AdmmOptions(stop_callback=stop, history_stride=2, history_limit=1)
    result = solve_quadratic_program(problem, [0, 0, 0], method="admm", options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert seen == list(range(1, result.n_iterations + 1))
    assert len(result.history) == 1 and result.history[0].iteration == seen[-1]
    assert result.optimality_certificate is None


def test_penalty_adaptation_can_be_disabled() -> None:
    """A weak penalty needs adaptation to recover feasibility within a small budget."""
    problem = QuadraticProgram(np.eye(1), np.array([-4.0]), 0.0, Bounds(-np.ones(1), np.ones(1)))
    options = AdmmOptions(rho=1e-6, max_iterations=150)
    adaptive = solve_quadratic_program(problem, [0], method="admm", options=options)
    fixed = solve_quadratic_program(
        problem, [0], method="admm", options=replace(options, adaptive_rho=False)
    )
    assert adaptive.status is OptimizationStatus.OPTIMAL
    assert_allclose(adaptive.inequality_multipliers, [2.0, 0.0])
    assert fixed.status is OptimizationStatus.MAX_ITERATIONS
    assert all(
        isinstance(step, AdmmIteration) and step.rho == options.rho for step in fixed.history
    )


def test_invalid_options_name_the_field() -> None:
    """Invalid domains and non-boolean controls fail before the first step."""
    with pytest.raises(ValueError, match="rho"):
        AdmmOptions(rho=0)
    with pytest.raises(ValueError, match="relaxation"):
        AdmmOptions(relaxation=2)
    with pytest.raises(ValueError, match="relative_tolerance"):
        AdmmOptions(relative_tolerance=np.inf)
    with pytest.raises(TypeError, match="polish"):
        AdmmOptions(polish=1)  # type: ignore[arg-type]
