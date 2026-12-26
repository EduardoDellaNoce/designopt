# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Behavior of the homogeneous conic predictor-corrector solver."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from designoptpy.point.methods.conic_interior_point import (
    ConicInteriorPointIteration,
    ConicInteriorPointOptions,
    solve_conic_program,
)
from designoptpy.point.program_models import (
    ConicProgram,
    NonnegativeCone,
    PositiveSemidefiniteCone,
    SecondOrderCone,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


def _ball() -> ConicProgram:
    """Enclose an acute triangle. Its circumcenter lies inside the triangle."""
    return ConicProgram(
        np.array([1.0, 0.0, 0.0]),
        np.empty((0, 3)),
        np.empty(0),
        np.tile(-np.eye(3), (3, 1)),
        np.array([0.0, 0.0, 0.0, 0.0, -6.0, 0.0, 0.0, -3.0, -4.0]),
        (SecondOrderCone(3),) * 3,
    )


def test_minimum_enclosing_ball() -> None:
    """The three distances at the optimum must equal the circumradius."""
    program = _ball()
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.OPTIMAL and result.success and result.feasible
    np.testing.assert_allclose(result.point, [3.125, 3.0, 0.875], atol=1e-7)
    np.testing.assert_allclose(program.G.T @ result.cone_multipliers, -program.c, atol=1e-9)
    assert result.dual_lower_bound == pytest.approx(-program.h @ result.cone_multipliers)
    assert result.duality_gap is not None and abs(result.duality_gap) < 1e-8
    assert result.n_iterations == result.counts.subproblems
    assert result.elapsed_seconds is not None and result.elapsed_seconds >= 0.0
    assert result.problem.evaluate_constraints(result.point).feasible().all()


def test_portfolio_with_risk_limit() -> None:
    """The return-maximizing portfolio uses the full budget and risk allowance."""
    program = ConicProgram(
        np.array([-1.0, -2.0]),
        np.ones((1, 2)),
        np.ones(1),
        np.vstack((np.zeros((1, 2)), -np.eye(2), -np.eye(2))),
        np.array([np.sqrt(0.625), 0.0, 0.0, 0.0, 0.0]),
        (SecondOrderCone(3), NonnegativeCone(2)),
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [0.25, 0.75], atol=1e-8)
    np.testing.assert_allclose(
        program.c
        + program.G.T @ result.cone_multipliers
        + program.A.T @ result.equality_multipliers,
        0.0,
        atol=1e-9,
    )


def test_lovasz_theta_of_five_cycle() -> None:
    """The trace-one matrix with zeros on edges attains theta(C5) = sqrt(5)."""
    cone = PositiveSemidefiniteCone(5)
    # The objective maximizes the sum of all matrix entries.
    trace = cone.pack(np.eye(5))
    edges = np.zeros((5, cone.dimension))
    for i in range(5):
        edge = np.zeros((5, 5))
        j = (i + 1) % 5
        edge[i, j] = edge[j, i] = 0.5
        edges[i] = cone.pack(edge)
    program = ConicProgram(
        -cone.pack(np.ones((5, 5))),
        np.vstack((trace, edges)),
        np.r_[1.0, np.zeros(5)],
        -np.eye(cone.dimension),
        np.zeros(cone.dimension),
        (cone,),
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.OPTIMAL
    assert -result.objective_value == pytest.approx(np.sqrt(5.0), abs=1e-8)
    assert np.linalg.eigvalsh(cone.unpack(result.point))[0] >= -1e-9
    assert np.linalg.eigvalsh(cone.unpack(result.cone_multipliers))[0] >= 0.0
    np.testing.assert_allclose(program.A @ result.point, program.b, atol=1e-9)


def test_separating_multiplier_can_have_negative_entries() -> None:
    """An impossible constant cone block needs a signed separating direction."""
    program = ConicProgram(
        np.zeros(1),
        np.empty((0, 1)),
        np.empty(0),
        np.zeros((3, 1)),
        np.array([0.0, 3.0, 4.0]),
        (SecondOrderCone(3),),
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success and not result.feasible
    certificate = result.infeasibility_certificate
    assert certificate is not None
    z = certificate.cone_multipliers
    assert z[0] >= np.linalg.norm(z[1:])
    assert certificate.contradiction == pytest.approx(-program.h @ z)
    assert certificate.contradiction > 0.0


def test_unbounded_ray_has_a_feasible_origin() -> None:
    """A positive semidefinite recession matrix allows arbitrary improvement from zero."""
    program = ConicProgram(
        -np.ones(1),
        np.empty((0, 1)),
        np.empty(0),
        np.array([[-1.0], [0.0], [0.0]]),
        np.zeros(3),
        (PositiveSemidefiniteCone(2),),
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.UNBOUNDED
    assert result.feasible and not result.success
    assert result.unbounded_ray is not None and result.unbounded_ray[0] > 0
    assert result.point[0] >= 0 and result.dual_infeasibility_ray is None


@pytest.mark.parametrize("cost", [0.0, -1.0])
def test_weak_infeasibility_has_no_primal_certificate(cost: float) -> None:
    """A fixed zero diagonal forbids any nonzero off-diagonal, however small."""
    program = ConicProgram(
        np.array([cost]),
        np.empty((0, 1)),
        np.empty(0),
        np.array([[-1.0], [0.0], [0.0]]),
        np.array([0.0, 1e-8, 0.0]),
        (PositiveSemidefiniteCone(2),),
    )
    result = solve_conic_program(program, options=ConicInteriorPointOptions(max_iterations=20))
    if cost < 0:
        assert result.status is OptimizationStatus.DUAL_INFEASIBLE
        assert result.dual_infeasibility_ray is not None and result.dual_infeasibility_ray[0] > 0
    else:
        assert result.status in (
            OptimizationStatus.MAX_ITERATIONS,
            OptimizationStatus.NUMERICAL_ERROR,
        )
    assert not result.success and not result.feasible and result.unbounded_ray is None
    assert result.infeasibility_certificate is None and result.duality_gap is None


def test_equalities_do_not_open_an_infeasible_matrix_face() -> None:
    """Two equalities force the first diagonal to zero despite cancellation."""
    program = ConicProgram(
        np.zeros(4),
        np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]),
        np.array([1.0, 1.0, 1e-8]),
        np.hstack((-np.eye(3), np.zeros((3, 1)))),
        np.zeros(3),
        (PositiveSemidefiniteCone(2),),
    )
    result = solve_conic_program(program)
    assert result.status in (OptimizationStatus.MAX_ITERATIONS, OptimizationStatus.NUMERICAL_ERROR)
    assert not result.feasible and not result.success
    assert result.duality_gap is None and result.dual_lower_bound is None


def test_nonrepresentable_witness_rounds_both_bounds_outward() -> None:
    """A rounded solution of 3 x = 1 cannot give a zero floating-point gap."""
    program = ConicProgram(
        np.ones(1), np.array([[3.0]]), np.ones(1), np.empty((0, 1)), np.empty(0), ()
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.dual_lower_bound is not None and result.duality_gap is not None
    assert result.dual_lower_bound < Fraction(1, 3) < result.objective_value
    assert result.duality_gap >= result.objective_value - result.dual_lower_bound


def test_nearly_parallel_constraint_cannot_bound_the_objective() -> None:
    """The direction (1 + 1e-10, -1) preserves the row and reduces the cost."""
    program = ConicProgram(
        -np.ones(2),
        np.empty((0, 2)),
        np.empty(0),
        np.array([[1.0, 1.0 + 1e-10]]),
        np.zeros(1),
        (NonnegativeCone(1),),
    )
    result = solve_conic_program(program)
    assert result.status in (
        OptimizationStatus.UNBOUNDED,
        OptimizationStatus.MAX_ITERATIONS,
        OptimizationStatus.NUMERICAL_ERROR,
    )
    assert not result.success
    assert result.duality_gap is None and result.dual_lower_bound is None


def test_tiny_blocking_slope_prevents_an_unbounded_claim() -> None:
    """The scalar inequality still limits the improving direction at a distant point."""
    program = ConicProgram(
        -np.ones(1),
        np.empty((0, 1)),
        np.empty(0),
        np.array([[1e-14]]),
        np.ones(1),
        (NonnegativeCone(1),),
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.point[0] == pytest.approx(1e14)
    assert result.dual_infeasibility_ray is None and result.unbounded_ray is None


def test_tiny_uncancelled_dual_term_prevents_optimality() -> None:
    """A free coordinate can offset the entire cost despite its small coefficient."""
    program = ConicProgram(
        np.array([-1.0, 0.0]),
        np.empty((0, 2)),
        np.empty(0),
        np.array([[1.0, 1e-14]]),
        np.zeros(1),
        (NonnegativeCone(1),),
    )
    result = solve_conic_program(program)
    assert result.status is OptimizationStatus.UNBOUNDED
    assert result.unbounded_ray is not None
    assert program.c @ result.unbounded_ray < 0
    assert (program.G @ result.unbounded_ray)[0] <= 0.0


def test_conic_stop_callback_runs_without_retained_history() -> None:
    """A callback stop keeps counts but cannot produce a certificate."""
    calls: list[int] = []

    def stop(record: IterationRecord) -> bool:
        """Stop after the second predictor-corrector pair."""
        assert isinstance(record, ConicInteriorPointIteration)
        assert record.tau > 0 and record.kappa > 0 and record.complementarity > 0
        calls.append(record.iteration)
        return len(calls) == 2

    options = ConicInteriorPointOptions(retain_history=False, stop_callback=stop)
    result = solve_conic_program(_ball(), options=options)
    assert result.status is OptimizationStatus.STOPPED
    assert calls == [1, 2] and result.history == ()
    assert result.counts.subproblems == result.n_iterations == 2
    assert not result.success and result.duality_gap is None


def test_conic_iteration_limit_and_invalid_fraction() -> None:
    """An iteration limit cannot certify a partial iterate or bypass option validation."""
    with pytest.raises(ValueError, match="step_fraction"):
        ConicInteriorPointOptions(step_fraction=1.0)
    options = ConicInteriorPointOptions(max_iterations=4, history_stride=2, history_limit=2)
    result = solve_conic_program(_ball(), options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert [record.iteration for record in result.history] == [2, 4]
    assert result.budget_exhausted and not result.success
    assert result.duality_gap is None
