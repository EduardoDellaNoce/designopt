# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check homogeneous quadratic and linear program solutions and certificates."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import (
    Bounds,
    LinearProgram,
    LPBackendOptions,
    OptimizationStatus,
    QuadraticInteriorPointIteration,
    QuadraticInteriorPointOptions,
    QuadraticProgram,
    benchmarks,
    solve_linear_interior_point,
    solve_quadratic_program,
)


@pytest.mark.parametrize("name", ["HS21", "HS35", "HS51"])
def test_reference_optima_have_checked_gaps(name: str) -> None:
    """The homogeneous objective uses twice the stored quadratic and preserves constants."""
    case = benchmarks.maros_meszaros(name)
    result = solve_quadratic_program(
        case.problem, np.zeros(len(case.design)), method="interior-point"
    )
    assert result.success and result.feasible and result.status is OptimizationStatus.OPTIMAL
    assert_allclose(result.point, case.design, atol=1e-7)
    assert result.objective_value == pytest.approx(case.value, abs=1e-8)
    proof = result.optimality_certificate
    assert proof is not None and proof.certified and proof.primal_feasible
    assert proof.dual_lower_bound == pytest.approx(case.value, abs=1e-8)
    assert result.primal_residual is not None and result.primal_residual < 1e-8
    assert result.dual_residual is not None and result.dual_residual < 1e-8
    assert result.counts.objective == result.counts.constraints == 0
    assert result.counts.subproblems == result.n_iterations
    assert isinstance(result.history[-1], QuadraticInteriorPointIteration)


def test_random_strictly_convex_programs_agree_with_active_set() -> None:
    """The native methods agree on constrained problems with unique optima."""
    rng = np.random.default_rng(1168)
    for _ in range(5):
        factor = rng.normal(size=(4, 4))
        program = QuadraticProgram(
            factor.T @ factor + np.eye(4),
            rng.normal(size=4) * 10,
            0.0,
            Bounds(-np.ones(4), np.ones(4)),
            rng.normal(size=(4, 4)),
            rng.uniform(size=4),
            rng.normal(size=(1, 4)),
            np.zeros(1),
        )
        expected = solve_quadratic_program(program, np.zeros(4))
        result = solve_quadratic_program(program, np.zeros(4), method="interior-point")
        assert expected.success and result.success
        assert_allclose(result.point, expected.point, atol=1e-6)


def test_linear_program_reports_caller_units_and_slacks() -> None:
    """The native linear solver preserves the row order, costs and free bounds."""
    program = LinearProgram(
        np.array([-1.0, -2.0]),
        5.0,
        Bounds(np.zeros(2), np.full(2, np.inf)),
        np.array([[1.0, 1.0], [0.0, 2.0]]),
        np.array([3.0, 4.0]),
    )
    result = solve_linear_interior_point(program)
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.dual_lower_bound == pytest.approx(0.0, abs=1e-8)
    assert result.duality_gap is not None and abs(result.duality_gap) < 1e-8
    assert result.inequality_multipliers is not None
    assert_allclose(result.inequality_multipliers, [1.0, 0.5], atol=1e-8)
    assert_allclose(result.slack_values, [0.0, 0.0, 1.0, 2.0, np.inf, np.inf], atol=1e-8)


def test_small_equality_row_keeps_its_feasibility_scale() -> None:
    """A small row multiplier must not turn a violated equality into a feasible design."""
    program = LinearProgram(
        np.zeros(1),
        0.0,
        Bounds(np.full(1, -np.inf), np.full(1, np.inf)),
        equality_matrix=np.array([[1e-14]]),
        equality_rhs=np.array([1e-14]),
    )
    result = solve_linear_interior_point(program)
    assert result.success
    assert_allclose(result.point, [1.0], rtol=1e-8)


def test_verified_contradiction_precedes_tolerance_based_optimality() -> None:
    """A narrow conflict must defeat apparent optimality through both public entry points."""
    bounds = Bounds(np.full(1, -np.inf), np.full(1, np.inf))
    rows = np.array([[1.0], [-1.0]])
    limits = np.array([0.0, -1e-10])
    linear = LinearProgram(np.zeros(1), 0.0, bounds, rows, limits)
    quadratic = QuadraticProgram(np.zeros((1, 1)), np.zeros(1), 0.0, bounds, rows, limits)
    lp = solve_linear_interior_point(linear)
    qp = solve_quadratic_program(quadratic, [0.0], method="interior-point")
    for result in (lp, qp):
        assert result.status is OptimizationStatus.INFEASIBLE
        assert not result.success and not result.feasible
        proof = result.infeasibility_certificate
        assert proof is not None and proof.contradiction > 0.0
        assert proof.inequality_multipliers[0] == proof.inequality_multipliers[1]
    assert qp.optimality_certificate is None


def test_infeasible_free_variable_needs_exact_cancellation() -> None:
    """Opposing rows on a free variable must produce a checked positive contradiction."""
    program = LinearProgram(
        np.ones(1),
        0.0,
        Bounds(np.full(1, -np.inf), np.full(1, np.inf)),
        np.array([[1.0], [-1.0]]),
        np.array([0.0, -1.0]),
    )
    result = solve_linear_interior_point(program)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success and not result.feasible
    proof = result.infeasibility_certificate
    assert proof is not None and proof.contradiction > 0.0
    assert proof.inequality_multipliers[0] == proof.inequality_multipliers[1]


def test_unboundedness_requires_a_verified_origin() -> None:
    """One flat descent direction gives different evidence with and without a feasible origin."""
    program = QuadraticProgram(
        np.diag([1.0, 0.0]),
        np.array([0.0, -1.0]),
        0.0,
        Bounds(np.full(2, -np.inf), np.full(2, np.inf)),
        equality_matrix=np.array([[1.0, 0.0]]),
        equality_rhs=np.ones(1),
    )
    missing = solve_quadratic_program(program, [0.0, 0.0], method="interior-point")
    assert missing.status is OptimizationStatus.DUAL_INFEASIBLE
    assert not missing.success and missing.unbounded_ray is None
    assert missing.dual_infeasibility_ray is not None
    assert missing.dual_infeasibility_ray[0] == 0.0 and missing.dual_infeasibility_ray[1] > 0
    verified = solve_quadratic_program(program, [1.0, 0.0], method="interior-point")
    assert verified.status is OptimizationStatus.UNBOUNDED and verified.feasible
    assert verified.unbounded_ray is not None and verified.unbounded_ray[1] > 0
    assert verified.point[0] == 1.0 and verified.unbounded_ray[0] == 0.0


def test_iteration_stops_keep_their_own_status() -> None:
    """A budget or callback stop gives no certificate, including without stored history."""
    program = benchmarks.maros_meszaros("HS35").problem
    for options, status in (
        (
            QuadraticInteriorPointOptions(max_iterations=1, history_limit=0),
            OptimizationStatus.MAX_ITERATIONS,
        ),
        (
            QuadraticInteriorPointOptions(stop_callback=lambda record: True, retain_history=False),
            OptimizationStatus.STOPPED,
        ),
    ):
        result = solve_quadratic_program(
            program, np.zeros(3), method="interior-point", options=options
        )
        assert not result.success and result.status is status
        assert result.n_iterations == 1 and not result.history
        assert result.optimality_certificate is None


def test_method_settings_are_validated_before_the_solve() -> None:
    """The default methods reject settings meant for a different algorithm."""
    with pytest.raises(TypeError, match="ActiveSetOptions"):
        solve_quadratic_program(
            benchmarks.maros_meszaros("HS35").problem,
            np.zeros(3),
            options=QuadraticInteriorPointOptions(),
        )
    linear = LinearProgram(np.ones(1), 0.0, Bounds(np.zeros(1), np.ones(1)))
    with pytest.raises(TypeError, match="QuadraticInteriorPointOptions"):
        solve_linear_interior_point(
            linear,
            options=LPBackendOptions(backend_options={"presolve": False}),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="step_fraction"):
        QuadraticInteriorPointOptions(step_fraction=1.0)
