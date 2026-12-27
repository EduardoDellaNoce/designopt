# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check direction margins, feasible line searches and independent stationarity evidence."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    DerivativePolicy,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    SimplexOptions,
)
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.feasible_directions import (
    FeasibleDirectionsIteration,
    FeasibleDirectionsOptions,
    feasible_directions,
)


def test_topkis_veinott_reaches_the_hs24_corner_from_inside() -> None:
    """The two active rows meet at the published Hock-Schittkowski 24 minimum."""
    case = hock_schittkowski(24)
    result = feasible_directions(case.problem)
    assert result.success
    np.testing.assert_allclose(result.point, case.design, atol=1e-7)
    assert result.objective_value == pytest.approx(case.value, abs=1e-7)
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary
    for step in result.history:
        assert isinstance(step, FeasibleDirectionsIteration)
        assert np.all(step.constraints.inequality <= 0)
        assert step.linear_program.status is OptimizationStatus.OPTIMAL


@pytest.mark.parametrize("topkis", [True, False])
def test_slack_and_push_off_change_the_direction_on_free_coordinates(topkis: bool) -> None:
    """A fixed coordinate cannot block the common improvement of two free coordinates."""
    slack = 0.5 if topkis else 0.0
    problem = OptimizationProblem.from_bounds(
        lambda rows: -rows[:, 1],
        [7, 0, 0],
        [7, -np.inf, -np.inf],
        [7, np.inf, np.inf],
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, 1] + rows[:, 2] - slack),
    )
    options = (
        FeasibleDirectionsOptions(max_iterations=1)
        if topkis
        else FeasibleDirectionsOptions(variant="zoutendijk", push_off_factors=2.0, max_iterations=1)
    )
    result = feasible_directions(problem, options=options)
    step = result.history[0]
    assert isinstance(step, FeasibleDirectionsIteration)
    # With d2 = -1 the limiting rows give d1 = b and (1 + theta)b = 1 + slack.
    margin = 0.75 if topkis else 1 / 3
    np.testing.assert_allclose(step.direction, [0, margin, -1])
    assert -step.linear_program.objective_value == pytest.approx(margin)
    assert result.status is OptimizationStatus.MAX_ITERATIONS


def test_zoutendijk_drops_a_nearly_active_bound_before_declaring_stationarity() -> None:
    """A zero margin at positive epsilon cannot stop a step to the true bound."""
    problem = OptimizationProblem.from_bounds(lambda x: -x[:, 0], [0.995], [-np.inf], [1])
    options = FeasibleDirectionsOptions(variant="zoutendijk", initial_epsilon=0.01)
    result = feasible_directions(problem, options=options)
    assert result.success and result.point[0] == 1
    assert result.counts.subproblems > result.n_iterations
    last = result.history[-1]
    assert isinstance(last, FeasibleDirectionsIteration)
    assert last.epsilon == 0 and last.linear_program.objective_value == 0


def test_tied_directions_preserve_symmetry_without_losing_margin() -> None:
    """Motion along the level set can make symmetric directions oscillate."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: ((rows - 1) ** 2).sum(axis=1),
        [0, 0],
        [-2, -2],
        [2, 2],
        constraints=NonlinearConstraints(inequality=lambda rows: rows.sum(axis=1) - 1),
    )
    result = feasible_directions(problem, options=FeasibleDirectionsOptions(max_iterations=1))
    # At the origin, the margin is min(2s, 1-s) for the sum s of both components.
    step = result.history[0]
    assert isinstance(step, FeasibleDirectionsIteration)
    np.testing.assert_allclose(step.direction, [1 / 6, 1 / 6])
    assert -step.linear_program.objective_value == pytest.approx(2 / 3)


def test_zero_margin_needs_the_independent_stationarity_check() -> None:
    """The redundant inequality -x squared <= 0 blocks strict inward motion at zero."""
    problem = OptimizationProblem.from_bounds(
        lambda rows: -rows[:, 0],
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda rows: -(rows[:, 0] ** 2)),
    )
    result = feasible_directions(problem)
    assert result.status is OptimizationStatus.STALLED and not result.success
    assert result.stationarity_evidence is not None
    assert result.stationarity_evidence.measure == pytest.approx(1)
    stopped = feasible_directions(
        problem, options=FeasibleDirectionsOptions(history_limit=0, stop_callback=lambda _: True)
    )
    assert stopped.status is OptimizationStatus.STOPPED and not stopped.history
    assert stopped.stationarity_evidence is None


@pytest.mark.parametrize("cap", [4, 5])
def test_rejected_nonlinear_trials_cost_only_constraint_rows(cap: int) -> None:
    """An objective denial leaves the feasible incumbent and its residual intact."""
    objectives: list[float] = []
    constraints: list[float] = []

    def objective(rows: FloatArray) -> FloatArray:
        objectives.extend(rows[:, 0])
        return -rows[:, 0]

    def inequality(rows: FloatArray) -> FloatArray:
        constraints.extend(rows[:, 0])
        return 4 * rows[:, 0] ** 2 - 1

    problem = OptimizationProblem.from_bounds(
        objective, [0], [0], [np.inf], constraints=NonlinearConstraints(inequality=inequality)
    )
    result = feasible_directions(
        problem,
        options=FeasibleDirectionsOptions(max_evaluations=cap),
        gradient_function=lambda _, x: np.array([-1.0]),
        jacobian_function=lambda _, x: (np.array([[8 * x[0]]]), np.empty((0, 1))),
    )
    assert len(objectives) == result.counts.objective
    assert len(constraints) == result.counts.constraints
    assert all(0 <= x <= 0.5 for x in objectives)
    assert max(constraints) > 0.5
    assert result.problem is problem and result.final_constraints is not None
    if cap == 4:
        assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
        assert result.point[0] == 0 and result.final_constraints.inequality[0, 0] == -1
    else:
        assert result.success and result.point[0] == 0.5
        assert result.final_constraints.inequality[0, 0] == 0


def test_denied_constraint_probe_keeps_the_completed_gradient() -> None:
    """The verification gradient finishes before the budget denies its Jacobian probes."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0.0],
        [0.0],
        [np.inf],
        constraints=NonlinearConstraints(inequality=lambda rows: -rows[:, 0]),
    )
    options = FeasibleDirectionsOptions(
        max_evaluations=6, derivative_policy=DerivativePolicy(first_derivative_stencil="two-point")
    )
    result = feasible_directions(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective + result.counts.constraints == 6
    assert result.counts.gradient == 2


def test_uncertified_direction_is_not_a_stationary_design() -> None:
    """A pivot limit before the LP optimum cannot certify a zero margin."""
    options = FeasibleDirectionsOptions(simplex_options=SimplexOptions(max_iterations=0))
    result = feasible_directions(hock_schittkowski(24).problem, options=options)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert not result.success and result.stationarity_evidence is None


def test_invalid_starts_and_variant_controls_are_rejected() -> None:
    """The solver cannot repair an infeasible start or silently drop a constraint."""
    with pytest.raises(ValueError, match="feasible start"):
        feasible_directions(hock_schittkowski(10).problem)
    with pytest.raises(ValueError, match="equalities"):
        feasible_directions(hock_schittkowski(6).problem)
    with pytest.raises(ValueError, match="push_off_factors"):
        FeasibleDirectionsOptions(variant="zoutendijk", push_off_factors=np.array([0, 1]))
