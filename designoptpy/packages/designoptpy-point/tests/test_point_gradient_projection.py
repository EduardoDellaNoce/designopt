# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Working sets, restoration and evidence in Rosen gradient projection."""

import numpy as np
import pytest

from designoptpy.point import (
    Bounds,
    DerivativePolicy,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    StationarityOptions,
)
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.methods.gradient_projection import (
    GradientProjectionIteration,
    GradientProjectionOptions,
    gradient_projection,
)


def test_rounded_bound_hit_allows_descent_along_the_face() -> None:
    """The first step reaches the bound even though (1 / 49) * 49 rounds below one."""
    gradient = np.array([-49.0, -1.0])
    problem = OptimizationProblem(
        lambda x: 1000 + x @ gradient, np.zeros(2), Bounds(-np.ones(2), np.ones(2))
    )
    result = gradient_projection(problem, gradient_function=lambda _, x: gradient)
    assert result.success
    np.testing.assert_array_equal(result.point, [1.0, 1.0])


def test_dependent_contacts_can_have_nonnegative_multipliers() -> None:
    """Cycling through bases must not hide a stationary vertex."""
    rows = np.array(
        [
            [-1, -2, 3, 0],
            [-1, 0, 3, 2],
            [3, 2, 1, 3],
            [0, 0, 0, 3],
            [1, -4, 0, 0],
            [2, 4, -1, 0],
        ],
        dtype=float,
    )
    gradient = np.array([-2.0, -3.0, 0.0, -1.0])
    problem = OptimizationProblem(
        lambda x: x @ gradient,
        np.zeros(4),
        Bounds(-np.ones(4), np.ones(4)),
        linear_constraints=LinearConstraints(4, rows, np.zeros(6)),
    )
    result = gradient_projection(problem, gradient_function=lambda _, x: gradient)
    assert result.success and result.n_iterations == 0
    assert result.kkt is not None
    multipliers = result.kkt.inequality_multipliers
    assert np.all(multipliers >= 0)
    np.testing.assert_allclose(rows.T @ multipliers, -gradient, atol=1e-12)


def test_released_row_can_block_another_release() -> None:
    """Reconsider a released row if the new tangent points outside it at contact."""
    gradient = np.array([-2.0, 2.0])
    rows = np.array([[-2.0, -1.0], [-3.0, -1.0], [1.0, 3.0]])
    problem = OptimizationProblem(
        lambda x: x @ gradient,
        np.zeros(2),
        Bounds(-np.ones(2), np.ones(2)),
        linear_constraints=LinearConstraints(2, rows, np.zeros(3)),
    )
    result = gradient_projection(problem, gradient_function=lambda _, x: gradient)
    assert result.success
    np.testing.assert_allclose(result.point, [1.0, -1.0])


def test_release_and_blocking_with_dependent_normals() -> None:
    """A negative inequality multiplier releases a row, but a negative equality multiplier stays."""
    gradient = np.array([-3.0, 1.0, 1.0, -2.0])
    problem = OptimizationProblem(
        lambda x: x @ gradient,
        np.array([0, 0, 2, 1]),
        Bounds(np.array([-2, 0, 0, 0]), np.array([2, 2, 3, 1])),
        linear_constraints=LinearConstraints(
            4,
            np.array([[-1, 0, 0, 0], [1, 1, 0, 0], [2, 2, 0, 0]]),
            np.array([0, 1, 2]),
            np.array([[0, 0, 1, 0]]),
            np.array([2]),
        ),
    )
    result = gradient_projection(problem, gradient_function=lambda _, x: gradient)
    assert result.success
    step = result.history[0]
    assert isinstance(step, GradientProjectionIteration)
    assert step.released == 1
    assert step.step_length == pytest.approx(1 / 3)
    np.testing.assert_allclose(step.point, [1, 0, 2, 1])
    check = result.kkt
    assert check is not None
    np.testing.assert_allclose(check.equality_multipliers, [-1])
    np.testing.assert_allclose(check.lower_multipliers, [0, 4, 0, 0])
    np.testing.assert_allclose(check.upper_multipliers, [0, 0, 0, 2])
    assert check.inequality_multipliers @ [0, 1, 2] == pytest.approx(3)
    assert check.stationarity_residual == check.primal_residual == 0
    assert check.dual_residual == check.complementarity_residual == 0
    assert result.stationarity_evidence is not None and result.stationarity_evidence.stationary


@pytest.mark.parametrize("number", [6, 12, 24])
def test_restored_steps_reach_reference_minimum(number: int) -> None:
    """Curved equalities and inequalities require restoration even after tangent projection."""
    case = hock_schittkowski(number)
    result = gradient_projection(case.problem)
    assert result.success
    assert result.objective_value == pytest.approx(case.value, abs=1e-8)
    np.testing.assert_allclose(result.point, case.design, atol=5e-6)
    for step in result.history:
        assert case.problem.evaluate_constraints(step.point).feasible()[0]
    if number in (6, 12):
        assert any(
            isinstance(step, GradientProjectionIteration)
            and step.direction is not None
            and step.restorations > 0
            for step in result.history
        )


def test_unsuccessful_restoration_does_not_prove_infeasibility() -> None:
    """A zero normal at an infeasible start gives no information about other designs."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        np.array([0]),
        Bounds(np.array([-2]), np.array([2])),
        NonlinearConstraints(equality=lambda x: x[:, 0] ** 2 - 1),
    )
    result = gradient_projection(problem)
    assert result.status == OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success and not result.feasible


def test_restoration_redistributes_a_bound_blocked_correction() -> None:
    """Once the first coordinate hits its bound, the second must close the equality gap."""
    problem = OptimizationProblem(
        lambda x: x[:, 1],
        np.zeros(2),
        Bounds(np.zeros(2), np.array([0.25, 2.0])),
        linear_constraints=LinearConstraints(
            2, equality_matrix=np.ones((1, 2)), equality_rhs=np.ones(1)
        ),
    )
    result = gradient_projection(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [0.25, 0.75])


def test_native_check_does_not_replace_linear_program() -> None:
    """An incomplete independent stationarity check prevents success despite small residuals."""
    result = gradient_projection(
        hock_schittkowski(24).problem,
        options=GradientProjectionOptions(
            stationarity=StationarityOptions(simplex_max_iterations=0)
        ),
    )
    assert result.status == OptimizationStatus.STALLED and not result.success
    assert result.kkt is not None and result.kkt.stationarity_residual < 1e-6
    assert result.stationarity_evidence is not None and not result.stationarity_evidence.stationary


def test_denied_stationarity_check_keeps_observed_design() -> None:
    """A two-point stencil can fit the budget when the final three-point stencil cannot."""
    problem = OptimizationProblem(
        lambda x: np.zeros(len(x)), np.zeros(1), Bounds(-np.ones(1), np.ones(1))
    )
    result = gradient_projection(
        problem,
        options=GradientProjectionOptions(
            max_evaluations=2,
            derivative_policy=DerivativePolicy(first_derivative_stencil="two-point"),
        ),
    )
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == 2 and result.counts.gradient == 1
    assert result.kkt is not None and result.stationarity_evidence is None
    assert result.problem is problem


def test_stop_precedes_convergence_without_retained_history() -> None:
    """A released lower bound allows a move to the upper bound before the callback stops."""
    problem = OptimizationProblem(lambda x: -x[:, 0], np.zeros(1), Bounds(np.zeros(1), np.ones(1)))
    result = gradient_projection(
        problem,
        options=GradientProjectionOptions(history_limit=0, stop_callback=lambda step: True),
        gradient_function=lambda _, x: -np.ones(1),
    )
    assert result.status == OptimizationStatus.STOPPED and not result.success
    assert result.point[0] == 1 and not result.history
    assert result.counts.gradient == 1 and result.counts.objective == 2


def test_projection_options_reject_nonfinite_activity() -> None:
    """An infinite activity threshold would silently fix all inequalities."""
    with pytest.raises(ValueError, match="active_tolerance"):
        GradientProjectionOptions(active_tolerance=np.inf)
