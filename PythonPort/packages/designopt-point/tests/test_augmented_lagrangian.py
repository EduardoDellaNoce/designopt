"""Check augmented Lagrangian solutions, multiplier updates, and termination behavior.

Analytic equality and inequality problems provide known constrained optima and multipliers.
Caller-supplied inner solvers exercise inaccurate, stopped, and invalid candidate outcomes.
The tests distinguish feasibility from stationarity and count model work at callback boundaries.
Stationarity checks whether significant first-order Lagrangian descent remains within the box.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods.augmented_lagrangian import (
    AugmentedLagrangianOptions,
    _AugmentedObjective,
    _maximum_absolute,
    augmented_lagrangian,
)
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.options import LocalOptions
from designopt.point.problem import LinearConstraints, NonlinearConstraints, OptimizationProblem
from designopt.point.results import OptimizationResult, OptimizationStatus


def _equality_problem() -> OptimizationProblem:
    """Return a one-variable problem whose constrained optimum is one."""
    return OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-3.0],
        upper=[3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )


def test_equality_solution_and_multiplier_match_analytic_optimum() -> None:
    """The equality optimum has objective one and multiplier two."""
    result = augmented_lagrangian(_equality_problem())
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=3e-6)
    assert_allclose(result.history[-1].equality_multipliers, [2.0], atol=1e-5)
    assert result.history[-1].stationarity <= 1e-5


def test_first_outer_step_records_penalty_used_and_multiplier_update() -> None:
    """For penalty two, the first unconstrained subproblem minimizes at 1.5.

    The stored penalty describes the solved subproblem. Its residual determines the next
    multiplier.
    """
    result = augmented_lagrangian(
        _equality_problem(),
        options=AugmentedLagrangianOptions(max_iterations=1, initial_penalty=2.0),
    )
    record = result.history[0]
    assert_allclose(record.starting_point, [0.0], atol=1e-12)
    assert_allclose(record.point, [1.5], atol=1e-5)
    assert_allclose(record.objective_value, 0.25, atol=1e-5)
    assert_allclose(record.starting_equality_multipliers, [0.0], atol=1e-12)
    assert_allclose(record.equality_multipliers, [1.0], atol=2e-5)
    assert_allclose(record.inner_result.objective_value, 0.5, atol=1e-5)
    assert not result.success
    with pytest.raises(ValueError):
        record.equality_multipliers[0] = 0.0


def test_active_and_inactive_inequalities_have_correct_multipliers() -> None:
    """An upper bound at one is active, while a lower limit at minus one is inactive."""
    problem = replace(
        _equality_problem(),
        constraints=NonlinearConstraints(
            inequality=lambda points: np.column_stack((points[:, 0] - 1.0, -points[:, 0] - 1.0))
        ),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-6)
    assert_allclose(result.history[-1].inequality_multipliers, [2.0, 0.0], atol=1e-5)
    assert result.history[-1].complementarity <= 1e-6


def test_mixed_constraints_and_box_stationarity() -> None:
    """An equality fixes the first variable and a box bound limits the second."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - [2.0, 3.0]) ** 2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-2.0, -2.0],
        upper=[2.0, 1.0],
        constraints=NonlinearConstraints(
            equality=lambda points: points[:, :1] - 0.5,
            inequality=lambda points: -points[:, 1:] - 1.0,
        ),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [0.5, 1.0], atol=1e-5)


def test_inaccurate_inner_solver_cannot_claim_feasible_stagnation_as_success() -> None:
    """A feasible but nonstationary frozen inner iterate must not converge.

    Feasibility alone does not rule out significant first-order descent along feasible directions.
    """
    problem = replace(
        _equality_problem(),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, :1] - 2.5),
    )
    result = augmented_lagrangian(
        problem,
        options=AugmentedLagrangianOptions(max_iterations=3),
        inner_optimizer=lambda subproblem: quasi_newton(
            subproblem, options=LocalOptions(max_iterations=0)
        ),
    )
    assert not result.success
    assert result.history[-1].constraint_violation <= 1e-12
    assert result.history[-1].stationarity > 1.0


def test_callback_and_sparse_history_keep_complete_outer_transitions() -> None:
    """Callbacks see every outer solve even when stored history is sparse."""
    observed = []

    def stop(record: object) -> bool:
        observed.append(record)
        return len(observed) == 4

    result = augmented_lagrangian(
        _equality_problem(),
        options=AugmentedLagrangianOptions(history_stride=3, stop_callback=stop),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 4
    assert result.history[-1].iteration == 4
    assert_allclose(result.history[-1].starting_point, observed[-2].point, atol=1e-12)


def test_accounting_includes_inner_solves_and_stationarity_probes() -> None:
    """Reported callback rows equal independent counts at the user-model boundary."""
    counts = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        counts["objective"] += points.shape[0]
        return (points[:, 0] - 2.0) ** 2

    def equality(points: np.ndarray) -> np.ndarray:
        counts["constraints"] += points.shape[0]
        return points[:, :1] - 1.0

    problem = replace(
        _equality_problem(),
        objective=objective,
        constraints=NonlinearConstraints(equality=equality),
    )
    result = augmented_lagrangian(problem, options=AugmentedLagrangianOptions(max_iterations=1))
    assert result.counts.objective == counts["objective"]
    assert result.counts.constraints == counts["constraints"]
    assert result.counts.objective > result.history[0].inner_result.counts.objective


def test_augmented_objective_handles_inactive_inequality_and_equality_terms() -> None:
    """The Powell-Hestenes-Rockafellar (PHR) inequality term becomes constant below its multiplier
    threshold.

    An inactive inequality below its multiplier threshold contributes a constant augmented term.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.zeros(points.shape[0]),
        initial_design=[0.0],
        lower=[-2.0],
        upper=[2.0],
    )
    objective = _AugmentedObjective(
        ObjectiveEvaluator(problem),
        NonlinearConstraints(inequality=lambda points: points, equality=lambda points: points),
        2.0,
        np.array([2.0]),
        np.array([3.0]),
    )
    assert_allclose(objective(np.array([[-2.0], [1.0]])), [-3.0, 7.0], atol=1e-12)
    assert_allclose(_maximum_absolute(np.array([-3.0, 2.0])), 3.0, atol=1e-12)
    assert_allclose(_maximum_absolute(np.empty(0)), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "name,value",
    [
        ("initial_penalty", 0.0),
        ("penalty_growth", 1.0),
        ("required_progress", 1.0),
        ("maximum_penalty", 1.0),
        ("gradient_step", float("nan")),
        ("feasibility_tolerance", -1.0),
        ("history_stride", 0),
    ],
)
def test_invalid_controls_are_rejected(name: str, value: float) -> None:
    """Invalid controls fail before any user objective is evaluated."""
    with pytest.raises((ValueError, TypeError), match=name):
        AugmentedLagrangianOptions(**{name: value})


def test_zero_budget_preserves_initial_point_without_outer_history() -> None:
    """A zero outer budget returns the original objective and initial feasibility."""
    result = augmented_lagrangian(
        _equality_problem(), options=AugmentedLagrangianOptions(max_iterations=0)
    )
    assert not result.success
    assert not result.history
    assert_allclose(result.point, [0.0], atol=1e-12)
    assert_allclose(result.objective_value, 4.0, atol=1e-12)


def test_linear_and_nonlinear_constraints_are_both_enforced() -> None:
    """Combined constraint construction preserves each family's feasible set."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 2.0) ** 2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-3.0, -3.0],
        upper=[3.0, 3.0],
        linear_constraints=LinearConstraints(
            dimension=2,
            equality_matrix=np.array([[1.0, 0.0]]),
            equality_rhs=np.array([1.0]),
        ),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 1:] - 0.5),
    )
    result = augmented_lagrangian(problem)
    assert result.success
    assert_allclose(result.point, [1.0, 0.5], atol=1e-6)
    assert_allclose(result.objective_value, 3.25, atol=5e-6)


@pytest.mark.parametrize("status", [OptimizationStatus.STOPPED, OptimizationStatus.NUMERICAL_ERROR])
def test_explicit_inner_termination_propagates_to_outer_result(status: OptimizationStatus) -> None:
    """A stopped or numerically failed inner solve cannot become outer success."""

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Represent a caller-supplied solver terminating with the requested status."""
        return replace(quasi_newton(problem, options=LocalOptions(max_iterations=0)), status=status)

    result = augmented_lagrangian(_equality_problem(), inner_optimizer=inner)
    assert result.status is status
    assert not result.success
    assert result.n_iterations == 1


@pytest.mark.parametrize("candidate", [np.array([4.0]), np.array([np.nan]), np.array([1.0, 2.0])])
def test_invalid_inner_candidate_is_rejected(candidate: np.ndarray) -> None:
    """The outer solver validates caller-supplied points instead of trusting solver metadata."""

    def inner(problem: OptimizationProblem) -> OptimizationResult:
        """Return a solver candidate that the outer solver must validate."""
        return replace(
            quasi_newton(problem, options=LocalOptions(max_iterations=0)), point=candidate
        )

    with pytest.raises(ValueError, match="inner_optimizer"):
        augmented_lagrangian(_equality_problem(), inner_optimizer=inner)


@pytest.mark.parametrize("fixed_point,success", [(1.0, True), (0.0, False)])
def test_all_fixed_box_requires_constraint_feasibility(fixed_point: float, success: bool) -> None:
    """Fixed variables allow no box-feasible movement, but their constraint residuals must still be
    feasible.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[fixed_point],
        lower=[fixed_point],
        upper=[fixed_point],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )
    result = augmented_lagrangian(problem, options=AugmentedLagrangianOptions(max_iterations=3))
    assert result.success is success
