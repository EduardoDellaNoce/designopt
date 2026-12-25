# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Moré-Sorensen steps and the scope of the ball certificate."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import EvaluationBudget, OptimizationProblem, OptimizationStatus
from designoptpy.point.benchmarks import more_garbow_hillstrom
from designoptpy.point.methods.trust_region import (
    TrustRegionIteration,
    TrustRegionOptions,
    trust_region,
)


def test_rosenbrock_minimum() -> None:
    """Finite differences and exact ball solves reach the Moré-Garbow-Hillstrom minimum."""
    case = more_garbow_hillstrom(1)
    result = trust_region(
        case.problem.to_optimization_problem(),
        options=TrustRegionOptions(
            subproblem="more-sorensen", gradient_tolerance=1e-9, evaluation_batch_size=None
        ),
    )
    assert result.success
    assert_allclose(result.point, case.design, atol=1e-6)
    assert result.objective_value == pytest.approx(case.value, abs=1e-12)


@pytest.mark.parametrize(
    ("diagonal", "linear", "step", "shift"),
    [
        ((1, 2), (-0.5, 0.5), (0.5, -0.25), 0.0),
        ((0, 2), (0, 0.5), (0, -0.25), 0.0),
        ((1, 2), (-1.8, 3.2), (0.6, -0.8), 2.0),
        ((-1, 2), (-0.6, 3.2), (0.6, -0.8), 2.0),
    ],
)
def test_ball_solution(
    diagonal: tuple[float, float],
    linear: tuple[float, float],
    step: tuple[float, float],
    shift: float,
) -> None:
    """Interior and boundary solutions must recover the prescribed multiplier and step."""
    matrix = np.diag(np.array(diagonal, dtype=float))
    problem = OptimizationProblem.from_bounds(
        lambda x: x @ linear + np.sum((x @ matrix) * x, axis=1) / 2,
        [0, 0],
        [-5, -5],
        [5, 5],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: matrix @ x + linear,
        hessian_function=lambda scalar, x: matrix,
        options=TrustRegionOptions(subproblem="more-sorensen", max_iterations=1),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.trial_point, step, atol=1e-14)
    assert trial.ball_optimal and trial.hard_case is False
    assert trial.lambda_ == pytest.approx(shift)
    assert (trial.secular_iterations > 0) == (shift > 0)
    assert trial.cg_iterations == 0 and trial.cg_stop_reason == "not_run"
    assert result.success == (shift == 0)
    assert result.counts.objective == result.counts.gradient == 2
    assert result.counts.subproblems == result.counts.hessian == 1


def test_hard_case_keeps_a_small_positive_eigenvalue_gap() -> None:
    """Two nearby eigenvalues must not hide a solution at the singular shift."""
    scale = 2.0**53
    matrix = np.diag([-scale, -scale + 1.0])
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 1] / 2 + np.sum((x @ matrix) * x, axis=1) / 2,
        [0, 0],
        [-5, -5],
        [5, 5],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: matrix @ x + [0.0, 0.5],
        hessian_function=lambda scalar, x: matrix,
        options=TrustRegionOptions(subproblem="more-sorensen", max_iterations=1),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.ball_optimal and trial.hard_case
    # At shift 2**53 the second equation is p[1] = -1/2.
    assert_allclose([abs(trial.trial_point[0]), trial.trial_point[1]], [np.sqrt(0.75), -0.5])


@pytest.mark.parametrize("limit", [2.0, 0.25])
def test_hard_case_before_box_truncation(limit: float) -> None:
    """Only the untruncated step in the Moré and Sorensen section 2 example is certified."""
    # B = diag(-1, 1), g = (0, 1). The singular system fixes p[1] = -1/2.
    # The first coordinate completes the unit step with either sign.
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 1] + (x[:, 1] ** 2 - x[:, 0] ** 2) / 2,
        [0, 0],
        [-limit, -2],
        [limit, 2],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: np.array([-x[0], 1 + x[1]]),
        hessian_function=lambda scalar, x: np.diag([-1.0, 1.0]),
        options=TrustRegionOptions(
            subproblem="more-sorensen", retain_derivatives=False, stop_callback=lambda trial: True
        ),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.lambda_ == 1.0 and trial.hard_case
    assert trial.secular_iterations == 0
    assert result.status is OptimizationStatus.STOPPED
    if limit > 1:
        assert trial.ball_optimal
        assert_allclose(np.abs(trial.trial_point), [np.sqrt(0.75), 0.5])
        assert trial.predicted_reduction == pytest.approx(0.75)
    else:
        assert trial.ball_optimal is False and trial.used_cauchy_step
        assert_allclose(trial.trial_point, [0, -1])


def test_ball_solve_before_trial_budget_denial() -> None:
    """The solver counts the dense model solve even when it cannot evaluate the trial."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2, [1], [-5], [5], evaluation_budget=EvaluationBudget(total=1)
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: 2 * x,
        options=TrustRegionOptions(subproblem="more-sorensen", hessian="sr1"),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == result.counts.hessian == 0
    assert result.counts.subproblems == result.counts.objective == 1


def test_unrepresentable_multiplier() -> None:
    """An infinite multiplier cannot certify a step or trigger a trial evaluation."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] * 1e308, [0], [-1], [1])
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: np.array([1e308]),
        hessian_function=lambda scalar, x: np.zeros((1, 1)),
        options=TrustRegionOptions(subproblem="more-sorensen", initial_radius=0.1),
    )
    assert result.status is OptimizationStatus.NUMERICAL_ERROR and not result.success
    assert result.counts.subproblems == result.counts.objective == 1
    assert not result.history


def test_ball_solve_requires_dense_model() -> None:
    """Matrix-free derivative controls must fail before any evaluation."""
    with pytest.raises(ValueError, match="hessian_vector_difference"):
        TrustRegionOptions(subproblem="more-sorensen", hessian_vector_difference="central")
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1], [-5], [5])
    with pytest.raises(ValueError, match="hessian_vector_function"):
        trust_region(
            problem,
            options=TrustRegionOptions(subproblem="more-sorensen"),
            hessian_vector_function=lambda x, v: 2 * v,
        )
