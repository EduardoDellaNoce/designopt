# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check robust residual costs, weighted steps, and stationarity at the returned design."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.point import (
    EvaluationBudget,
    GaussNewtonOptions,
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    LevenbergMarquardtOptions,
    OptimizationStatus,
    gauss_newton,
    levenberg_marquardt,
)
from designoptpy.point.methods.dogbox import DogboxOptions, dogbox
from designoptpy.point.methods.trust_region_reflective import (
    TrustRegionReflectiveOptions,
    trust_region_reflective,
)

type ResidualSolver = Callable[..., LeastSquaresResult]

_METHODS = [
    (gauss_newton, GaussNewtonOptions),
    (levenberg_marquardt, LevenbergMarquardtOptions),
    (dogbox, DogboxOptions),
    (trust_region_reflective, TrustRegionReflectiveOptions),
]


@pytest.mark.parametrize(("solver", "options"), _METHODS)
def test_cauchy_fit_recovers_line_with_outliers(
    solver: ResidualSolver, options: type[LeastSquaresOptions]
) -> None:
    """Two endpoint errors shift the ordinary intercept by 200/11 but barely affect Cauchy."""
    x = np.arange(-5.0, 6.0)
    matrix = np.column_stack((x, np.ones_like(x)))
    observations = 2.0 * x + 1.0
    observations[[0, -1]] += 100.0
    problem = LeastSquaresProblem(
        lambda points: points @ matrix.T - observations,
        np.zeros(2),
        jacobian=lambda point: matrix,
    )
    ordinary = solver(problem)
    explicit = solver(problem, options=options(loss="linear", loss_scale=0.25))
    assert_allclose(ordinary.point, [2.0, 1.0 + 200.0 / 11.0])
    assert_array_equal(explicit.point, ordinary.point)
    assert_array_equal(explicit.objective_history, ordinary.objective_history)
    assert explicit.status is ordinary.status
    assert explicit.counts == ordinary.counts

    fit = solver(problem, options=options(loss="cauchy", loss_scale=0.25, history_limit=1))
    assert fit.success
    assert_allclose(fit.point, [2.0, 1.0], atol=0.00015)
    assert (fit.inlier_count, fit.outlier_count) == (9, 2)
    residuals = matrix @ fit.point - observations
    assert_allclose(fit.final_residuals, residuals)
    z = (residuals / 0.25) ** 2
    assert_allclose(fit.objective_value, 0.5 * 0.25**2 * np.log1p(z).sum())
    gradient = matrix.T @ (residuals / (1.0 + z))
    assert_allclose(fit.gradient_norm, np.linalg.norm(gradient, ord=np.inf), atol=1e-13)


@pytest.mark.parametrize(("solver", "options"), _METHODS)
@pytest.mark.parametrize(
    ("loss", "cost", "slope"),
    [
        ("huber", 6.0, 2.0),
        ("Soft_L1", 4.0 * (np.sqrt(5.0) - 1.0), 4.0 / np.sqrt(5.0)),
        ("cauchy", 2.0 * np.log(5.0), 4.0 / 5.0),
        ("arctan", 2.0 * np.arctan(4.0), 4.0 / 17.0),
    ],
)
def test_budget_stop_reports_loss_and_gradient_at_retained_design(
    solver: ResidualSolver, options: type[LeastSquaresOptions], loss: str, cost: float, slope: float
) -> None:
    """A denied trial preserves the exact cost and slope for residual four and scale two."""
    problem = LeastSquaresProblem(
        lambda points: points,
        np.array([4.0]),
        jacobian=lambda point: np.ones((1, 1)),
        evaluation_budget=EvaluationBudget(total=1),
    )
    result = solver(problem, options=options(loss=loss, loss_scale=2.0))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not result.success
    assert result.counts.objective == result.counts.gradient == 1
    assert_allclose(result.gradient_norm, slope)
    assert_allclose(result.objective_value, cost)
    assert_allclose(result.problem.objective(np.array([[4.0], [0.0], [-4.0]])), [cost, 0.0, cost])
    assert (result.inlier_count, result.outlier_count) == (0, 1)


@pytest.mark.parametrize(
    ("solver", "options", "step"),
    [
        (dogbox, DogboxOptions(loss="huber", loss_scale=2.0, max_iterations=1), -0.8),
        (
            trust_region_reflective,
            TrustRegionReflectiveOptions(loss="huber", loss_scale=2.0, max_iterations=1),
            -0.8,
        ),
        (gauss_newton, GaussNewtonOptions(loss="huber", loss_scale=2.0, max_iterations=1), -0.8),
        *[
            (
                levenberg_marquardt,
                LevenbergMarquardtOptions(
                    loss="huber",
                    loss_scale=2.0,
                    max_iterations=1,
                    initial_damping=1.5,
                    spectral_steps=spectral,
                ),
                -0.5,
            )
            for spectral in (False, True)
        ],
    ],
)
def test_huber_step_accepts_lower_cost_despite_larger_squared_error(
    solver: ResidualSolver, options: LeastSquaresOptions, step: float
) -> None:
    """Leaving the mean decreases Huber cost with gradient two and model curvature 2.5."""
    problem = LeastSquaresProblem(
        lambda points: points - np.array([0.0, 0.0, 6.0]),
        np.array([2.0]),
        jacobian=lambda point: np.ones((3, 1)),
    )
    result = solver(problem, options=options)
    first = result.history[0]
    assert first.step_accepted
    assert_array_equal(first.residuals, [2.0, 2.0, -4.0])
    assert_array_equal(first.jacobian, np.ones((3, 1)))
    assert_allclose(first.gradient, [2.0])
    assert_allclose(result.point, [2.0 + step])
    assert result.gradient_norm is None
    assert_allclose(result.initial_objective_value, 10.0)
    expected = 10.0 + 2.0 * step + step**2
    assert_allclose(
        [result.objective_value, first.objective_value, first.trial_objective], expected
    )
    if solver is levenberg_marquardt:
        assert_allclose(first.predicted_reduction, -2.0 * step - 1.25 * step**2)
        assert_allclose(first.actual_reduction, 10.0 - expected)


def test_cauchy_cost_increases_across_large_scales() -> None:
    """Cost growth near the transition survives subtraction and a squared ratio overflow."""
    problem = LeastSquaresProblem(lambda points: points, np.zeros(1))
    scale = 1e100
    points = np.array([[scale], [scale * (1.0 + 1e-14)], [1e300]])
    costs = problem.objective(points, loss="cauchy", loss_scale=scale)
    assert np.all(np.diff(costs) > 0.0)
    assert_allclose(costs[-1], 1e200 * np.log(1e200))


def test_loss_options_reject_unknown_names_and_invalid_scales() -> None:
    """A misspelled loss or invalid scale cannot silently select an ordinary fit."""
    with pytest.raises(ValueError, match="loss"):
        GaussNewtonOptions(loss="bogus")
    for scale in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="loss_scale"):
            LevenbergMarquardtOptions(loss_scale=scale)
