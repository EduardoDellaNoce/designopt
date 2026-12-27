# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Powell's dogleg path and its Cauchy decrease on quadratic models."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point import (
    EvaluationBudget,
    OptimizationProblem,
    OptimizationStatus,
    TrustRegionIteration,
    TrustRegionOptions,
    trust_region,
)


@pytest.mark.parametrize(
    ("radius", "step"),
    [(np.sqrt(0.5), (0.5, 0.5)), (np.hypot(1.4, 0.65), (1.4, 0.65)), (3.0, (2.0, 0.5))],
)
def test_dogleg_path(radius: float, step: tuple[float, float]) -> None:
    """Both legs and the full Newton step must deliver at least the Cauchy decrease."""
    # The gradient line minimizes at (0.8, 0.8). The Newton point is (2, 0.5).
    # The middle radius passes through the midpoint of the second segment.
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - 2) ** 2 / 2 + 2 * (x[:, 1] - 0.5) ** 2,
        [0, 0],
        [-5, -5],
        [5, 5],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: x * [1, 4] - 2,
        hessian_function=lambda scalar, x: np.diag([1.0, 4.0]),
        options=TrustRegionOptions(subproblem="dogleg", initial_radius=radius, max_iterations=1),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert_allclose(trial.search_direction, step, rtol=1e-14)
    assert np.linalg.norm(trial.search_direction) <= radius * (1 + 1e-14)
    t = min(0.8, radius / np.sqrt(2))
    assert trial.predicted_reduction >= 4 * t - 2.5 * t**2 - 1e-14
    assert trial.reduction_ratio == pytest.approx(1.0)
    assert result.success == (step == (2.0, 0.5))
    assert result.counts.subproblems == result.counts.hessian == 1
    assert result.counts.gradient == result.counts.objective == 2
    assert trial.cg_iterations == 0 and trial.cg_stop_reason == "not_run"
    assert not trial.subproblem_fallback


@pytest.mark.parametrize(("curvature", "length"), [(4.0, 2 / 3), (1.0, 1.0)])
def test_indefinite_dogleg_uses_cauchy_step(curvature: float, length: float) -> None:
    """Failed Cholesky must select the line minimum or the trust boundary."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x.sum(axis=1) + (curvature * x[:, 1] ** 2 - x[:, 0] ** 2) / 2,
        [0, 0],
        [-5, -5],
        [5, 5],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: 1 + x * [-1, curvature],
        hessian_function=lambda scalar, x: np.diag([-1, curvature]),
        options=TrustRegionOptions(
            subproblem="dogleg", initial_radius=np.sqrt(2), stop_callback=lambda trial: True
        ),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.subproblem_fallback and trial.used_cauchy_step
    assert_allclose(trial.search_direction, [-length, -length])
    assert result.counts.subproblems == 1
    assert result.status is OptimizationStatus.STOPPED


def test_dogleg_box_safeguard_on_free_coordinates() -> None:
    """A blocked Newton step must trigger the box safeguard without a Cholesky failure."""
    # The first coordinate is held. The free Newton step (1, -1) violates the box.
    matrix = np.array([[-1.0, 0, 0], [0, 2, 3], [0, 3, 5]])
    linear = np.array([1.0, 1, 2])
    problem = OptimizationProblem.from_bounds(
        lambda x: x @ linear + np.sum((x @ matrix) * x, axis=1) / 2,
        [0, 0, 0],
        [0, -5, -5],
        [5, 0, 5],
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: matrix @ x + linear,
        hessian_function=lambda scalar, x: matrix,
        options=TrustRegionOptions(subproblem="dogleg", initial_radius=3, max_iterations=1),
    )
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    assert trial.used_cauchy_step and not trial.subproblem_fallback
    assert_allclose(trial.trial_point, [0, -5 / 34, -10 / 34])


def test_dogleg_denied_trial_counts_the_solve() -> None:
    """The budget can deny a trial after dogleg has already computed the step."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2, [1], [-5], [5], evaluation_budget=EvaluationBudget(total=1)
    )
    result = trust_region(
        problem,
        gradient_function=lambda scalar, x: 2 * x,
        options=TrustRegionOptions(subproblem="dogleg", hessian="bfgs"),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == result.counts.hessian == 0
    assert result.counts.subproblems == result.counts.objective == 1


def test_dogleg_requires_a_dense_model() -> None:
    """Invalid subproblem controls must fail before any evaluation."""
    with pytest.raises(ValueError, match="subproblem"):
        TrustRegionOptions(subproblem="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hessian_vector_difference"):
        TrustRegionOptions(subproblem="dogleg", hessian_vector_difference="one-sided")
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1], [-5], [5])
    with pytest.raises(ValueError, match="hessian_vector_function"):
        trust_region(
            problem,
            options=TrustRegionOptions(subproblem="dogleg"),
            hessian_vector_function=lambda x, v: 2 * v,
        )
