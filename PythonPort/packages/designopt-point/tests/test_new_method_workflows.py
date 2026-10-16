"""Check public dispatch and result consumers for additional Python optimization methods.

Known box and equality optima check scalar solver selection.
Inconsistent observations check residual solvers without requiring zero residuals.
Problem types and option records must agree before optimization starts.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.point import (
    AugmentedLagrangianOptions,
    CovarianceMatrixAdaptationOptions,
    GaussNewtonOptions,
    LeastSquaresProblem,
    LevenbergMarquardtOptions,
    LimitedMemoryBFGSOptions,
    NelderMeadOptions,
    NonlinearConstraints,
    OptimizationProblem,
    TrustRegionOptions,
    solve,
)
from designopt.point.results import OptimizationResult


@pytest.mark.parametrize(
    "solver,options",
    [
        ("trust-region", TrustRegionOptions()),
        ("limited-memory-bfgs", LimitedMemoryBFGSOptions()),
        ("nelder-mead", NelderMeadOptions()),
        (
            "covariance-matrix-adaptation",
            CovarianceMatrixAdaptationOptions(generator=np.random.default_rng(35)),
        ),
    ],
)
def test_named_box_methods_find_known_minimum(solver: str, options: object) -> None:
    """Public solver selection preserves the known minimum for each Python method."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.3) ** 2,
        initial_design=[0.9],
        lower=[0.0],
        upper=[1.0],
    )
    result = solve(problem, solver, options=options)
    assert isinstance(result, OptimizationResult)
    assert result.success
    assert_allclose(result.point, [0.3], atol=2e-5)
    assert result.counts.objective_batches is not None


def test_augmented_lagrangian_dispatch_keeps_original_objective() -> None:
    """The public constrained route reports the raw cost at the equality optimum."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2,
        initial_design=[0.0],
        lower=[-3.0],
        upper=[3.0],
        constraints=NonlinearConstraints(equality=lambda points: points[:, :1] - 1.0),
    )
    result = solve(problem, "augmented-lagrangian", options=AugmentedLagrangianOptions())
    assert result.success
    assert_allclose(result.objective_value, 1.0, atol=3e-6)


@pytest.mark.parametrize(
    "solver,options",
    [
        ("gauss-newton", GaussNewtonOptions()),
        ("levenberg_marquardt", LevenbergMarquardtOptions()),
    ],
)
def test_named_residual_methods_fit_inconsistent_data(solver: str, options: object) -> None:
    """A valid least-squares optimum can have nonzero residual and cost."""
    problem = LeastSquaresProblem(
        residual=lambda points: points[:, :1] - np.array([1.0, 3.0]),
        initial_design=np.array([0.0]),
    )
    result = solve(problem, solver, options=options)
    assert result.success
    assert_allclose(result.point, [2.0], atol=1e-6)
    assert_allclose(result.objective_value, 1.0, atol=1e-10)


def test_dispatch_rejects_incompatible_problem_and_option_families() -> None:
    """Reject incompatible residual or scalar problems and method options."""
    residual_problem = LeastSquaresProblem(lambda points: points, np.array([1.0]))
    scalar_problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[1.0],
        lower=[-2.0],
        upper=[2.0],
    )
    with pytest.raises(TypeError, match="LeastSquaresProblem"):
        solve(scalar_problem, "gauss-newton")
    with pytest.raises(ValueError, match="LeastSquaresProblem"):
        solve(residual_problem, "trust-region")
    with pytest.raises(TypeError, match="GaussNewtonOptions"):
        solve(residual_problem, "gauss-newton", options=TrustRegionOptions())
    with pytest.raises(TypeError, match="TrustRegionOptions"):
        solve(scalar_problem, "trust-region", options=GaussNewtonOptions())
