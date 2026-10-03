"""Solve a constrained point problem or search a design region with explicit work limits.

Check each result with independent formula-based or sampled evidence.
Use MPLBACKEND=Agg to export figures without a display.
Designs and responses are dimensionless; physical models must preserve consistent units.

Agg is Matplotlib's image-rendering implementation for runs without a display.
The MPLBACKEND environment setting selects it before plotting imports.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.point import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PatternSearchOptions,
    solve,
)
from designopt.point.results import OptimizationResult
from designopt.sso import Box, BoxOptimizationResult, BoxSsoOptions, MappingEvaluator, optimize_box


@dataclass(frozen=True, slots=True, eq=False)
class CheckedRegion(ImmutableArrayRecord):
    """Store a box-search result and independently sampled acceptance evidence.

    validation_samples and validation_acceptable use a separate seed from optimization.
    Their acceptable fraction is purity. Finite samples cannot certify every point in
    the region.

    A seed sets the initial random-generator state. Separate seeds keep validation
    sampling independent of optimization.
    """

    optimization: BoxOptimizationResult
    validation_samples: FloatArray
    validation_acceptable: np.ndarray
    purity: float


def _point_problem() -> OptimizationProblem:
    """Create a dimensionless quadratic objective with ``x+y <= 1`` and bounds ``[0,2]^2``.

    Squared distance to [1,1] measures the objective. The constraint places the optimum
    at
    [0.5,0.5].
    """
    return OptimizationProblem(
        objective=lambda designs: np.sum((designs - 1.0) ** 2, axis=1),
        initial_design=np.array([[0.25, 0.25]]),
        bounds=Bounds(np.zeros(2), np.full(2, 2.0)),
        constraints=NonlinearConstraints(
            inequality=lambda designs: np.sum(designs, axis=1, keepdims=True) - 1.0
        ),
        evaluation_budget=EvaluationBudget(objective=200, constraints=200),
    )


def run_point() -> OptimizationResult:
    """Solve the constrained quadratic and reject an unsuccessful or infeasible result.

    Squared distance to [1,1], residual x+y-1 <= 0, and bounds [0,2]^2 give optimum
    [0.5,0.5] with
    objective 0.5.
    Sequential least squares programming (SLSQP) receives at most 40 iterations.
    Separate limits permit at most 200 objective rows and 200 constraint rows.
    Check termination and the final residual independently before accepting the
    formula-based result.
    """
    problem = _point_problem()
    result = solve(problem, "scipy-minimize", options={"maxiter": 40, "ftol": 1e-10})
    if not isinstance(result, OptimizationResult):
        raise TypeError("constrained point solver must return OptimizationResult")
    if not result.success or np.sum(result.point) - 1.0 > 1e-6:
        raise RuntimeError(
            "point outcome did not pass termination and independent feasibility checks"
        )
    np.testing.assert_allclose(result.point, [0.5, 0.5], atol=1e-5)
    return result


def run_budget_limited_point() -> OptimizationResult:
    """Return the feasible initial design after a one-row objective budget ends pattern search.

    The retained point is [0.25,0.25] with objective 1.125 and status MAX_EVALUATIONS.
    This feasible incumbent (the best evaluated design so far) is the best evaluated
    candidate so far; it does not establish an
    optimum.
    Constraint evaluations retain their separate 200-row limit.
    """
    result = solve(
        _point_problem(), "pattern-search", options=PatternSearchOptions(max_evaluations=1)
    )
    if not isinstance(result, OptimizationResult):
        raise TypeError("constrained point solver must return OptimizationResult")
    return result


def run_region(
    *, iterations: int = 6, validation_samples: int = 500, figure_path: str | Path | None = None
) -> CheckedRegion:
    """Return a seeded (using a specified random-generator initial value) box search and
    validation samples from an independent generator.

    Squared radius must be no greater than one. Each Solution Space Optimization (SSO)
    iteration
    evaluates 100 designs from a feasible origin.
    The final validation uses a separate seed and does not consume search work.
    If figure_path is supplied, save a Portable Network Graphics (PNG) figure and clear
    it after
    use.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 2:
        raise ValueError("iterations must be an integer of at least two")
    if (
        isinstance(validation_samples, bool)
        or not isinstance(validation_samples, int)
        or validation_samples < 1
    ):
        raise ValueError("validation_samples must be a positive integer")
    domain = Box(np.full(2, -1.25), np.full(2, 1.25))
    evaluator = MappingEvaluator(
        lambda designs: np.sum(designs**2, axis=1, keepdims=True), performance_upper=1.0
    )
    result = optimize_box(
        evaluator,
        np.zeros(2),
        domain,
        options=BoxSsoOptions(
            number_samples=100,
            maximum_iterations=iterations,
            maximum_exploration_iterations=iterations // 2,
            maximum_consolidation_iterations=iterations - iterations // 2,
            logging_level="off",
        ),
        rng=np.random.default_rng(7),
    )
    samples = np.random.default_rng(23).uniform(
        result.candidate_box.lower, result.candidate_box.upper, size=(validation_samples, 2)
    )
    acceptable = np.sum(samples**2, axis=1) <= 1.0
    if figure_path is not None:
        figure = Figure()
        try:
            axes = figure.subplots()
            axes.scatter(samples[:, 0], samples[:, 1], c=acceptable, s=10)
            axes.set_aspect("equal")
            figure.savefig(figure_path, dpi=150)
        finally:
            figure.clear()
    return CheckedRegion(result, samples, acceptable, float(np.mean(acceptable)))


if __name__ == "__main__":
    point = run_point()
    region = run_region()
    print(point.status.value, point.point, point.objective_value)
    print(region.optimization.candidate_box.as_array(), region.purity)
