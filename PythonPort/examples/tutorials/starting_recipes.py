"""Bounded solve-and-check recipes for one constrained point or a design region.

Run with MPLBACKEND=Agg to export figures headlessly. Designs and responses in
these recipes are dimensionless; physical models must retain consistent units.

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
    """Region outcome and independently sampled empirical acceptance evidence.

    ``validation_samples`` and ``validation_acceptable`` retain the separate
    seed's sampled evidence. ``purity`` is their acceptable fraction, not a
    certificate that every point in the returned region satisfies requirements.
    """

    optimization: BoxOptimizationResult
    validation_samples: FloatArray
    validation_acceptable: np.ndarray
    purity: float


def _point_problem() -> OptimizationProblem:
    """Construct the dimensionless bowl with x+y <= 1 and bounds [0,2]^2."""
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
    """Solve a constrained quadratic, then independently check its physical residual.

    The objective is squared distance to [1,1]. The residual x+y-1 <= 0 and
    box [0,2]^2 give the analytic optimum [0.5,0.5], objective 0.5. SLSQP gets
    at most 40 iterations and separate hard caps of 200 objective/constraint
    callback rows. A failed termination or infeasible final point is rejected.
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
    """Retain a feasible incumbent after a deliberately tiny objective-row budget.

    Pattern search receives one objective evaluation, so it retains the initial
    [0.25,0.25] point with objective 1.125 and reports MAX_EVALUATIONS. Feasibility
    remains independently checkable, but the outcome does not establish an optimum.
    Constraint work has its separate 200-row cap from the shared problem.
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
    """Search a seeded empirical box and check it using a separate generator.

    The mapping is radius squared with inclusive upper limit one. Each SSO
    iteration evaluates 100 designs, starting at the feasible origin. The final
    check uses an independent seed and does not count toward the search budget.
    Optional PNG export uses a directly owned Figure and always clears it.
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
