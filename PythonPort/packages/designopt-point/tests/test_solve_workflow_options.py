"""Check the workflow options of solve and its one name per solver.

Analytic one-variable problems give known starts, minima, and feasible candidates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point import (
    Bounds,
    FeasibleStartOptions,
    LeastSquaresProblem,
    LocalOptions,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationResult,
    ParetoSearchOptions,
    describe_solver,
    solve,
)


@pytest.mark.parametrize(
    "name",
    [
        "optimization-constrained-local-wrapper",
        "optimization-genetic-algorithm-wrapper",
        "optimization-pattern-search-wrapper",
        "optimization-pareto-search-wrapper",
        "cma-es",
    ],
)
def test_removed_solver_names_raise(name: str) -> None:
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="solver"):
        solve(problem, name)
    with pytest.raises(ValueError, match="solver"):
        describe_solver(name)


def test_feasible_start_moves_an_infeasible_start_before_the_solver() -> None:
    """The minimum of (x - 1)**2 subject to x <= 0.8 is x = 0.8; the start 0.9 violates it."""
    problem = OptimizationProblem(
        lambda x: (x[:, 0] - 1.0) ** 2,
        [[0.9]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] - 0.8),
    )
    plain = solve(problem, "scipy-minimize")
    recovered = solve(problem, "scipy-minimize", feasible_start=FeasibleStartOptions())
    assert isinstance(plain, OptimizationResult) and isinstance(recovered, OptimizationResult)
    assert plain.feasibility_result is None
    np.testing.assert_allclose(plain.initial_point, [0.9], atol=1e-12)
    assert recovered.feasibility_result is not None
    assert recovered.initial_point[0] <= 0.8 + 1e-6
    np.testing.assert_allclose(recovered.point, [0.8], atol=1e-6)


def test_best_feasible_selection_replaces_an_infeasible_final_design() -> None:
    """The start x = 0 is the only feasible candidate after one step to x = 1.

    The default penalty constant is zero, so the steepest-descent merit is -x and ignores
    x**2 <= 0.25. On the interval [0, 1] of step lengths, a decreasing linear merit has its
    minimum at the upper end. Thus the one step reaches the bound x = 1, which violates the
    constraint.
    """
    problem = OptimizationProblem(
        lambda x: -x[:, 0],
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1] ** 2 - 0.25),
    )
    one_step = LocalOptions(max_iterations=1)
    final = solve(problem, "steepest-descent", options=one_step)
    selected = solve(problem, "steepest-descent", options=one_step, return_best_feasible=True)
    assert isinstance(final, OptimizationResult) and isinstance(selected, OptimizationResult)
    assert not final.feasible
    np.testing.assert_allclose(selected.point, [0.0], atol=1e-12)
    assert selected.objective_value == pytest.approx(0.0, abs=1e-12)
    assert selected.feasible


def test_refinement_requires_a_scalar_solver_and_its_own_name() -> None:
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="refinement"):
        solve(problem, "pattern-search", refinement="pareto-search")
    with pytest.raises(TypeError, match="refinement"):
        solve(problem, "pattern-search", refinement=solve)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="refinement_options"):
        solve(problem, "pattern-search", refinement_options={"maxiter": 5})
    with pytest.raises(ValueError, match="refinement"):
        solve(
            OptimizationProblem(
                lambda x: np.column_stack((x[:, 0] ** 2, (1.0 - x[:, 0]) ** 2)),
                [[0.5]],
                Bounds([0.0], [1.0]),
            ),
            "pareto-search",
            options=ParetoSearchOptions(max_iterations=0, population_size=2),
            refinement="scipy-minimize",
        )


def test_workflow_options_require_a_named_solver() -> None:
    problem = OptimizationProblem(lambda x: x[:, 0] ** 2, [[0.5]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="workflow"):
        solve(problem, lambda current: solve(current), log_evaluations=True)
    residual = LeastSquaresProblem(residual=lambda x: x - 1.0, initial_design=[0.0])
    with pytest.raises(ValueError, match="workflow"):
        solve(residual, "gauss-newton", log_evaluations=True)
