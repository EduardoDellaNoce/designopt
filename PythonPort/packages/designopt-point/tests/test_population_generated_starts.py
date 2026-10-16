"""Check generated populations and independent returned-design qualification.

An empty sample-major matrix requests population generation. Preparation must not evaluate an
absent design. Returned candidates still need original bounds, residual, and integer checks.
Controlled constraints distinguish successful generation from unverified feasibility.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point import (
    FeasibleStartOptions,
    GeneticAlgorithmOptions,
    LinearConstraints,
    MultiobjectiveOptimizationResult,
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    pareto_search,
    solve,
)
from designopt.point._accounting import account_evaluations
from designopt.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_skips_absent_start_and_checks_restrictions(
    multiobjective: bool,
) -> None:
    """Generated designs satisfy bounds, integer coordinates, and both constraint sources."""

    def objective(points: np.ndarray) -> np.ndarray:
        """Return a finite scalar or two finite opposing objectives for every requested row."""
        assert len(points) > 0, "an absent initial design must not reach the objective"
        if multiobjective:
            return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))
        return np.sum(points**2, axis=1)

    def inequality(points: np.ndarray) -> np.ndarray:
        """Accept bounded first coordinates and reject an unexpected empty preparation batch."""
        assert len(points) > 0, "an absent initial design must not reach the constraint"
        return points[:, :1] - 1.0

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 2)),
        [0.0, 0.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=inequality),
        linear_constraints=LinearConstraints(2, [[1.0, 1.0]], [2.0]),
        integer_variables=[1],
    )
    generator = np.random.default_rng(21)
    if multiobjective:
        result = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(population_size=4, max_iterations=0, generator=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        selected = result.pareto_designs
        assert selected.shape[0] > 0
        assert result.initial_feasible_design.shape == (0, 2)
        assert result.constraint_violation_feasible is None
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(
                population_size=4, max_iterations=0, generator=generator
            ),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, OptimizationResult)
        selected = result.point.reshape(1, -1)
        assert np.isfinite(result.objective_value)
    assert result.feasibility_result is None
    assert result.feasible
    assert np.all(problem.domain_contains(selected))
    assert np.all(result.problem.constraints.evaluate(selected).feasible())


@pytest.mark.parametrize("multiobjective", [False, True])
def test_generated_population_does_not_invent_feasibility(multiobjective: bool) -> None:
    """An always-violated requirement remains infeasible after generating a population."""

    def objective(points: np.ndarray) -> np.ndarray:
        """Return finite objectives so the constraint determines the acceptance outcome."""
        if multiobjective:
            return np.column_stack((points[:, 0], 1.0 - points[:, 0]))
        return points[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        objective,
        np.empty((0, 1)),
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.full((len(points), 1), 0.5)),
    )
    generator = np.random.default_rng(22)
    if multiobjective:
        result = solve(
            problem,
            "pareto-search",
            options=ParetoSearchOptions(population_size=4, max_iterations=0, generator=generator),
            feasible_start=FeasibleStartOptions(),
        )
        assert isinstance(result, MultiobjectiveOptimizationResult)
        assert result.pareto_designs.shape == (0, 1)
    else:
        result = solve(
            problem,
            "genetic-algorithm",
            options=GeneticAlgorithmOptions(
                population_size=4, max_iterations=0, generator=generator
            ),
            feasible_start=FeasibleStartOptions(),
        )
    assert not result.feasible
    assert not result.success
    assert result.feasibility_result is None


def test_domain_qualification_checks_integers_without_repairing_points() -> None:
    """An in-box fractional integer coordinate is rejected without changing its value."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        [[0.0, 0.0]],
        [0.0, 0.0],
        [2.0, 1.0],
        integer_variables=[0],
    )
    samples = np.array([[1.0, 0.5], [0.5, 0.5], [3.0, 0.5]])
    assert problem.domain_contains(samples).tolist() == [True, False, False]
    assert samples[1, 0] == pytest.approx(0.5, abs=1e-12)
    assert problem.domain_contains(np.empty((0, 2))).shape == (0,)


def test_accounted_solver_rejects_fractional_returned_integer_design() -> None:
    """Final qualification overrides claimed convergence for a fractional integer proposal."""

    @account_evaluations
    def fractional_solver(problem: OptimizationProblem) -> OptimizationResult:
        """Represent a backend that claims convergence without enforcing integer restrictions."""
        point = np.array([0.5])
        return OptimizationResult(
            problem=problem,
            point=point,
            objective_value=float(problem.objective(point.reshape(1, -1))[0]),
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="Backend claimed convergence.",
            n_iterations=0,
            counts=EvaluationCounts(),
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
        )

    problem = OptimizationProblem.from_bounds(
        lambda points: points[:, 0] ** 2,
        [[0.0]],
        [0.0],
        [2.0],
        integer_variables=[0],
    )
    result = fractional_solver(problem)
    assert not result.feasible
    assert not result.success
    assert result.status is OptimizationStatus.INFEASIBLE
    assert result.point[0] == pytest.approx(0.5, abs=1e-12)


def test_final_pareto_check_removes_designs_rejected_by_changed_model() -> None:
    """Previously accepted archive rows cannot survive a failed independent final check."""
    valid = True

    def inequality(points: np.ndarray) -> np.ndarray:
        """Change the model after its first population evaluation to expose stale evidence."""
        nonlocal valid
        residual = -0.5 if valid else 0.5
        valid = False
        return np.full((len(points), 1), residual)

    problem = OptimizationProblem.from_bounds(
        lambda points: np.column_stack((points[:, 0], 1.0 - points[:, 0])),
        [[0.0], [0.5], [1.0]],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=inequality),
    )
    result = pareto_search(
        problem, options=ParetoSearchOptions(population_size=3, max_iterations=0)
    )
    assert result.pareto_designs.shape == (0, 1)
    assert result.pareto_objectives.shape == (0, 2)
    assert not result.feasible
    assert not result.success
    assert result.status is OptimizationStatus.MAX_ITERATIONS
