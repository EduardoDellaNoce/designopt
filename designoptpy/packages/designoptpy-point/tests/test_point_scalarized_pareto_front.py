# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check scalarizations, the payoff table and local evidence on a known front."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import pareto_reference_front, zdt
from designoptpy.point.methods.multiobjective import (
    achievement_scalarizing_function,
    nondominated_mask,
)
from designoptpy.point.methods.scalarized_pareto_front import (
    ScalarizedParetoFrontOptions,
    ScalarizedParetoFrontResult,
    ScalarizedParetoIteration,
    achievement_problem,
    chebyshev_problem,
    epsilon_constraint_problem,
    scalarized_pareto_front,
)
from designoptpy.point.options import FeasibleStartOptions
from designoptpy.point.problem import (
    EvaluationBudget,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import OptimizationStatus
from designoptpy.point.workflow_dispatch import solve


def test_scalarizations_preserve_constraint_groups_and_use_the_correct_weights() -> None:
    """A multiplier in Chebyshev becomes a divisor in achievement scalarization."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], 4 - x[:, 0])),
        [1],
        [0],
        [4],
        linear_constraints=LinearConstraints(1, np.array([[2.0]]), np.array([4.0]), tolerance=0.1),
        constraints=NonlinearConstraints(
            inequality=lambda x: -x[:, 0], equality=lambda x: x[:, 0] - 1, tolerance=0.01
        ),
    )
    x = np.array([[1.0], [2.0]])
    epsilon = epsilon_constraint_problem(problem, [1.5], primary=1)
    assert_allclose(np.asarray(epsilon.objective(x)), [3, 2])
    assert_allclose(epsilon.evaluate_constraints(x).inequality, [[-2, -1, -0.5], [0, -2, 0.5]])

    weights = np.array([2.0, 0.5])
    chebyshev = chebyshev_problem(problem, [1, 1], weights, augmentation=0.2)
    points = np.column_stack((x, [1.0, 2.0]))
    assert_allclose(np.asarray(chebyshev.objective(points)), [1.7, 3.0])
    residuals = chebyshev.evaluate_constraints(points)
    assert_allclose(residuals.inequality, [[-2.0, -1, -1, 0], [0, -2, 0, -1.5]])
    assert_allclose(residuals.equality, [[0], [1]])
    assert_allclose(np.asarray(residuals.inequality_tolerance), [0.1, 0.01, 0.01, 0.01])
    weights[:] = 0
    assert_allclose(np.asarray(chebyshev.objective(points)), [1.7, 3.0])

    achievement = achievement_problem(problem, [1, 1], [2, 0.5], augmentation=0.2)
    tight = np.column_stack((x, [4.0, 2.0]))
    expected = achievement_scalarizing_function(
        [[1, 3], [2, 2]], [1, 1], [2, 0.5], augmentation=0.2
    )
    assert_allclose(np.asarray(achievement.objective(tight)), expected)
    assert_allclose(
        achievement.evaluate_constraints(tight).inequality[:, -2:], [[-4.0, 0], [-1.5, 0]]
    )


@pytest.mark.parametrize("method", ["epsilon-constraint", "chebyshev", "achievement"])
def test_payoff_and_tradeoffs_on_zdt1(method: str) -> None:
    """Recover the ZDT1 endpoints and the interior solution without a global claim."""
    problem = OptimizationProblem.from_bounds(zdt, [0.5, 0], [0, 0], [1, 1])
    options = ScalarizedParetoFrontOptions(partitions=2)
    front = scalarized_pareto_front(
        problem, method=method, solver="scipy-minimize", options=options
    )
    assert front.status == OptimizationStatus.EVALUATIONS_COMPLETED
    assert not front.success and not front.budget_exhausted
    assert front.n_iterations == len(front.subproblems) == 5
    assert front.local_counts_complete
    assert_allclose(front.payoff_table, [[0, 1], [1, 0]], atol=1e-6)
    assert front.ideal is not None and front.nadir is not None
    assert_allclose(front.ideal, [0, 0], atol=1e-6)
    assert_allclose(front.nadir, [1, 1], atol=1e-6)
    assert np.all(nondominated_mask(front.pareto_objectives))
    assert np.all(problem.domain_contains(front.pareto_designs))
    reference = pareto_reference_front("ZDT1", front.pareto_designs[:, :1])
    assert_allclose(front.pareto_objectives, reference, atol=1e-5)
    middle = 0.25 if method == "epsilon-constraint" else (3 - np.sqrt(5)) / 2
    assert np.any(np.isclose(front.pareto_designs[:, 0], middle, atol=1e-5))
    for position, index in enumerate(front.archive_indices):
        row = front.subproblems[index]
        assert row.result.feasible and not row.dominated_by_archive
        assert row.objectives is not None
        assert_allclose(row.result.point[:2], front.pareto_designs[position])
        assert_allclose(row.objectives, front.pareto_objectives[position])
        assert row.gap is None
    if method != "epsilon-constraint":
        assert all(np.all(row.parameters > 0) for row in front.subproblems[2:])


def test_shared_row_budget_includes_objectives_inside_scalarized_constraints() -> None:
    """A denied observation leaves all earlier runs inspectable outside the budget."""
    objective_rows: list[int] = []
    constraint_rows: list[int] = []

    def objectives(points: FloatArray) -> FloatArray:
        objective_rows.append(len(points))
        return np.column_stack((points[:, 0], 1 - points[:, 0]))

    def residual(points: FloatArray) -> FloatArray:
        constraint_rows.append(len(points))
        return points[:, 0] - 0.9

    problem = OptimizationProblem.from_bounds(
        objectives, [0.2], [0], [1], constraints=NonlinearConstraints(inequality=residual)
    )
    controls = ScalarizedParetoFrontOptions(partitions=1)
    full = scalarized_pareto_front(problem, options=controls)
    assert full.counts.objective == sum(objective_rows)
    assert full.counts.constraints == sum(constraint_rows)
    assert full.counts.objective_batches == len(objective_rows)
    assert full.counts.constraint_batches == len(constraint_rows)
    objective_rows.clear()
    constraint_rows.clear()
    cap = full.counts.objective + full.counts.constraints - 1
    limited = replace(problem, evaluation_budget=EvaluationBudget(cap))
    front = solve(limited, "scalarized-pareto-front", options=controls, log_evaluations=True)
    assert isinstance(front, ScalarizedParetoFrontResult)
    assert front.status == OptimizationStatus.MAX_EVALUATIONS and front.budget_exhausted
    assert not front.success
    assert front.counts.objective == sum(objective_rows)
    assert front.counts.constraints == sum(constraint_rows)
    assert front.counts.objective + front.counts.constraints <= cap
    assert front.subproblems[-1].method == "chebyshev"
    for row in front.subproblems:
        local = row.result
        assert np.isfinite(local.merit_function(local.point)[0])
        local.problem.evaluate_constraints(local.point)

    empty = scalarized_pareto_front(problem, options=replace(controls, max_evaluations=0))
    assert empty.status == OptimizationStatus.MAX_EVALUATIONS and empty.feasible is None
    assert empty.counts.objective == empty.counts.constraints == 0
    assert empty.pareto_designs.shape == (0, 1)


def test_interrupted_payoff_counts_the_transformed_attempt() -> None:
    """The first probe can consume the model budget before a local score returns."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])), [0.2], [0], [1]
    )
    front = scalarized_pareto_front(
        problem, options=ScalarizedParetoFrontOptions(max_evaluations=1)
    )
    assert front.status == OptimizationStatus.MAX_EVALUATIONS
    assert front.counts.objective == front.counts.objective_batches == 1
    run = front.subproblems[0]
    assert run.result.counts.objective == run.result.counts.objective_batches == 1
    assert not run.local_counts_complete
    assert not front.history[0].local_counts_complete
    assert not front.local_counts_complete


def test_grid_completion_at_a_limit_preserves_the_archive_and_reports_the_limit() -> None:
    """Finishing the grid on the last row or run must report an exhausted budget."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])), [0.2], [0], [1]
    )
    controls = ScalarizedParetoFrontOptions(partitions=1)
    full = scalarized_pareto_front(problem, options=controls)
    last_run = replace(controls, max_iterations=full.n_iterations)
    last_row = replace(last_run, max_evaluations=full.counts.objective)
    for options, status in (
        (last_run, OptimizationStatus.MAX_ITERATIONS),
        (last_row, OptimizationStatus.MAX_EVALUATIONS),
    ):
        result = scalarized_pareto_front(problem, options=options)
        assert result.status == result.solver_status == status
        assert result.budget_exhausted and not result.success
        assert_allclose(result.pareto_objectives, full.pareto_objectives)


def test_row_limit_wins_before_the_grid_and_after_start_recovery() -> None:
    """A run limit or feasibility search must not hide an exact row stop."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0], 1 - x[:, 0])), [0.2], [0], [1]
    )
    controls = ScalarizedParetoFrontOptions(partitions=1, max_iterations=2)
    payoff = scalarized_pareto_front(problem, options=controls)
    assert payoff.status == OptimizationStatus.MAX_ITERATIONS
    tied = scalarized_pareto_front(
        problem, options=replace(controls, max_evaluations=payoff.counts.objective)
    )
    assert tied.status == tied.solver_status == OptimizationStatus.MAX_EVALUATIONS
    assert_allclose(tied.pareto_objectives, payoff.pareto_objectives)

    constrained = replace(
        problem, constraints=NonlinearConstraints(inequality=lambda x: 0.4 - x[:, 0])
    )
    options = ScalarizedParetoFrontOptions(partitions=1)
    full = solve(
        constrained,
        "scalarized-pareto-front",
        options=options,
        feasible_start=FeasibleStartOptions(),
    )
    assert full.status == OptimizationStatus.EVALUATIONS_COMPLETED
    assert full.feasibility_result is not None
    budget = EvaluationBudget(full.counts.objective + full.counts.constraints)
    recovered = solve(
        replace(constrained, evaluation_budget=budget),
        "scalarized-pareto-front",
        options=options,
        feasible_start=FeasibleStartOptions(),
    )
    assert recovered.status == recovered.solver_status == OptimizationStatus.MAX_EVALUATIONS
    assert recovered.budget_exhausted and not recovered.success


def test_progress_observes_each_local_status_before_history_thinning() -> None:
    """Stopping after a payoff run keeps its evidence and does not start the grid."""
    seen: list[ScalarizedParetoIteration] = []

    def stop(record: ScalarizedParetoIteration) -> bool:
        seen.append(record)
        return len(seen) == 2

    problem = OptimizationProblem.from_bounds(zdt, [0.5, 0], [0, 0], [1, 1])
    options = ScalarizedParetoFrontOptions(stop_callback=stop, history_limit=1)
    front = scalarized_pareto_front(problem, options=options)
    assert front.status == OptimizationStatus.STOPPED and not front.success
    assert front.history == (seen[-1],)
    assert [row.status for row in seen] == [row.result.status for row in front.subproblems]
    assert len(front.subproblems) == 2 and front.ideal is not None


def test_invalid_scalarization_controls_are_rejected() -> None:
    """Zero weights and invalid grid sizes must not reach a solver."""
    problem = OptimizationProblem.from_bounds(zdt, [0.5, 0], [0, 0], [1, 1])
    with pytest.raises(ValueError, match="weights"):
        chebyshev_problem(problem, [0, 0], [0, 1])
    with pytest.raises(ValueError, match="partitions"):
        ScalarizedParetoFrontOptions(partitions=0)
    with pytest.raises(ValueError, match="primary"):
        epsilon_constraint_problem(problem, [1], primary=2)
    with pytest.raises(ValueError, match="weight_floor"):
        ScalarizedParetoFrontOptions(weight_floor=0)
