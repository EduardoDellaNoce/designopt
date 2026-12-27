# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check simplicial graph minima, local evidence and shared row limits."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import branin
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.nelder_mead import NelderMeadOptions
from designoptpy.point.methods.simplicial_homology_global_optimization import (
    SimplicialHomologyIteration,
    SimplicialHomologyOptions,
    simplicial_homology_global_optimization,
)
from designoptpy.point.problem import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.results import OptimizationStatus


def test_branin_local_evidence_and_grid_reuse() -> None:
    """Find all three Branin solutions without promoting the local convergence evidence."""
    rows = 0

    def objective(x: FloatArray) -> FloatArray:
        nonlocal rows
        assert np.all((x >= [-5, 0]) & (x <= [10, 15]))
        rows += len(x)
        return branin(x)

    problem = OptimizationProblem.from_bounds(objective, [0, 0], [-5, 0], [10, 15])
    options = SimplicialHomologyOptions(candidate_tolerance=1e-4)
    result = simplicial_homology_global_optimization(problem, options=options)
    assert result.objective_value == pytest.approx(5 / (4 * math.pi), abs=1e-10)
    assert result.status == OptimizationStatus.POOL_SIZE_STABLE
    assert not result.success and not result.budget_exhausted
    assert len(result.candidates) == 3
    np.testing.assert_allclose(
        sorted(run.result.point[0] for run in result.candidates),
        [-math.pi, math.pi, 3 * math.pi],
        atol=1e-5,
    )
    assert all(run.result.converged for run in result.candidates)
    last = result.history[-1]
    assert isinstance(last, SimplicialHomologyIteration)
    assert last.stable_iterations == options.stable_iterations
    assert rows == result.counts.objective
    assert rows == last.vertex_count + sum(1 + run.counts.objective for run in result.local_runs)
    assert result.counts.subproblems == len(result.local_runs)


def test_freudenthal_diagonal_and_fixed_coordinate() -> None:
    """The lower and upper corners are neighbors, but the other diagonal is absent."""
    options = SimplicialHomologyOptions(
        initial_subdivisions=1, max_iterations=1, local_options=NelderMeadOptions(max_iterations=0)
    )
    for sign, expected in ((1, [[0, 7, 0]]), (-1, [[0, 7, 1], [1, 7, 0]])):

        def objective(x: FloatArray, sign: int = sign) -> FloatArray:
            return sign * (x[:, 0] - x[:, 2]) ** 2 + 0.1 * x[:, 0]

        problem = OptimizationProblem.from_bounds(objective, [[0, 7, 0]], [0, 7, 0], [1, 7, 1])
        result = simplicial_homology_global_optimization(problem, options=options)
        record = result.history[0]
        assert isinstance(record, SimplicialHomologyIteration)
        assert record.vertex_count == 4 and record.pool_size == len(expected)
        np.testing.assert_array_equal(record.starts, expected)
        assert result.status == OptimizationStatus.MAX_ITERATIONS
        assert all(not run.result.success for run in result.candidates)


def test_plateau_fallback_and_callback_priority() -> None:
    """A fallback start does not increase the strict pool size or hide a requested stop."""
    problem = OptimizationProblem.from_bounds(lambda x: np.zeros(len(x)), [0], [-1], [1])
    options = SimplicialHomologyOptions(
        stable_iterations=1,
        stop_callback=lambda record: record.iteration == 2,
        history_limit=1,
        retain_evaluations=True,
    )
    result = simplicial_homology_global_optimization(problem, options=options)
    assert result.status == OptimizationStatus.STOPPED
    assert result.n_iterations == len(result.local_runs) == 2
    assert len(result.history) == len(result.candidates) == 1
    record = result.history[0]
    assert isinstance(record, SimplicialHomologyIteration)
    assert record.pool_size == 0 and record.stable_iterations == 1
    assert record.evaluation is not None
    np.testing.assert_array_equal(record.starts, [[-1]])


@pytest.mark.parametrize("cap", [0, 5, 12, 19])
def test_outer_row_cap_and_constraint_witness(cap: int) -> None:
    """A partial grid or local run keeps the accepted residual and respects both row limits."""
    objectives = constraints = 0

    def objective(x: FloatArray) -> FloatArray:
        nonlocal objectives
        objectives += len(x)
        return -x[:, 0]

    def residual(x: FloatArray) -> FloatArray:
        nonlocal constraints
        constraints += len(x)
        return x[:, 0] + 1

    problem = OptimizationProblem.from_bounds(
        objective,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=residual),
        evaluation_budget=EvaluationBudget(cap),
    )
    result = simplicial_homology_global_optimization(
        problem, options=SimplicialHomologyOptions(max_evaluations=17)
    )
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == objectives
    assert result.counts.constraints == constraints
    assert objectives + constraints <= min(cap, 17)
    if cap == 0:
        assert result.feasible is None and math.isnan(result.objective_value)
        np.testing.assert_array_equal(result.point, [0])
    else:
        assert result.feasible and result.final_constraints is not None
        assert result.final_constraints.inequality[0, 0] == 0
        np.testing.assert_array_equal(result.point, [-1])
    if cap >= 12:
        assert result.local_runs[0].result.status == OptimizationStatus.MAX_EVALUATIONS


def test_local_limit_is_independent_of_outer_limit() -> None:
    """The grid search continues when a separate local cap denies the first observation."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0]),
    )
    options = SimplicialHomologyOptions(
        local_options=NelderMeadOptions(max_evaluations=1), max_iterations=2
    )
    result = simplicial_homology_global_optimization(problem, options=options)
    assert result.status == OptimizationStatus.MAX_ITERATIONS
    assert len(result.local_runs) == 2 and not result.candidates
    assert result.counts.objective == result.counts.constraints == 5


def test_unrepresentable_refinement_keeps_the_last_grid() -> None:
    """A rounded duplicate must not supply a false pool stability signal."""
    upper = np.nextafter(1.0, 2.0)
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1], [1], [upper])
    options = SimplicialHomologyOptions(
        initial_subdivisions=1,
        stable_iterations=1,
        local_options=NelderMeadOptions(max_iterations=0),
    )
    result = simplicial_homology_global_optimization(problem, options=options)
    assert result.status == OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert result.n_iterations == 1 and result.objective_value == 1.0


def test_local_and_outer_merits_stay_separate() -> None:
    """A low local merit at a worse outer design must not displace the best vertex."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0] ** 2, (x[:, 0] - 1) ** 2 - 10)), [0], [-2], [2]
    )
    options = SimplicialHomologyOptions(
        max_iterations=1,
        evaluation=EvaluationOptions(scalarizer=lambda values: values[:, 0]),
        local_options=NelderMeadOptions(
            evaluation=EvaluationOptions(scalarizer=lambda values: values[:, 1])
        ),
    )
    result = simplicial_homology_global_optimization(problem, options=options)
    assert result.candidates[0].result.objective_value == pytest.approx(-10)
    assert result.objective_value == 0
    np.testing.assert_array_equal(result.point, [0])


def test_unavailable_vertices_cannot_start_local_runs() -> None:
    """A rejected vertex cannot supply a fallback."""
    problem = OptimizationProblem.from_bounds(
        lambda x: PenalizedObjectiveValues(np.full(len(x), np.inf)), [0], [-1], [1]
    )
    result = simplicial_homology_global_optimization(problem)
    assert result.status == OptimizationStatus.NO_FINITE_CANDIDATE
    assert not result.local_runs and not result.candidates


def test_large_grid_prefix() -> None:
    """A small budget permits useful observations even when the full grid cannot fit."""
    large = OptimizationProblem.from_bounds(
        lambda x: np.sum(x, axis=1), np.empty((0, 80)), np.zeros(80), np.ones(80)
    )
    options = SimplicialHomologyOptions(max_evaluations=2)
    partial = simplicial_homology_global_optimization(large, options=options)
    assert partial.status == OptimizationStatus.MAX_EVALUATIONS and not partial.local_runs
    assert partial.counts.objective == 2 and partial.objective_value == 0


def test_invalid_controls() -> None:
    """Reject recursive local solvers and invalid grid and grouping controls before evaluation."""
    options = SimplicialHomologyOptions()
    with pytest.raises(ValueError, match="local_solver"):
        replace(options, local_solver="multistart")
    with pytest.raises(ValueError, match="initial_subdivisions"):
        replace(options, initial_subdivisions=0)
    with pytest.raises(ValueError, match="candidate_tolerance"):
        replace(options, candidate_tolerance=np.inf)
    with pytest.raises(ValueError, match="stable_iterations"):
        replace(options, stable_iterations=0)
