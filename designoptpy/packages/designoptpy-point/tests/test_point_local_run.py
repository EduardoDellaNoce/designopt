# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check local solver selection, retained evidence and shared evaluation budgets."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point.methods._local_run import (
    LocalRunRecord,
    _run_local,
    _validate_local_solver,
)
from designoptpy.point.methods.nelder_mead import NelderMeadOptions, NelderMeadResult
from designoptpy.point.methods.pattern_search import PatternSearchOptions
from designoptpy.point.problem import EvaluationBudget, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationResult, OptimizationStatus
from designoptpy.point.workflow_dispatch import solve


def test_local_solver_selection_checks_eligibility_and_options() -> None:
    """Reject an incompatible solver or option type before a method samples any starts."""
    for name in ("pareto-search", "dogbox", "sampling"):
        with pytest.raises(ValueError, match="local_solver"):
            _validate_local_solver(name)
    with pytest.raises(TypeError, match="NelderMeadOptions"):
        _validate_local_solver("nelder-mead", PatternSearchOptions())
    assert _validate_local_solver("Nelder_Mead", NelderMeadOptions()) == "nelder-mead"


def test_local_runs_share_callback_rows_and_keep_the_original_callbacks() -> None:
    """A second start cannot reuse spent rows, but inspecting the first result remains free."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2,
        initial_design=[0.0],
        lower=[0.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0] - 0.75),
        evaluation_budget=EvaluationBudget(total=6),
    )
    runs: list[LocalRunRecord] = []

    def search(counted: OptimizationProblem) -> OptimizationResult:
        """Spend one outer row, try two simplices and spend the remaining row."""
        counted.objective(counted.initial_design)
        start = np.array([0.25])
        for value in (0.25, 0.5):
            start[0] = value
            runs.append(
                _run_local(
                    counted,
                    start,
                    solver="nelder-mead",
                    options=NelderMeadOptions(max_iterations=0, retain_evaluations=True),
                    caller_problem=problem,
                )
            )
        counted.objective(counted.initial_design)
        return replace(runs[-1].result, problem=counted)

    outer = solve(problem, search)
    first, denied = runs
    assert (outer.counts.objective, outer.counts.constraints) == (4, 2)
    assert first.counts == first.result.counts
    assert (first.counts.objective, first.counts.constraints) == (2, 2)
    assert first.counts.objective_batches == first.counts.constraint_batches == 1
    assert first.result.status is OptimizationStatus.MAX_ITERATIONS
    assert isinstance(first.result, NelderMeadResult)
    assert first.result.initial_simplex_evaluations is not None
    assert first.result.final_constraints is not None
    assert_allclose(first.result.final_constraints.inequality, [[-0.5]])
    assert_allclose(first.start, [0.25])
    assert not first.start.flags.writeable
    assert_allclose(first.result.problem.initial_design, [[0.25]])
    assert denied.result.status is OptimizationStatus.MAX_EVALUATIONS
    assert denied.counts.objective == denied.counts.constraints == 0
    assert denied.counts.objective_batches == denied.counts.constraint_batches == 0
    assert_allclose(first.result.merit_function(first.start), [0.25**2])
    assert_allclose(denied.result.merit_function(denied.start), [0.5**2])


@pytest.mark.parametrize(("budget", "rows"), [(0, 0), (2, 1)])
def test_budget_exception_keeps_counts_without_inventing_a_candidate(
    budget: int, rows: int
) -> None:
    """A denied start or two-row poll gives no local result when pattern search raises."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: x[:, 0] ** 2,
        initial_design=[0.0],
        lower=[0.0],
        upper=[1.0],
        evaluation_budget=EvaluationBudget(total=budget),
    )
    run = _run_local(
        problem,
        [0.5],
        solver="pattern-search",
        options=PatternSearchOptions(complete_poll=True, batch_poll=True),
    )
    assert run.result.status is OptimizationStatus.MAX_EVALUATIONS
    assert not run.result.success
    assert run.result.feasible is None
    assert np.isnan(run.result.objective_value)
    assert run.counts.objective == run.counts.objective_batches == rows
