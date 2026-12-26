# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check StoGO box selection, local evidence and interrupted observations."""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import branin
from designoptpy.point.methods.stogo import StogoIteration, StogoOptions, stogo
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_branin_local_minimum_never_certifies_the_box_search() -> None:
    """Reach a published Branin minimum and keep local convergence separate."""
    rows = 0

    def objective(x: FloatArray) -> FloatArray:
        nonlocal rows
        assert np.all((x >= [-5, 0]) & (x <= [10, 15]))
        rows += len(x)
        return branin(x)

    problem = OptimizationProblem.from_bounds(objective, [0, 0], [-5, 0], [10, 15])
    options = StogoOptions(max_iterations=5, starts_per_box=1, rng=42)
    result = stogo(problem, options=options)
    assert result.objective_value == pytest.approx(5 / (4 * math.pi), abs=1e-10)
    assert result.status == OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.counts.objective == rows
    assert result.counts.subproblems == len(result.local_runs) == 5
    assert result.counts.gradient == 5 + sum(r.counts.gradient or 0 for r in result.local_runs)
    assert any(run.result.converged for run in result.local_runs)
    for box, run in zip(result.history, result.local_runs, strict=True):
        assert run.result.problem.objective is objective
        assert run.result.problem.bounds == box.bounds
        assert box.bounds.contains(run.start).all() and box.bounds.contains(run.result.point).all()
        distance = np.maximum(box.sample - box.bounds.lower, box.bounds.upper - box.sample)
        assert box.estimated_lower_bound == pytest.approx(
            box.sample_value - box.gradient_limits @ distance
        )
    _, left, right, child, sibling = result.history
    assert left.estimated_lower_bound is not None and right.estimated_lower_bound is not None
    best = left if left.estimated_lower_bound <= right.estimated_lower_bound else right
    assert child.parent_iteration == sibling.parent_iteration == best.iteration
    assert child.split_dimension == sibling.split_dimension == 1


def test_analytic_gradient_ranks_children_and_progress_precedes_the_next_draw() -> None:
    """Fixed coordinates stay fixed and thinning cannot change the random starts."""
    observed: list[StogoIteration] = []
    calls = 0

    def gradient(_scalar: Callable[[FloatArray], float], x: FloatArray) -> FloatArray:
        nonlocal calls
        calls += 1
        assert x[1] == 3.0
        return np.array([-1.0, 2.0])

    def stop(record: IterationRecord) -> bool:
        assert isinstance(record, StogoIteration)
        observed.append(record)
        return record.iteration == 4

    problem = OptimizationProblem.from_bounds(
        lambda x: 2 * x[:, 1] - x[:, 0], [0.2, 3], [0, 3], [1, 3]
    )
    options = StogoOptions(rng=7, stop_callback=stop, history_stride=2, history_limit=2)
    result = stogo(problem, options=options, gradient_function=gradient)
    assert result.status == OptimizationStatus.STOPPED and not result.success
    assert result.counts.gradient == calls
    assert len(result.local_runs) == 8
    assert [r.iteration for r in result.history] == [2, 4]
    assert [r.estimated_lower_bound for r in observed[1:3]] == [5.5, 5.0]
    assert observed[3].parent_iteration == 3
    assert observed[3].local_run_indices == (6, 7)
    np.testing.assert_array_equal(observed[0].sample, problem.initial_design[0])
    np.testing.assert_array_equal(observed[3].sample, [0.625, 3.0])
    replay = stogo(
        problem,
        options=replace(options, max_iterations=4, stop_callback=None, history_limit=None),
        gradient_function=gradient,
    )
    for run, repeated in zip(result.local_runs, replay.local_runs, strict=True):
        np.testing.assert_array_equal(run.start, repeated.start)


@pytest.mark.parametrize("cap", [0, 1, 2, 5, 7])
def test_interrupted_search_preserves_the_best_observation(cap: int) -> None:
    """A denied probe keeps earlier probes and any interrupted local solve without a fresh row."""
    rows: list[float] = []

    def square(x: FloatArray) -> FloatArray:
        rows.extend(x[:, 0].tolist())
        return x[:, 0] ** 2

    problem = OptimizationProblem.from_bounds(
        square, [0.9], [0], [1], evaluation_budget=EvaluationBudget(cap)
    )
    result = stogo(problem, options=StogoOptions(rng=3, max_evaluations=8))
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == len(rows) == cap
    if not rows:
        assert math.isnan(result.objective_value) and result.feasible is None
        assert result.initial_rng_state is None
    else:
        assert result.objective_value == pytest.approx(min(rows) ** 2)
        assert result.point[0] == min(rows) and result.feasible
    if cap in (5, 7):
        (run,) = result.local_runs
        assert run.result.status == OptimizationStatus.MAX_EVALUATIONS
        assert result.counts.subproblems == 1 and run.counts.objective == cap - 3
        assert result.history[-1].objective_value == result.objective_value
        assert result.history[-1].local_run_indices == (0,)


def test_initial_observation_reaches_the_row_limit_before_the_box_limit() -> None:
    """An exact initial row tie needs no gradient or random draw."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1.0], [0.0], [2.0])
    options = StogoOptions(max_iterations=0, max_evaluations=1)
    result = stogo(problem, options=options)
    assert result.status == OptimizationStatus.MAX_EVALUATIONS
    assert result.objective_value == 1.0 and result.counts.gradient == 0
    assert not result.local_runs and result.initial_rng_state is None


def test_subdivision_leaves_room_for_the_difference_stencil() -> None:
    """A deep search must not create boxes too narrow for local gradient probes."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1.0], [1.0], [1.000000002])
    result = stogo(problem, options=StogoOptions(rng=5, starts_per_box=1))
    assert result.status == OptimizationStatus.NO_REPRESENTABLE_PROGRESS
    assert result.n_iterations > 0 and not result.success
    assert result.objective_value == 1.0


def test_invalid_options_and_domains_fail_before_sampling() -> None:
    """The search requires valid local controls and a finite continuous box."""
    with pytest.raises(ValueError, match="starts_per_box"):
        StogoOptions(starts_per_box=0)
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [1.0], [0.0], [2.0])
    with pytest.raises(ValueError, match="finite"):
        stogo(replace(problem, bounds=Bounds(np.array([0.0]), np.array([np.inf]))))
    with pytest.raises(ValueError, match="integer"):
        stogo(replace(problem, integer_variables=np.array([0])))
    with pytest.raises(ValueError, match="constraints"):
        stogo(replace(problem, constraints=NonlinearConstraints(inequality=lambda x: -x)))
