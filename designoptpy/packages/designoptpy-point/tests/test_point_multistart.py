# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check multistart screening, shared budgets and local evidence."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import branin
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods.multistart import (
    MultistartIteration,
    MultistartOptions,
    multistart,
)
from designoptpy.point.methods.nelder_mead import NelderMeadOptions
from designoptpy.point.problem import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.results import OptimizationStatus


@pytest.mark.parametrize("selection", ["all", "mlsl", "scatter-search"])
def test_branin_local_evidence(
    selection: Literal["all", "mlsl", "scatter-search"],
) -> None:
    """Reach the published Branin minimum without promoting any local convergence claim."""
    rows = 0

    def objective(x: FloatArray) -> FloatArray:
        nonlocal rows
        assert np.all((x >= [-5, 0]) & (x <= [10, 15]))
        rows += len(x)
        return branin(x)

    problem = OptimizationProblem.from_bounds(objective, [0, 0], [-5, 0], [10, 15])
    options = MultistartOptions(start_selection=selection, batch_size=4, max_iterations=2, rng=42)
    result = multistart(problem, options=options)
    assert result.objective_value == pytest.approx(5 / (4 * math.pi), abs=1e-10)
    assert result.counts.objective == rows
    assert result.status == OptimizationStatus.MAX_ITERATIONS and not result.success
    assert any(run.result.converged for run in result.candidates)
    assert result.candidates[0] is result.local_runs[result.candidate_indices[0]]
    assert result.candidates[0].result.problem.objective is objective


def test_mlsl_reconsiders_blocked_starts() -> None:
    """A shrinking critical ball can release a sample from the first batch."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0], [[0], [1], [2], [4]], [0], [8])
    options = MultistartOptions(
        start_selection="mlsl",
        batch_size=4,
        max_iterations=2,
        sigma=1.5,
        rng=12,
        local_options=NelderMeadOptions(max_iterations=0),
    )
    result = multistart(problem, options=options)
    samples: list[float] = []
    used: set[float] = set()
    for record in result.history:
        assert isinstance(record, MultistartIteration)
        samples.extend(record.samples[:, 0].tolist())
        n = len(samples)
        # In one dimension the length of the critical ball equals twice its radius.
        radius = 8 * options.sigma * math.log(n) / (2 * n)
        assert record.critical_distance == pytest.approx(radius)
        eligible = {x for x in samples if not any(0 < x - y <= radius for y in samples)}
        assert set(record.starts[:, 0]) == eligible - used
        used.update(eligible)
    assert 4 in used
    assert all(not run.result.success for run in result.candidates)


@pytest.mark.parametrize("scale", [1.0, 1e308])
def test_scatter_comparison_survives_an_unrepresentable_diagonal(scale: float) -> None:
    """An overflowing start-to-endpoint distance must not suppress an eligible second start."""
    options = MultistartOptions(
        start_selection="scatter-search", batch_size=2, max_iterations=2, rng=29
    )
    edge = 0.8 * scale
    problem = OptimizationProblem.from_bounds(
        lambda x: -np.sum(x / scale, axis=1),
        [[-edge, -edge]] * 2,
        [-edge, -edge],
        [edge, edge],
    )
    result = multistart(problem, options=options)
    assert len(result.local_runs) == 2


def test_scatter_merit_and_distance_filters() -> None:
    """Repeated rejections raise the threshold while a large basin blocks nearby starts."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [[1], [2]], [-2], [2])
    options = MultistartOptions(
        start_selection="scatter-search",
        batch_size=2,
        max_iterations=4,
        rng=3,
        wait_cycle=1,
        distance_factor=3,
    )
    result = multistart(problem, options=options)
    narrow = multistart(problem, options=replace(options, distance_factor=0.01))
    assert len(result.local_runs) == 1 < len(narrow.local_runs)
    threshold = 1.0
    for wide, small in zip(result.history[1:], narrow.history[1:], strict=True):
        assert isinstance(wide, MultistartIteration)
        assert isinstance(small, MultistartIteration)
        np.testing.assert_array_equal(wide.samples, small.samples)
        for merit in wide.sample_objectives:
            if merit > threshold:
                threshold += options.threshold_factor * (1 + abs(threshold))
            else:
                threshold = merit
        assert wide.merit_threshold == pytest.approx(threshold)


def test_uniform_posterior_counts_only_random_starts() -> None:
    """Five random starts in one basin give a posterior mean of one unseen minimum."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1], [-2], [2])
    options = MultistartOptions(
        local_solver="limited-memory-bfgs",
        batch_size=3,
        max_iterations=2,
        estimate_unseen=True,
        rng=3,
    )
    result = multistart(problem, options=options)
    assert len(result.local_runs) == 6 and len(result.candidates) == 1
    assert result.estimated_unseen_minima == pytest.approx(1.0)
    assert result.counts.gradient == sum(run.counts.gradient or 0 for run in result.local_runs)
    short = multistart(problem, options=replace(options, max_iterations=1))
    assert short.estimated_unseen_minima is None


def test_local_merit_cannot_replace_the_outer_merit() -> None:
    """A low local merit at the wrong endpoint cannot displace the best outer observation."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x[:, 0] ** 2, (x[:, 0] - 1) ** 2 - 10)), [0], [-2], [2]
    )
    options = MultistartOptions(
        batch_size=1,
        max_iterations=1,
        evaluation=EvaluationOptions(scalarizer=lambda values: values[:, 0]),
        local_options=NelderMeadOptions(
            evaluation=EvaluationOptions(scalarizer=lambda values: values[:, 1])
        ),
    )
    result = multistart(problem, options=options)
    assert result.candidates[0].result.objective_value == pytest.approx(-10)
    assert result.objective_value == 0
    np.testing.assert_array_equal(result.point, [0])


@pytest.mark.parametrize("cap", [0, 3, 7, 12])
def test_shared_row_cap_keeps_the_accepted_witness(cap: int) -> None:
    """A nested budget stop keeps the actual residual of the feasible initial observation."""
    objective_rows = 0
    constraint_rows = 0

    def objective(x: FloatArray) -> FloatArray:
        nonlocal objective_rows
        objective_rows += len(x)
        return x[:, 0] ** 2

    def residual(x: FloatArray) -> FloatArray:
        nonlocal constraint_rows
        constraint_rows += len(x)
        return np.full(len(x), -1.0 if constraint_rows == 1 else 1.0)

    problem = OptimizationProblem.from_bounds(
        objective,
        [1],
        [-2],
        [2],
        constraints=NonlinearConstraints(inequality=residual),
        evaluation_budget=EvaluationBudget(cap),
    )
    result = multistart(problem, options=MultistartOptions(batch_size=1, rng=3))
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.counts.objective == objective_rows
    assert result.counts.constraints == constraint_rows
    assert objective_rows + constraint_rows <= cap
    if cap == 0:
        assert math.isnan(result.objective_value) and result.feasible is None
        assert not result.local_runs
    else:
        assert result.feasible and result.final_constraints is not None
        assert result.final_constraints.inequality[0, 0] == -1
    if cap >= 7:
        assert result.local_runs[0].result.status == OptimizationStatus.MAX_EVALUATIONS


def test_invalid_start_policy() -> None:
    """Reject recursive starts, invalid screening controls and a biased posterior sample."""
    with pytest.raises(ValueError, match="local_solver"):
        MultistartOptions(local_solver="sampling")
    with pytest.raises(ValueError, match="sigma"):
        MultistartOptions(start_selection="mlsl", sigma=np.inf)
    with pytest.raises(ValueError, match="estimate_unseen"):
        MultistartOptions(start_selection="scatter-search", estimate_unseen=True)


def test_local_cap_does_not_spend_outer_budget() -> None:
    """A denied local evaluation supplies neither an endpoint nor an outer stop signal."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [1],
        [-2],
        [2],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, 0]),
    )
    options = MultistartOptions(
        batch_size=1,
        max_iterations=3,
        local_options=NelderMeadOptions(max_evaluations=1),
        history_limit=1,
        stop_callback=lambda record: record.iteration == 2,
        rng=3,
    )
    result = multistart(problem, options=options)
    assert result.status == OptimizationStatus.STOPPED
    assert len(result.local_runs) == result.n_iterations == 2
    assert not result.candidates
    assert result.counts.objective == result.counts.constraints == 2
    assert len(result.history) == 1 and result.history[0].iteration == 2


def test_infinite_merits_are_unavailable() -> None:
    """Rejected samples cannot supply local starts or candidates."""
    problem = OptimizationProblem.from_bounds(
        lambda x: PenalizedObjectiveValues(np.full(len(x), np.inf)), [1], [-2], [2]
    )
    result = multistart(problem, options=MultistartOptions(batch_size=1, max_iterations=1))
    assert result.status == OptimizationStatus.NO_FINITE_CANDIDATE
    assert not result.candidates and not result.local_runs
