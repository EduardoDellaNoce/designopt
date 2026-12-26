# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Promotions, target selection and work limits in multi-fidelity search."""

import math
from dataclasses import replace

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods.successive_halving import (
    SuccessiveHalvingOptions,
    successive_halving,
)
from designoptpy.point.multi_fidelity import MultiFidelityProblem
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import IterationRecord, OptimizationStatus


def _problem() -> MultiFidelityProblem:
    """Make every cheap value smaller than every full-resource value."""
    return MultiFidelityProblem(lambda x, r: x[:, 0] ** 2 + r, Bounds([-1.0], [1.0]), 1, 9)


def test_single_bracket_promotes_by_rank_and_charges_the_full_resource() -> None:
    """Promotion keeps the best rows even when the higher resource increases every value."""
    problem = _problem()
    options = SuccessiveHalvingOptions(brackets="single", rng=42)
    result = successive_halving(problem, options=options)
    assert result.rungs == successive_halving(problem, options=options).rungs
    first, second, final = result.rungs
    assert [(len(r.designs), r.resource) for r in result.rungs] == [(9, 1), (3, 3), (1, 9)]
    np.testing.assert_array_equal(second.designs, first.designs[np.argsort(first.values)[:3]])
    np.testing.assert_array_equal(final.designs[0], second.point)
    np.testing.assert_array_equal(result.point, first.point)
    assert result.objective_value == 9 + np.min(first.designs[:, 0] ** 2)
    assert math.isnan(result.initial_objective_value)
    assert result.counts.objective == 13 and result.counts.resource == 27
    assert result.status is OptimizationStatus.EVALUATIONS_COMPLETED
    assert not result.success and not result.budget_exhausted


def test_default_runs_all_hyperband_brackets() -> None:
    """Later brackets give designs a chance when cheap evaluations reverse the ranking."""
    problem = MultiFidelityProblem(
        lambda x, r: x[:, 0] if r < 9 else -x[:, 0], Bounds([0.0], [1.0]), 1, 9
    )
    options = SuccessiveHalvingOptions(rng=7)
    default = successive_halving(problem, options=options)
    assert (
        default.rungs
        == successive_halving(problem, options=replace(options, brackets="hyperband")).rungs
    )
    assert (
        default.objective_value
        < successive_halving(problem, options=replace(options, brackets="single")).objective_value
    )


def test_hyperband_uses_ceiling_at_the_start_and_floor_for_each_promotion() -> None:
    """Check all bracket sizes and the best full-resource observation across brackets."""
    calls: list[tuple[int, float]] = []

    def objective(x: FloatArray, resource: float) -> FloatArray:
        calls.append((len(x), resource))
        return x[:, :1] ** 2 + resource

    problem = MultiFidelityProblem(objective, Bounds([-1.0, 5.0], [1.0, 5.0]), 1, 81)
    options = SuccessiveHalvingOptions(brackets="hyperband", history_limit=1, rng=3)
    result = successive_halving(problem, options=options)
    sizes = [[81, 27, 9, 3, 1], [34, 11, 3, 1], [15, 5, 1], [8, 2], [5]]
    expected = [
        (s, i, size, 81 / 3 ** (s - i))
        for s, bracket in zip(range(4, -1, -1), sizes, strict=True)
        for i, size in enumerate(bracket)
    ]
    assert [(r.bracket, r.rung, len(r.designs), r.resource) for r in result.rungs] == expected
    assert calls == [(n, r) for _, _, n, r in expected]
    assert result.counts.objective == sum(n for n, _ in calls)
    assert result.counts.resource == sum(n * r for n, r in calls)
    assert result.counts.objective_batches == len(calls) == result.n_iterations
    assert result.history == (result.rungs[-1],)
    assert all(problem.bounds.contains(r.designs).all() for r in result.rungs)
    full = np.vstack([r.designs for r in result.rungs if r.resource == 81])
    np.testing.assert_array_equal(result.point, full[np.argmin(full[:, 0] ** 2)])
    assert result.objective_value == 81 + result.point[0] ** 2
    assert not result.success and not result.budget_exhausted


def test_partial_promotion_preserves_rows_without_completing_the_rung() -> None:
    """A partial rung spends its affordable prefix but supplies no target merit or callback."""
    completed: list[IterationRecord] = []

    def observe(record: IterationRecord) -> bool:
        completed.append(record)
        return False

    problem = replace(_problem(), resource_budget=16)
    options = SuccessiveHalvingOptions(rng=8, stop_callback=observe)
    result = successive_halving(problem, options=options)
    first, partial = result.rungs
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.budget_exhausted and "resource" in result.message
    assert result.history == tuple(completed) == (first,) and result.n_iterations == 1
    assert partial.planned_size == 3 and result.counts == partial.counts
    assert result.counts.objective == 11 and result.counts.resource == 15
    np.testing.assert_array_equal(partial.designs, first.designs[np.argsort(first.values)[:2]])
    np.testing.assert_array_equal(result.point, partial.point)
    assert math.isnan(result.objective_value)
    assert result.merit_function(result.point)[0] == 9 + result.point[0] ** 2


def test_partial_final_rung_can_improve_the_returned_target() -> None:
    """A short final batch can supply the best full-resource value."""
    problem = replace(_problem(), evaluation_budget=EvaluationBudget(20))
    result = successive_halving(
        problem, options=SuccessiveHalvingOptions(brackets="hyperband", rng=7)
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 5 and len(result.rungs) == 6
    final = result.rungs[-1]
    assert len(final.values) == 1 and final.planned_size == 3
    assert result.objective_value == final.objective_value
    assert result.objective_value < min(
        r.objective_value for r in result.rungs[:-1] if r.resource == 9
    )
    assert result.counts.objective == 20


def test_exact_limits_take_precedence_over_schedule_completion() -> None:
    """A tie with each cap gives a budget stop and keeps the full run."""
    problem = _problem()
    options = SuccessiveHalvingOptions(brackets="single", max_iterations=3, rng=42)
    limited = successive_halving(problem, options=options)
    assert limited.status is OptimizationStatus.MAX_ITERATIONS
    for run in (
        successive_halving(problem, options=replace(options, max_evaluations=13)),
        successive_halving(replace(problem, resource_budget=27), options=options),
    ):
        assert run.rungs == limited.rungs and run.budget_exhausted and not run.success
        assert run.status is OptimizationStatus.MAX_EVALUATIONS
    # Three float charges of 1/3 sum to just under 1, even though the total rounds up.
    near = replace(problem, min_resource=0.25, max_resource=1, resource_budget=2)
    rounded = successive_halving(near, options=options)
    assert rounded.counts.resource == 2 and not rounded.budget_exhausted


def test_custom_sample_size_keeps_one_finalist_and_ties_keep_input_order() -> None:
    """Use the deepest possible single bracket and stop after its callback."""
    problem = replace(_problem(), objective=lambda x, r: np.zeros(len(x)), max_resource=10)
    options = SuccessiveHalvingOptions(
        brackets="single",
        reduction_factor=2,
        n_designs=5,
        stop_callback=lambda record: record.iteration == 3,
        rng=7,
    )
    result = successive_halving(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    first, second, final = result.rungs
    assert [r.resource for r in result.rungs] == [2.5, 5, 10]
    np.testing.assert_array_equal(first.designs[:2], second.designs)
    np.testing.assert_array_equal(first.designs[:1], final.designs)


def test_extreme_resource_ratio_respects_the_row_cap_before_sampling() -> None:
    """Neither an overflowing ratio nor a huge reduction factor requires a huge allocation."""
    problem = replace(_problem(), min_resource=math.ulp(0.0), max_resource=2.0**1023)
    options = SuccessiveHalvingOptions(max_evaluations=1, reduction_factor=2**699, rng=1)
    result = successive_halving(problem, options=options)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 1 and result.counts.resource == problem.min_resource
    assert result.rungs[0].planned_size == 2**2097
    with pytest.raises(ValueError, match="max_evaluations"):
        successive_halving(problem, options=replace(options, max_evaluations=None))
    denied = successive_halving(replace(problem, resource_budget=0), options=options)
    assert denied.initial_rng_state is None and denied.feasible is None
    assert denied.counts.objective == 0 and not denied.rungs and math.isnan(denied.objective_value)


def test_invalid_schedule_names_the_option() -> None:
    """The multiplier must reduce the bracket, and Hyperband fixes its own sizes."""
    with pytest.raises(ValueError, match="reduction_factor"):
        SuccessiveHalvingOptions(reduction_factor=1)
    with pytest.raises(ValueError, match="n_designs"):
        SuccessiveHalvingOptions(brackets="hyperband", n_designs=5)
