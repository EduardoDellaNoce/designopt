# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Composite objective domains, proximal minimizers and work counts."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.composite import (
    CompositeProblem,
    _CompositeEvaluator,
    prox_box,
    prox_l1,
    prox_l2_ball,
    prox_nonnegative,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import EvaluationBudgetExceededError


def _boxed_problem() -> CompositeProblem:
    """Return a linear objective whose minimum lies at a corner."""
    box = Bounds(np.zeros(2), np.ones(2))
    slope = np.array([3.0, -4.0])
    return CompositeProblem(
        lambda x: x @ slope,
        lambda x: np.broadcast_to(slope, x.shape),
        partial(prox_box, bounds=box),
        lambda x: np.zeros(len(x)),
        np.array([0.5, 0.5]),
        box,
    )


def test_proximal_minimizers_by_row() -> None:
    """Each operator applies its own threshold or projection to each row."""
    v = np.array([[-3.0, 4.0], [0.25, -0.5]])
    box = Bounds(np.array([-1.0, 1.0]), np.array([1.0, 3.0]))
    np.testing.assert_array_equal(prox_l1(v, 0.25, weight=2.0), [[-2.5, 3.5], [0.0, 0.0]])
    np.testing.assert_array_equal(prox_l1(v, 2.0, bounds=box), [[-1.0, 2.0], [0.0, 1.0]])
    np.testing.assert_array_equal(prox_box(v, 1.0, bounds=box), [[-1.0, 3.0], [0.25, 1.0]])
    np.testing.assert_array_equal(prox_nonnegative(v, 1.0), [[0.0, 4.0], [0.25, 0.0]])
    np.testing.assert_allclose(prox_l2_ball(v, 1.0, radius=2.0), [[-1.2, 1.6], [0.25, -0.5]])
    large = np.full((1, 2), 1.5e308)
    np.testing.assert_allclose(prox_l2_ball(large, 1.0), [[2**-0.5, 2**-0.5]])


def test_projected_rows_pass_ball_indicator() -> None:
    """Rounding at the boundary must not exclude the projected design from the domain."""
    projected = prox_l2_ball([[13, 14, 15], [16, 17, 18]], 1.0)
    norms = np.linalg.norm(projected, axis=1)
    assert np.all(norms <= 1.0)
    np.testing.assert_allclose(norms, 1.0)
    tiny = prox_l2_ball([[2.0, 0.0]], 1.0, radius=1.8e-162)
    np.testing.assert_array_equal(tiny, [[1.8e-162, 0.0]])


def test_operator_domains() -> None:
    """Invalid proximal parameters fail even for empty batches."""
    empty = np.empty((0, 2))
    assert prox_l2_ball(empty, 1.0).shape == empty.shape
    with pytest.raises(ValueError, match="step"):
        prox_nonnegative(empty, 0.0)
    with pytest.raises(ValueError, match="weight"):
        prox_l1(empty, 1.0, weight=-1.0)
    with pytest.raises(ValueError, match="radius"):
        prox_l2_ball(empty, 1.0, radius=np.inf)


def test_box_domain_and_scalar_adapter() -> None:
    """The scalar adapter preserves exclusions from both the box and the domain of g."""
    problem = replace(
        _boxed_problem(),
        nonsmooth_value=lambda x: np.where(x[:, 0] > 0.75, np.inf, 0.0),
    )
    with pytest.raises(ValueError, match="initial_design"):
        replace(problem, initial_design=np.array([0.5, 2.0]))
    assert not problem.initial_design.flags.writeable
    values = ObjectiveEvaluator(problem.to_optimization_problem()).values(
        [[0.5, 0.5], [-1.0, 0.0], [1.0, 1.0]]
    )
    np.testing.assert_array_equal(values, [-0.5, np.inf, np.inf])


def test_mapping_respects_box_and_counts_prox_calls() -> None:
    """The gradient mapping shrinks near the blocking corner and vanishes there."""
    evaluator = _CompositeEvaluator(_boxed_problem())
    point = evaluator.problem.initial_design
    gradient = evaluator.gradient(point)
    assert evaluator.mapping_norm(point, gradient, 0.1) == pytest.approx(5.0)
    assert evaluator.mapping_norm(point, gradient, 1.0) == pytest.approx(np.sqrt(0.5))
    assert evaluator.mapping_norm(np.array([0.0, 1.0]), gradient, 1.0) == 0.0
    assert evaluator.counts().subproblems == 3
    assert evaluator.counts().gradient == 1
    assert evaluator.counts().objective == 0


def test_mapping_cannot_certify_lost_steps() -> None:
    """An unrepresentable gradient step provides no stationarity evidence."""
    evaluator = _CompositeEvaluator(_boxed_problem())
    point = evaluator.problem.initial_design
    gradient = evaluator.gradient(point)
    assert evaluator.mapping_norm(point, gradient, 1e-300) == np.inf
    assert evaluator.mapping_norm(point, gradient, 1e308) == np.inf


def test_unrepresentable_shrinkage_is_not_a_proximal_fixed_point() -> None:
    """Only a blocking bound can justify no movement under a positive L1 threshold."""
    point = np.array([1.0, -1.0])
    problem = CompositeProblem(
        lambda x: np.zeros(len(x)), np.zeros_like, prox_l1, lambda x: np.abs(x).sum(axis=1), point
    )
    evaluator = _CompositeEvaluator(problem)
    assert evaluator.mapping_norm(point, evaluator.gradient(point), 1e-20) == np.inf
    box = Bounds(np.array([1.0, -2.0]), np.array([2.0, -1.0]))
    np.testing.assert_array_equal(prox_l1(point, 1e-20, bounds=box), [point])


def test_prox_must_include_the_box() -> None:
    """A missing box indicator cannot silently create an apparent fixed point."""
    problem = replace(_boxed_problem(), prox=lambda v, step: v)
    evaluator = _CompositeEvaluator(problem)
    corner = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="box indicator"):
        evaluator.mapping_norm(corner, evaluator.gradient(corner), 1.0)


@pytest.mark.parametrize(("total", "cap"), [(1, 2), (2, 1)])
def test_paired_row_budget(total: int, cap: int) -> None:
    """The tighter row cap stops both value callbacks before any denied work."""
    calls: list[int] = []

    def value(rows: FloatArray) -> FloatArray:
        calls.append(len(rows))
        return np.zeros(len(rows))

    problem = replace(
        _boxed_problem(),
        smooth=value,
        nonsmooth_value=value,
        evaluation_budget=EvaluationBudget(total),
    )
    evaluator = _CompositeEvaluator(problem, cap)
    point = problem.initial_design
    assert evaluator.values(point) == (0.0, 0.0)
    with pytest.raises(EvaluationBudgetExceededError):
        evaluator.values(point)
    assert calls == [1, 1]
    assert evaluator.counts().objective == evaluator.counts().objective_batches == 1
    assert evaluator.feasible(point, np.nan) is None
    assert evaluator.feasible(point, np.inf) is False
    assert evaluator.feasible(point, 0.0) is True
