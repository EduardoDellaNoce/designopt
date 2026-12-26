# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check multi-fidelity evaluation, promotion charges and budget decisions."""

import math

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point.multi_fidelity import MultiFidelityProblem, _MultiFidelityEvaluator
from designoptpy.point.problem import Bounds, EvaluationBudget
from designoptpy.point.results import EvaluationBudgetExceededError


def test_promotion_charges_full_resource_and_preserves_design_rows() -> None:
    """Promoting a design spends a new row and the entire higher resource."""
    calls: list[tuple[int, float]] = []

    def objective(x: FloatArray, resource: float) -> FloatArray:
        calls.append((len(x), resource))
        x *= resource
        return x

    box = Bounds(np.zeros(1), np.ones(1))
    problem = MultiFidelityProblem(objective, box, 2, 4, resource_budget=10)
    evaluator = _MultiFidelityEvaluator(problem)
    designs = np.array([[0.5], [1.0], [0.0]])
    np.testing.assert_array_equal(evaluator.objective(designs, 2), [1, 2, 0])
    assert evaluator.affordable_rows(3, 4) == 1
    with pytest.raises(EvaluationBudgetExceededError):
        evaluator.objective(designs[:2], 4)
    np.testing.assert_array_equal(evaluator.objective(designs[:1], 4), [2])
    assert evaluator.affordable_rows(1, 2) == 0
    assert evaluator.objective(designs[:0], 4).shape == (0,)
    assert calls == [(3, 2.0), (1, 4.0)]
    counts = evaluator.counts()
    assert (counts.objective, counts.objective_batches, counts.resource) == (4, 2, 10.0)


@pytest.mark.parametrize(("budget", "cap"), [(2, 3), (3, 2)])
def test_tighter_row_limit_applies_across_resources(budget: int, cap: int) -> None:
    """Rows already spent at a lower resource reduce the next batch size."""
    box = Bounds(np.zeros(1), np.zeros(1))
    problem = MultiFidelityProblem(lambda x, r: x[:, 0], box, 0.5, 1, EvaluationBudget(budget))
    evaluator = _MultiFidelityEvaluator(problem, max_evaluations=cap)
    evaluator.objective(np.zeros((1, 1)), 0.5)
    assert evaluator.affordable_rows(3, 1) == 1
    with pytest.raises(EvaluationBudgetExceededError):
        evaluator.objective(np.zeros((2, 1)), 1)
    assert evaluator.counts().resource == 0.5


def test_small_charges_count_even_when_the_reported_total_rounds_down() -> None:
    """A unit spent after a much larger charge must reduce the remaining budget."""
    box = Bounds(np.zeros(1), np.ones(1))
    large = 2**64
    problem = MultiFidelityProblem(
        lambda x, r: x[:, 0], box, 1, large, resource_budget=large + 4096
    )
    evaluator = _MultiFidelityEvaluator(problem)
    evaluator.objective(np.zeros(1), large)
    evaluator.objective(np.zeros(1), 1)
    assert evaluator.counts().resource == large
    assert evaluator.affordable_rows(4096, 1) == 4095


def test_problem_checks_the_resource_interval_and_finite_box() -> None:
    """An invalid resource range or unbounded variable fails before sampling."""
    box = Bounds(np.zeros(1), np.ones(1))
    with pytest.raises(ValueError, match="min_resource"):
        MultiFidelityProblem(lambda x, r: x, box, 0, 1)
    for maximum in (0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="max_resource"):
            MultiFidelityProblem(lambda x, r: x, box, 1, maximum)
    with pytest.raises(ValueError, match="resource_budget"):
        MultiFidelityProblem(lambda x, r: x, box, 1, 1, resource_budget=-1)
    with pytest.raises(ValueError, match="bounds"):
        MultiFidelityProblem(lambda x, r: x, Bounds(np.zeros(1), np.array([math.inf])), 1, 1)


@pytest.mark.parametrize("values", [np.zeros((1, 2)), np.array([0, math.inf]), np.array([1j, 0])])
def test_invalid_requests_spend_nothing_but_invalid_returns_count(values: FloatArray) -> None:
    """Only rows that reached the callback count, even if its output is invalid."""
    box = Bounds(np.zeros(1), np.ones(1))
    problem = MultiFidelityProblem(lambda x, r: values, box, 1, 1)
    evaluator = _MultiFidelityEvaluator(problem)
    with pytest.raises(ValueError, match="resource"):
        evaluator.objective(np.zeros(1), 2)
    with pytest.raises(ValueError, match="bounds"):
        evaluator.objective(np.array([2.0]), 1)
    with pytest.raises(ValueError, match="objective"):
        evaluator.objective(np.zeros((2, 1)), 1)
    counts = evaluator.counts()
    assert (counts.objective, counts.objective_batches, counts.resource) == (2, 1, 2.0)
