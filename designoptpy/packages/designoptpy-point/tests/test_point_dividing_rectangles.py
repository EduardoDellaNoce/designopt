# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check DIRECT search quality, partition choices and global gap certificates."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
)
from designoptpy.point.benchmarks import branin, hartman3, hartman6, shekel
from designoptpy.point.methods.dividing_rectangles import (
    DividingRectanglesIteration,
    DividingRectanglesOptions,
    dividing_rectangles,
)
from designoptpy.point.results import IterationRecord


def _shekel(x: FloatArray, wells: int) -> FloatArray:
    """Add the remaining wells from Finkel's DIRECT User Guide, appendix A.1."""
    values = shekel(x)
    for center, offset in (
        ([2, 9, 2, 9], 0.6),
        ([5, 5, 3, 3], 0.3),
        ([8, 1, 8, 1], 0.7),
        ([6, 2, 6, 2], 0.5),
        ([7, 3.6, 7, 3.6], 0.5),
    )[: wells - 5]:
        values -= 1 / (np.sum((x - center) ** 2, axis=1) + offset)
    return values


@pytest.mark.parametrize(
    ("objective", "lower", "upper", "minimum", "counts"),
    [
        (shekel, [0] * 4, [10] * 4, -10.1532, (103, 155)),
        (partial(_shekel, wells=7), [0] * 4, [10] * 4, -10.4029, (97, 145)),
        (partial(_shekel, wells=10), [0] * 4, [10] * 4, -10.5364, (97, 145)),
        (hartman3, [0] * 3, [1] * 3, -3.86278, (83, 199)),
        (hartman6, [0] * 6, [1] * 6, -3.32237, (213, 571)),
        (branin, [-5, 0], [10, 15], 0.39788735772973816, (63, 195)),
    ],
)
def test_direct_reaches_both_published_accuracy_targets(
    objective: Callable[[FloatArray], FloatArray],
    lower: list[int],
    upper: list[int],
    minimum: float,
    counts: tuple[int, int],
) -> None:
    """Check Jones, Perttunen and Stuckman (1993), Table 2, without fixing probe order."""
    rows: list[float] = []

    def observed(x: FloatArray) -> FloatArray:
        assert np.all((x >= lower) & (x <= upper))
        values = objective(x)
        rows.extend(values.tolist())
        return values

    problem = OptimizationProblem.from_bounds(observed, lower, lower, upper)
    result = dividing_rectangles(
        problem, options=DividingRectanglesOptions(max_evaluations=counts[1])
    )
    for count, tolerance in zip(counts, (0.01, 0.0001), strict=True):
        assert abs(min(rows[:count]) - minimum) < tolerance * abs(minimum)
    assert result.objective_value == min(rows)
    assert result.counts.objective == len(rows) <= counts[1]
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.lower_bound is result.gap is None


def test_local_bias_splits_one_of_several_tied_rectangles() -> None:
    """A flat objective ties all three first-generation intervals."""
    problem = OptimizationProblem.from_bounds(lambda x: np.zeros(len(x)), [0, 3], [0, 3], [6, 3])
    options = DividingRectanglesOptions(max_iterations=2, retain_trials=True)
    for biased, selected in ((False, 3), (True, 1)):
        result = dividing_rectangles(problem, options=replace(options, locally_biased=biased))
        record = result.history[-1]
        assert isinstance(record, DividingRectanglesIteration)
        assert len(record.potentially_optimal_centers) == selected
        assert record.rectangle_count == result.rectangle_count == 3 + 2 * selected
        assert record.trial_points is not None and not record.trial_points.flags.writeable
        assert np.all(record.trial_points[:, 1] == 3)
        assert result.status is OptimizationStatus.MAX_ITERATIONS and not result.success


def test_local_bias_uses_every_physical_corner_for_the_certificate() -> None:
    """A partial first division leaves the long physical coordinate undivided."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 1], [1, 1], [0, 0], [6, 8], evaluation_budget=EvaluationBudget(3)
    )
    options = DividingRectanglesOptions(locally_biased=True, lipschitz_constant=1, gap_tolerance=4)
    result = dividing_rectangles(problem, options=options)
    assert result.counts.objective == 3 and result.rectangle_count == 3
    assert result.lower_bound is not None and (4 - Fraction(result.lower_bound)) ** 2 >= 17
    assert result.gap is not None and result.gap >= math.sqrt(17)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS and not result.success


def test_center_rounding_and_small_changes_cannot_close_a_false_gap() -> None:
    """The rounded midpoint can be an endpoint. Subtraction can also hide a positive gap."""
    lower = 1.0
    upper = math.nextafter(lower, math.inf)
    problem = OptimizationProblem.from_bounds(lambda x: -x[:, 0], [lower], [lower], [upper])
    options = DividingRectanglesOptions(
        max_iterations=0, lipschitz_constant=1, gap_tolerance=(upper - lower) / 2
    )
    result = dividing_rectangles(problem, options=options)
    assert result.lower_bound == -upper and result.gap == upper - lower
    assert not result.success
    large = OptimizationProblem.from_bounds(lambda x: 1e30 + x[:, 0], [0], [0], [1])
    result = dividing_rectangles(large, options=options)
    assert result.lower_bound is not None and result.lower_bound < 1e30
    assert result.gap is not None and result.gap >= 0.5 and not result.success


def test_barrier_omits_infeasible_objectives_and_auxiliary_bound_needs_an_incumbent() -> None:
    """Only finite actual center values and a feasible upper bound support OPTIMAL."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [0],
        [6],
        constraints=NonlinearConstraints(inequality=lambda x: 4 - x[:, 0]),
    )
    options = DividingRectanglesOptions(max_iterations=1, lipschitz_constant=1, gap_tolerance=5)
    barrier = dividing_rectangles(problem, options=options)
    assert barrier.feasible and barrier.objective_value == 5
    assert (barrier.counts.constraints, barrier.counts.objective) == (3, 1)
    assert (
        barrier.final_constraints is not None and barrier.final_constraints.inequality[0, 0] == -1
    )
    assert barrier.lower_bound is barrier.gap is None and not barrier.success

    auxiliary = replace(options, constraint_handling="auxiliary-function")
    no_upper = dividing_rectangles(problem, options=replace(auxiliary, max_iterations=0))
    assert no_upper.lower_bound == 0 and no_upper.gap is None and not no_upper.success
    closed = dividing_rectangles(problem, options=auxiliary)
    assert closed.status is OptimizationStatus.OPTIMAL and closed.success
    assert closed.lower_bound == 0 and closed.gap == 5
    assert closed.counts.constraints == closed.counts.objective == 3


def test_auxiliary_function_explores_both_sides_of_a_constraint() -> None:
    """Different target values favor a feasible and an infeasible center at the same scale."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0],
        [0],
        [-3],
        [3],
        constraints=NonlinearConstraints(inequality=lambda x: -1 - x[:, 0], tolerance=0),
    )
    options = DividingRectanglesOptions(max_iterations=2, constraint_handling="auxiliary-function")
    result = dividing_rectangles(problem, options=options)
    record = result.history[1]
    assert isinstance(record, DividingRectanglesIteration)
    assert set(record.potentially_optimal_centers[:, 0]) == {-2, 0}
    assert result.feasible and result.objective_value == -2 / 3


def test_budget_and_callback_stops_keep_the_original_observation() -> None:
    """A denied center costs no rows. The callback sees every update and can veto success."""
    batches: list[int] = []

    def constraint(x: FloatArray) -> FloatArray:
        batches.append(len(x))
        return np.full(len(x), -float(len(batches)))

    def stop(record: IterationRecord) -> bool:
        return record.iteration == 2

    problem = OptimizationProblem.from_bounds(
        lambda x: abs(x[:, 0]),
        [1],
        [-9],
        [9],
        constraints=NonlinearConstraints(inequality=constraint),
    )
    empty = dividing_rectangles(problem, options=DividingRectanglesOptions(max_evaluations=0))
    assert empty.status is OptimizationStatus.MAX_EVALUATIONS and empty.feasible is None
    assert not batches and empty.rectangle_count == 0 and math.isnan(empty.objective_value)
    options = DividingRectanglesOptions(
        stop_callback=stop, history_limit=1, lipschitz_constant=1, gap_tolerance=1
    )
    result = dividing_rectangles(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.gap == 1 and len(result.history) == 1 and result.n_iterations == 2
    assert sum(batches) == result.counts.constraints == result.counts.objective
    assert result.final_constraints is not None
    assert result.final_constraints.inequality[0, 0] == -1


def test_invalid_controls_and_domains_are_rejected_before_sampling() -> None:
    """A gap needs finite parameters, and DIRECT needs finite continuous bounds."""
    with pytest.raises(ValueError, match="epsilon"):
        DividingRectanglesOptions(epsilon=-1)
    with pytest.raises(ValueError, match="lipschitz_constant"):
        DividingRectanglesOptions(lipschitz_constant=math.inf)
    with pytest.raises(ValueError, match="gap_tolerance"):
        DividingRectanglesOptions(gap_tolerance=math.nan)
    with pytest.raises(ValueError, match="finite"):
        dividing_rectangles(OptimizationProblem.from_bounds(lambda x: x[:, 0], [0], [0], [np.inf]))
    with pytest.raises(ValueError, match="integer"):
        dividing_rectangles(
            OptimizationProblem.from_bounds(lambda x: x[:, 0], [0], [0], [1], integer_variables=[0])
        )
