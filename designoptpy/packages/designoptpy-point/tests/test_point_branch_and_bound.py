# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check integer optima, interrupted trees and the evidence for each terminal status."""

from itertools import permutations, product

import numpy as np
import pytest

from designoptpy.point.methods.branch_and_bound import (
    BranchAndBoundIteration,
    BranchAndBoundOptions,
    branch_and_bound,
)
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import IterationRecord, OptimizationStatus


def test_rounded_integer_cannot_certify_a_different_assignment() -> None:
    """The equality fixes x to 2**53 + 1, which rounds to 2**53 in float64."""
    limit = float(2**53)
    program = LinearProgram(
        np.array([1.0, 0.0]),
        -limit,
        Bounds([0.0, limit - 1], [2 * limit, limit - 1]),
        equality_matrix=np.array([[1.0, 1.0]]),
        equality_rhs=np.array([2 * limit]),
        integer_variables=np.array([0]),
    )
    result = branch_and_bound(program)
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.feasible is None and not result.success
    assert result.unresolved_nodes == 1


def test_fixed_assignment_resolves_nearly_tied_lower_bounds() -> None:
    """Two rows at x = 2 differ by 2**-52. Only the higher endpoint is feasible."""
    slopes = np.array([-2.2, 3.8, -0.20000000000000018])
    rhs = np.array([-1.2100000000000002, 7.79, -0.2100000000000002])
    model = LinearProgram(
        np.array([0.0, 0.0, 1.0]),
        0.0,
        Bounds([0.0, 0.0, -np.inf], [3.0, 1.0, np.inf]),
        np.column_stack((slopes, [0.0, 1.0, 0.0], -np.ones(3))),
        rhs,
        integer_variables=np.array([0]),
    )
    result = branch_and_bound(model)
    endpoint = 2 * slopes[2] - rhs[2]
    assert result.status is OptimizationStatus.OPTIMAL and result.feasible
    np.testing.assert_array_equal(result.point[[0, 2]], [2.0, endpoint])
    assert result.objective_value == endpoint
    assert result.lower_bound is not None and result.lower_bound <= endpoint


def _knapsack() -> LinearProgram:
    """Return a knapsack whose LP relaxation takes half of the second item."""
    return LinearProgram(
        np.array([-3.0, -2.0]),
        0.0,
        Bounds(np.zeros(2), np.ones(2)),
        np.array([[2.0, 2.0]]),
        np.array([3.0]),
        integer_variables=np.arange(2),
    )


@pytest.mark.parametrize(
    "options",
    [
        BranchAndBoundOptions(),
        BranchAndBoundOptions(node_selection="depth-first", branching="pseudo-costs"),
    ],
)
def test_knapsack_bound_matches_enumeration(options: BranchAndBoundOptions) -> None:
    """The bound must cover the best feasible subset under both search policies."""
    reference = min(-3 * x - 2 * y for x, y in product(range(2), repeat=2) if 2 * x + 2 * y <= 3)
    result = branch_and_bound(_knapsack(), options=options)
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.feasible and result.success
    assert result.lower_bound == result.objective_value == reference
    assert result.absolute_gap == result.relative_gap == 0
    assert result.problem.has_integer_variables
    assert result.counts.subproblems > result.n_iterations
    assert result.history and isinstance(result.history[-1], BranchAndBoundIteration)
    assert result.history[-1].incumbent == reference


def test_assignment_matches_exhaustive_permutations() -> None:
    """The dependent assignment equalities must preserve both feasibility and optimality."""
    costs = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    reference = min(
        sum(costs[i, j] for i, j in enumerate(order)) for order in permutations(range(3))
    )
    rows = np.vstack((np.kron(np.eye(3), np.ones(3)), np.tile(np.eye(3), (1, 3))))
    model = LinearProgram(
        costs.ravel(),
        7.0,
        Bounds(np.zeros(9), np.ones(9)),
        equality_matrix=rows,
        equality_rhs=np.ones(6),
        integer_variables=np.arange(9),
    )
    result = branch_and_bound(model)
    assert result.success and result.feasible
    assert result.objective_value == result.lower_bound == reference + 7
    np.testing.assert_array_equal(rows @ result.point, np.ones(6))


def test_integer_infeasibility_needs_both_leaf_certificates() -> None:
    """A feasible root with 2x = 1 needs a certificate on each side of the split."""
    model = LinearProgram(
        np.ones(1),
        0.0,
        Bounds(np.zeros(1), np.ones(1)),
        equality_matrix=np.array([[2.0]]),
        equality_rhs=np.ones(1),
        integer_variables=np.array([0]),
    )
    result = branch_and_bound(model)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success and result.feasible is False
    assert result.infeasible_leaves == 2 and result.open_nodes == 0
    assert result.absolute_gap is result.relative_gap is None


def test_rounded_assignment_reoptimizes_continuous_variables() -> None:
    """Rounding x from 1.125 to 1 must move y to 0.125 and keep the open bound."""
    model = LinearProgram(
        np.array([0.0, 1.0]),
        0.0,
        Bounds(np.zeros(2), np.full(2, 2.0)),
        equality_matrix=np.ones((1, 2)),
        equality_rhs=np.array([1.125]),
        integer_variables=np.array([0]),
    )
    options = BranchAndBoundOptions(integrality_tolerance=0.2, max_nodes=1)
    result = branch_and_bound(model, options=options)
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.feasible and not result.success
    np.testing.assert_array_equal(result.point, [1.0, 0.125])
    assert result.lower_bound == 0
    assert result.absolute_gap == result.relative_gap == 0.125
    assert result.open_nodes == 2


def test_failed_relaxation_keeps_an_unresolved_leaf() -> None:
    """A pivot limit supplies neither an integer optimum nor an infeasibility proof."""
    result = branch_and_bound(_knapsack(), options=BranchAndBoundOptions(max_pivots=0))
    assert result.status is OptimizationStatus.NUMERICAL_ERROR
    assert result.open_nodes == result.unresolved_nodes == 1
    assert result.infeasible_leaves == 0 and result.lower_bound is None


def test_stop_receives_nodes_even_without_retained_history() -> None:
    """History limits must not suppress a callback or override its stop request."""
    visited: list[int] = []

    def stop(record: IterationRecord) -> bool:
        """Request a stop on the first node with a checked incumbent."""
        assert isinstance(record, BranchAndBoundIteration)
        visited.append(record.iteration)
        return record.incumbent is not None

    options = BranchAndBoundOptions(history_limit=0, stop_callback=stop)
    result = branch_and_bound(_knapsack(), options=options)
    assert result.status is OptimizationStatus.STOPPED and not result.success
    assert result.feasible and result.history == ()
    assert visited == list(range(1, result.n_iterations + 1))


@pytest.mark.parametrize(
    ("rhs", "expected"),
    [(0.0, OptimizationStatus.UNBOUNDED), (0.5, OptimizationStatus.DUAL_INFEASIBLE)],
)
def test_improving_ray_requires_an_integer_origin(rhs: float, expected: OptimizationStatus) -> None:
    """A free improving coordinate proves unboundedness only with a checked integer origin."""
    model = LinearProgram(
        np.array([0.0, -1.0]),
        0.0,
        Bounds(np.zeros(2), np.array([1.0, np.inf])),
        equality_matrix=np.array([[1.0, 0.0]]),
        equality_rhs=np.array([rhs]),
        integer_variables=np.array([0]),
    )
    result = branch_and_bound(model)
    assert result.status is expected and result.improving_ray is not None
    assert not result.success and result.absolute_gap is None


def test_invalid_integrality_tolerance_names_the_field() -> None:
    """Half-integer ties cannot qualify for assignment rounding."""
    with pytest.raises(ValueError, match="integrality_tolerance"):
        BranchAndBoundOptions(integrality_tolerance=0.5)
