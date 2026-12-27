# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Gomory cuts on original integer coordinates and exact mixed-integer slices."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from designoptpy.point.methods._gomory import gomory_cut
from designoptpy.point.methods.branch_and_bound import (
    BranchAndBoundIteration,
    BranchAndBoundOptions,
    branch_and_bound,
)
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import OptimizationStatus, SimplexBasis


def test_shifted_integer_bounds_keep_the_original_lattice() -> None:
    """Different bound widths must preserve the integer implication x + y <= 5."""
    model = LinearProgram(
        np.array([-1, -1]),
        0.0,
        Bounds(np.array([-3.0, -2.0]), np.array([4.0, 6.0])),
        inequality_matrix=np.array([[3, 3]]),
        inequality_rhs=np.array([17]),
        integer_variables=np.array([0, 1]),
    )
    plain = branch_and_bound(model)
    options = BranchAndBoundOptions(cuts="gomory", history_limit=0)
    strengthened = branch_and_bound(model, options=options)
    assert plain.status is strengthened.status is OptimizationStatus.OPTIMAL
    assert plain.objective_value == strengthened.objective_value == -5
    assert strengthened.n_iterations < plain.n_iterations
    assert not strengthened.history and strengthened.global_cuts == 1
    assert plain.global_cuts == plain.local_cuts == strengthened.local_cuts == 0


def test_cut_round_limit_applies_anew_in_children() -> None:
    """After one root cut and a split, a child can tighten a different variable."""
    model = LinearProgram(
        np.array([-1, -1, -1]),
        0.0,
        Bounds(np.zeros(3), np.full(3, 4.0)),
        inequality_matrix=np.diag([2, 3, 4]),
        inequality_rhs=np.array([5, 7, 9]),
        integer_variables=np.arange(3),
    )
    plain = branch_and_bound(model)
    strengthened = branch_and_bound(
        model, options=BranchAndBoundOptions(cuts="gomory", cut_rounds=1)
    )
    assert plain.status is strengthened.status is OptimizationStatus.OPTIMAL
    assert plain.objective_value == strengthened.objective_value == -6
    assert strengthened.global_cuts == 1 and strengthened.local_cuts > 0
    local = 0
    for node in strengthened.history:
        assert isinstance(node, BranchAndBoundIteration)
        assert node.global_cuts == int(node.depth == 0)
        assert node.local_cuts <= int(node.depth > 0)
        local += node.local_cuts
    assert local == strengthened.local_cuts


def test_tight_original_row_preserves_the_integer_assignment_after_a_cut() -> None:
    """A failed solve with fixed bounds must not lose the checked solution (1, 1)."""
    model = LinearProgram(
        np.array([-1, -1]),
        0.0,
        Bounds(np.zeros(2), np.array([1.0, 3.0])),
        inequality_matrix=np.array([[-7, 8], [9, -7]]),
        inequality_rhs=np.array([3, 2]),
        integer_variables=np.array([0, 1]),
    )
    plain = branch_and_bound(model)
    strengthened = branch_and_bound(model, options=BranchAndBoundOptions(cuts="gomory"))
    assert plain.status is strengthened.status is OptimizationStatus.OPTIMAL
    assert plain.objective_value == strengthened.objective_value == -2
    assert strengthened.point.tolist() == [1, 1]


@pytest.mark.parametrize("sign", [1, -1])
def test_safe_rounding_preserves_both_ends_of_each_integer_slice(sign: int) -> None:
    """Rounding a coefficient of magnitude one third can exclude a tight endpoint."""
    bounds = (
        Bounds(np.array([-4, -1, -1.5]), np.array([4, np.inf, np.inf]))
        if sign == 1
        else Bounds(np.array([-4, -np.inf, -np.inf]), np.array([4, 1, 1.5]))
    )
    relaxation = LinearProgram(
        np.array([-sign, 0, 0]),
        0.0,
        bounds,
        equality_matrix=np.array([[3, 1, 3]]),
        equality_rhs=np.array([0]),
    )
    basis = SimplexBasis(
        columns=np.array([0]),
        at_upper=np.array([False, sign < 0, sign < 0]),
        inequality_count=0,
    )
    point = sign * np.array([11 / 6, -1, -1.5])
    cut = gomory_cut(relaxation, basis, point, np.array([0]))
    assert cut is not None
    row, rhs = cut
    assert row @ point > rhs

    # At fixed x, the line 3x + y + 3z = 0 ends at y = -1 and z = -3/2.
    # Reflecting all coordinates tests the upper bounds with no finite lower bounds.
    a, b, c = (sign * Fraction(float(value)) for value in row)
    for x in range(-4, 2):
        assert a * x - b + c * (Fraction(1, 3) - x) <= Fraction(rhs)
        assert a * x + b * (Fraction(9, 2) - 3 * x) - c * Fraction(3, 2) <= Fraction(rhs)

    model = replace(relaxation, integer_variables=np.array([0]))
    plain = branch_and_bound(model)
    strengthened = branch_and_bound(model, options=BranchAndBoundOptions(cuts="gomory"))
    assert plain.status is strengthened.status is OptimizationStatus.OPTIMAL
    assert plain.objective_value == strengthened.objective_value == -1
    assert strengthened.global_cuts == 1


def test_split_origin_is_not_a_lower_bound() -> None:
    """Treating the split origin as a lower bound can remove the point (2, -1)."""
    relaxation = LinearProgram(
        np.zeros(2),
        0.0,
        Bounds(np.array([0, -np.inf]), np.array([3.0, 2.0])),
        equality_matrix=np.array([[2, 1]]),
        equality_rhs=np.array([3]),
    )
    basis = SimplexBasis(
        columns=np.array([0]), at_upper=np.array([False, False]), inequality_count=0
    )
    assert gomory_cut(relaxation, basis, np.array([1.5, 0]), np.array([0])) is None
