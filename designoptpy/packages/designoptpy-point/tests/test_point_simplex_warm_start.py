# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check bounded dual simplex against analytic solutions and cold starts."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.point.methods.simplex import SimplexIteration, SimplexOptions, simplex
from designoptpy.point.results import OptimizationStatus


def test_tightening_a_lower_bound_can_move_an_upper_nonbasic_down() -> None:
    """The dual ratio test must allow a nonbasic variable to decrease from its upper bound."""
    rows = ([-2.0, -1.0], 1.0, None, None, [[1.0, 1.0]], [4.0])
    parent = simplex(
        *rows, [0, 0], [3, 6], options=SimplexOptions(history_limit=0, retain_tableau=False)
    )
    assert parent.basis is not None and parent.tableau is None
    assert_allclose(parent.point, [3, 1])
    assert parent.basis.at_upper.tolist() == [True, False]
    cold = simplex(*rows, [0, 2], [3, 6])
    warm = simplex(*rows, [0, 2], [3, 6], warm_start=parent.basis)
    assert warm.success and cold.success
    assert warm.phase_one_status is None and warm.n_iterations == 1
    assert_allclose(warm.point, [2, 2])
    assert warm.objective_value == pytest.approx(cold.objective_value)
    assert warm.dual_certificate is not None and warm.dual_certificate.certified
    assert warm.dual_lower_bound == pytest.approx(-5)
    assert parent.basis.at_upper.tolist() == [True, False]


def test_dual_pivots_share_the_budget_and_keep_absolute_history_numbers() -> None:
    """A basic variable can cross its opposite bound and require another dual pivot."""
    rows = ([1, 2, 0], 0.0, None, None, [[1, 1, 1]], [6], [0, 0, 0])
    parent = simplex(*rows, [2, 5, 8])
    limited = simplex(
        *rows, [2, 5, 2], warm_start=parent.basis, options=SimplexOptions(max_iterations=1)
    )
    assert limited.status is OptimizationStatus.MAX_ITERATIONS
    assert limited.n_iterations == 1 and not limited.feasible
    assert limited.dual_certificate is None
    warm = simplex(
        *rows, [2, 5, 2], warm_start=parent.basis, options=SimplexOptions(history_limit=1)
    )
    assert warm.success and warm.n_iterations == 2
    assert_allclose(warm.point, [2, 2, 2])
    assert warm.objective_value == pytest.approx(6)
    (record,) = warm.history
    assert isinstance(record, SimplexIteration) and record.iteration == 2
    assert record.at_upper is not None and record.at_upper.tolist() == [True, False, True]


def test_final_tableau_keeps_the_supplied_coordinates_after_a_split() -> None:
    """The final rows undo coordinate scaling, shifts and free-variable splits."""
    rows = ([-1, -1], 0.0, [[2, 3]], [7], [[3, 2]], [1], [-np.inf, 2])
    parent = simplex(*rows, [4, 7])
    child = simplex(*rows, [4, 3], warm_start=parent.basis)
    assert_allclose(child.point, [-5 / 3, 3])
    matrix = np.array([[2, 3, 1, 0], [3, 2, 0, 1]])
    for result in (parent, child):
        assert result.success and result.basis is not None and result.tableau is not None
        assert_allclose(
            matrix[:, result.basis.columns] @ result.tableau,
            np.column_stack((matrix, [7, 1])),
            atol=1e-14,
        )
        assert not result.basis.columns.flags.writeable and not result.tableau.flags.writeable


def test_new_cut_adds_a_slack_before_redundant_equality_columns() -> None:
    """Appending a cutting plane must preserve both independent and redundant equalities."""
    cost = ([-2, -1], 0.0)
    constraints = ([[1, 1], [2, 2]], [4, 8], [0, 0], [3, 6])
    parent = simplex(*cost, None, None, *constraints)
    child = simplex(*cost, [[1, 0]], [1], *constraints, warm_start=parent.basis)
    assert child.success and child.phase_one_status is None
    assert_allclose(child.point, [1, 3])
    assert child.basis is not None and child.basis.inequality_count == 1
    assert child.dual_lower_bound == pytest.approx(-5)


def test_blocked_dual_row_requires_a_separating_certificate() -> None:
    """Fixing both variables can leave no direction that restores the equality."""
    rows = ([-2, -1], 0.0, None, None, [[1, 1]], [4])
    parent = simplex(*rows, [0, 0], [3, 6])
    child = simplex(*rows, [3, 3], [3, 3], warm_start=parent.basis)
    assert child.status is OptimizationStatus.INFEASIBLE
    assert child.phase_one_status is None and not child.feasible
    assert child.infeasibility_certificate is not None
    assert child.infeasibility_certificate.contradiction == pytest.approx(2)


def test_warm_basis_rejects_mismatched_variables() -> None:
    """An old bound choice must not silently apply to another problem dimension."""
    parent = simplex([-1], 0.0, None, None, None, None, None, [1])
    with pytest.raises(ValueError, match="warm_start"):
        simplex([-1, 0], 0.0, None, None, None, None, None, [1, 1], warm_start=parent.basis)


@pytest.mark.parametrize("upper", [1e14, np.inf])
def test_small_cost_can_give_a_large_improvement(upper: float) -> None:
    """Releasing a fixed variable can expose an improving direction at any scale."""
    rows = ([1.0, -1e-14], 0.0, None, None, None, None, [0.0, 0.0])
    parent = simplex(*rows, [1.0, 0.0])
    child = simplex(*rows, [1.0, upper], warm_start=parent.basis)
    if np.isfinite(upper):
        assert child.success and child.objective_value == pytest.approx(-1)
    else:
        assert child.status is OptimizationStatus.UNBOUNDED
        assert child.unbounded_ray is not None


def test_cancellation_does_not_create_a_repair_direction() -> None:
    """A zero pivot from cancellation must not displace a valid pivot."""
    rows = (
        [-2, 3, -2, -1],
        0.0,
        [[4, -2, 4, 2], [3, 0, 3, -3], [0, -3, 3, 2], [-4, -3, -4, 0]],
        [-16, -1, -8, 7],
        [[2, 1, 2, 1]],
        [-5],
        [-5, -2, -4, -np.inf],
    )
    parent = simplex(*rows, [1, 4, 3, 3])
    assert parent.basis is not None
    child = simplex(*rows, [1, 4, 3, -2], warm_start=parent.basis)
    assert child.success and child.objective_value == pytest.approx(35 / 3)


def test_zero_basic_costs_clear_old_reduced_costs() -> None:
    """A zero-cost variable entering the basis must clear stale reduced costs."""
    rows = ([-3, 0], 0.0, [[7, 11]], [7], None, None, [0, 0])
    parent = simplex(*rows, [2, 1])
    child = simplex(*rows, [0, 1], warm_start=parent.basis)
    assert child.success and child.objective_value == 0
    assert child.phase_one_status is None and child.n_iterations == 1


def test_changed_cost_rechecks_directional_reduced_costs() -> None:
    """A small reversed cost makes the old upper bound choice dual infeasible."""
    box = (0.0, None, None, None, None, None, [1])
    parent = simplex([-1], *box)
    child = simplex([1e-14], *box, warm_start=parent.basis)
    assert child.success and child.objective_value == 0
    assert_allclose(child.point, [0])
