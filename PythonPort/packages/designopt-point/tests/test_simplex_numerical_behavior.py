"""Check simplex optima, nonunique solutions, infeasibility, and exhausted pivot budgets.

One-variable bounds give analytic endpoints. Duplicate columns determine only the optimal sum.
Contradictory inequalities cannot have a feasible design. A zero pivot budget cannot solve a
nonstationary start. These cases examine results without constraining internal bases or pivot order.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import numpy as np
import pytest

from designopt.point.methods.simplex import SimplexOptions, simplex
from designopt.point.results import OptimizationStatus


@pytest.mark.parametrize("coefficient, endpoint", [(1e-12, 1e12), (1.0, 1.0), (1e12, 1e-12)])
def test_scaled_inequality_returns_the_analytic_endpoint(
    coefficient: float, endpoint: float
) -> None:
    """Minimizing minus x selects x=1/a under a*x<=1 and x>=0, regardless of row scale."""
    result = simplex([-1.0], 0.0, [[coefficient]], [1.0], None, None, [0.0], None)
    assert result.success
    assert result.status is OptimizationStatus.OPTIMAL
    np.testing.assert_allclose(result.point, [endpoint], rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(result.objective_value, -endpoint, rtol=1e-10, atol=0.0)
    assert result.point[0] >= 0.0
    assert coefficient * result.point[0] <= 1.0 + 1e-10


def test_duplicate_columns_return_an_optimal_feasible_sum() -> None:
    """Identical columns give objective minus one for any nonnegative solution whose sum is one."""
    result = simplex([-1.0, -1.0], 0.0, [[1.0, 1.0]], [1.0], None, None, [0.0, 0.0], None)
    assert result.success
    assert result.status is OptimizationStatus.OPTIMAL
    assert np.all(result.point >= -1e-10)
    np.testing.assert_allclose(np.sum(result.point), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(result.objective_value, -1.0, rtol=1e-10, atol=1e-10)


def test_contradictory_bound_and_inequality_report_infeasibility() -> None:
    """The constraints x>=0 and x<=-1 cannot both hold."""
    result = simplex([1.0], 0.0, [[1.0]], [-1.0], None, None, [0.0], None)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success


def test_zero_pivot_budget_reports_an_incomplete_feasible_start() -> None:
    """A zero budget leaves the feasible start unresolved when the objective can improve."""
    result = simplex(
        [-1.0],
        0.0,
        None,
        None,
        None,
        None,
        [0.0],
        [2.0],
        options=SimplexOptions(max_iterations=0),
    )
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert not result.success
    assert result.n_iterations == 0
    assert 0.0 <= result.point[0] <= 2.0
