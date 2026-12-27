# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check normal boundary intersections and dominance among feasible observations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designoptpy.point.methods.normal_boundary_intersection import (
    normal_boundary_intersection_problem,
)
from designoptpy.point.methods.scalarized_pareto_front import (
    ScalarizedParetoFrontOptions,
    scalarized_pareto_front,
)
from designoptpy.point.problem import LinearConstraints, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def test_das_dennis_intersection() -> None:
    """Recover the asymmetric beta=(0.25, 0.75) row of Das and Dennis (1998), Table 1."""

    def objectives(x: FloatArray) -> FloatArray:
        a, b, c, d, e = x.T
        return np.column_stack((np.sum(x**2, axis=1), 3 * a + 2 * b - c / 3 + 0.01 * (d - e) ** 3))

    def equality(x: FloatArray) -> FloatArray:
        a, b, c, d, e = x.T
        return np.asarray(4 * a - 2 * b + 0.8 * c + 0.6 * d + 0.5 * e**2)

    problem = OptimizationProblem.from_bounds(
        objectives,
        np.zeros(5),
        np.full(5, -np.inf),
        np.full(5, np.inf),
        linear_constraints=LinearConstraints(
            5, equality_matrix=np.array([[1, 2, -1, -0.5, 1]]), equality_rhs=np.array([2.0])
        ),
        constraints=NonlinearConstraints(
            inequality=lambda x: np.sum(x**2, axis=1) - 10, equality=equality
        ),
    )
    table = [[0.5551, 2.1306], [10, -4.0111]]
    scalar = normal_boundary_intersection_problem(problem, table, [0.25, 0.75])
    run = scipy_minimize(scalar, options=ScipyMinimizeOptions(scipy_options={"ftol": 1e-10}))
    assert_allclose(objectives(run.point[None, :-1]), [[7.1698, -2.7807]], atol=1e-4)
    assert run.objective_value == pytest.approx(-run.point[-1])


def test_intersection_uses_one_free_coordinate_per_design() -> None:
    """Each translated three-objective line equation uses the same signed t in its row."""
    problem = OptimizationProblem.from_bounds(lambda x: x, [2, 4, 6], [0] * 3, [20] * 3)
    table = [[2, 8, 8], [6, 4, 10], [4, 8, 6]]
    scalar = normal_boundary_intersection_problem(problem, table, [0, 0.5, 0.5])
    # The unshifted line starts at (5, 6, 8) and has direction (-6, -8, -6).
    rows = np.array([[3.5, 4, 6.5, 0.25], [8, 10, 11, -0.5]])
    assert_array_equal(scalar.evaluate_constraints(rows).equality, np.zeros((2, 3)))
    assert_array_equal(scalar.objective(rows), [-0.25, 0.5])
    assert scalar.bounds.lower[-1] == -np.inf and scalar.bounds.upper[-1] == np.inf


def test_invalid_line_data() -> None:
    """An invalid simplex or a missing finite direction cannot define an intersection."""
    problem = OptimizationProblem.from_bounds(lambda x: x, [0, 0], [0, 0], [1, 1])
    for beta in ([0.75, 0.5], [1.5, -0.5], [1], [np.nan, 0]):
        with pytest.raises(ValueError, match="beta"):
            normal_boundary_intersection_problem(problem, [[0, 1], [1, 0]], beta)
    invalid_tables: list[list[list[float]]] = [
        [[0, 1]],
        [[0, 0], [0, 0]],
        [[0, np.inf], [1, 0]],
        [[-1e308, 1], [1e308, 0]],
    ]
    for table in invalid_tables:
        with pytest.raises(ValueError, match="payoff_table"):
            normal_boundary_intersection_problem(problem, table, [0, 1])


def test_dominated_intersection_keeps_its_local_result() -> None:
    """Both endpoints dominate the only feasible intersection on the central line."""
    problem = OptimizationProblem.from_bounds(
        lambda x: np.column_stack((x, 1 - x)) + 3 * x * (1 - x), [0.5], [0], [1]
    )
    front = scalarized_pareto_front(
        problem,
        method="normal-boundary-intersection",
        options=ScalarizedParetoFrontOptions(partitions=2),
    )
    assert front.status == OptimizationStatus.EVALUATIONS_COMPLETED
    assert not front.success and not front.budget_exhausted
    middle = next(
        i for i, row in enumerate(front.subproblems) if np.array_equal(row.parameters, [0.5, 0.5])
    )
    run = front.subproblems[middle]
    assert run.objectives is not None
    assert_allclose(run.objectives, [1.25, 1.25])
    assert_allclose(run.result.point, [0.5, -0.75])
    assert run.dominated_by_archive and middle not in front.archive_indices
    endpoints = front.pareto_objectives[np.argsort(front.pareto_objectives[:, 0])]
    assert_allclose(endpoints, [[0, 1], [1, 0]], atol=1e-8)


def test_coincident_payoffs_stop_before_intersections() -> None:
    """A zero direction leaves t unbounded and prevents a completed grid."""
    problem = OptimizationProblem.from_bounds(lambda x: np.zeros((len(x), 2)), [0.5], [0], [1])
    front = scalarized_pareto_front(problem, method="normal-boundary-intersection")
    assert front.status == OptimizationStatus.NUMERICAL_ERROR
    assert not front.success
    assert [row.method for row in front.subproblems] == ["payoff", "payoff"]
