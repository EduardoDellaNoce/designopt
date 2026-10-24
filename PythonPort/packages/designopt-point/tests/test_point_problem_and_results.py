"""Check problem bounds, constraint composition, design domains, and result records.

Controlled residual callbacks give known output shapes, tolerances, and feasibility values.
Each constraint source keeps its own tolerance when sources combine.
Result records must own read-only copies of their numerical arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point import LocalOptions, solve
from designopt.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    normalize_constraint_matrix,
)
from designopt.point.results import IterationRecord, LineSearchIteration, OptimizationResult


def _two_objectives(points: FloatArray) -> FloatArray:
    """Return the objective columns x**2 and (x - 1)**2 for each design row."""
    return np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1.0) ** 2))


def _weighted_sum(values: FloatArray) -> FloatArray:
    """Weight the first objective column ten times more than the second."""
    return 10.0 * values[:, 0] + values[:, 1]


def test_bounds_clip_contains_and_maximum_step() -> None:
    """Bounds operate sample-wise and preserve fixed dimensions."""

    bounds = Bounds(lower=np.array([-1.0, 2.0]), upper=np.array([3.0, 2.0]))
    clipped = bounds.clip(np.array([[5.0, 0.0], [1.0, 2.0]]))
    assert_allclose(clipped, np.array([[3.0, 2.0], [1.0, 2.0]]))
    assert bounds.contains(clipped).tolist() == [True, True]
    step = bounds.maximum_step(np.array([1.0, 2.0]), np.array([2.0, 0.0]))
    assert_allclose(step, np.array([1.0]))


def test_constraint_callbacks_are_normalized_sample_major() -> None:
    """Scalar and vector callbacks become explicit residual matrices.

    The second row has inequality excess 1 and equality magnitudes 2 and 0. Its largest
    violation is 2; its summed overall violation is 1 + 2 + 0 = 3.
    """

    constraints = NonlinearConstraints(
        inequality=lambda points: points[:, 0] - 1.0,
        equality=lambda points: np.column_stack((points[:, 1], points[:, 0] + points[:, 1])),
    )
    values = constraints.evaluate(np.array([[0.0, 0.0], [2.0, -2.0]]))
    assert values.inequality.shape == (2, 1)
    assert values.equality.shape == (2, 2)
    assert values.feasible().tolist() == [True, False]
    assert_allclose(values.violation(), np.array([0.0, 2.0]))
    assert_allclose(values.total_violation(), np.array([0.0, 3.0]))


def test_constraint_values_validate_shared_sample_count() -> None:
    """Mismatched residual batches are rejected at the data boundary."""

    with pytest.raises(ValueError):
        ConstraintValues(np.zeros((2, 1)), np.zeros((3, 1)))


def test_linear_constraints_are_combined_with_nonlinear_constraints() -> None:
    """The common evaluator sees both coefficient and callback residuals.

    The problem keeps each source in its own field, exactly as supplied.
    """

    linear = LinearConstraints(
        dimension=2,
        inequality_matrix=np.array([[1.0, 1.0]]),
        inequality_rhs=np.array([1.0]),
    )
    nonlinear = NonlinearConstraints(equality=lambda points: points[:, [0]] - points[:, [1]])
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.array([0.25, 0.25]),
        np.zeros(2),
        np.ones(2),
        constraints=nonlinear,
        linear_constraints=linear,
    )
    assert problem.constraints is nonlinear
    assert problem.linear_constraints is linear
    _, records = ObjectiveEvaluator(problem).evaluate(np.array([[0.75, 0.25]]))
    assert records[0].constraints is not None
    assert_allclose(records[0].constraints.inequality, np.array([[0.0]]))
    assert_allclose(records[0].constraints.equality, np.array([[0.5]]))


@pytest.mark.parametrize("channel", ["inequality", "equality", "combined"])
@pytest.mark.parametrize("shape", [(0, 2), (3, 0), (1, 0, 2)])
def test_empty_constraint_shapes_cannot_remove_requested_rows(
    channel: str, shape: tuple[int, ...]
) -> None:
    """Malformed empty matrices returned by the supplied function reject on either residual output
    group.
    """

    def callback(points: np.ndarray) -> np.ndarray:
        """Return the malformed controlled output-group shape."""
        return np.empty(shape)

    constraints = (
        NonlinearConstraints(combined=lambda points: (callback(points), []))
        if channel == "combined"
        else NonlinearConstraints(**{channel: callback})
    )
    with pytest.raises(ValueError, match=r"inequality|equality"):
        constraints.evaluate([[0.0], [1.0]])


def test_empty_constraint_batches_preserve_schema_and_absent_channels() -> None:
    """An explicit zero-row matrix keeps width; absent output groups remain aligned."""
    constraints = NonlinearConstraints(combined=lambda points: (np.empty((0, 2)), None))
    values = constraints.evaluate(np.empty((0, 1)))
    assert values.inequality.shape == (0, 2)
    assert values.equality.shape == (0, 0)
    assert normalize_constraint_matrix([], 2).shape == (2, 0)
    assert normalize_constraint_matrix(np.empty((2, 0)), 2).shape == (2, 0)


@pytest.mark.parametrize("linear_tolerance,nonlinear_tolerance", [(1e-8, 1.0), (1.0, 1e-8)])
@pytest.mark.parametrize("channel", ["inequality", "equality"])
def test_composed_sources_keep_their_feasibility_tolerance(
    linear_tolerance: float, nonlinear_tolerance: float, channel: str
) -> None:
    """Adding a satisfied loose source cannot relax a tighter residual source.

    Each source retains its own tolerance before combined feasibility is calculated.
    """
    tight_linear = linear_tolerance < nonlinear_tolerance
    linear_residual = 1e-4 if tight_linear else 0.0
    nonlinear_residual = 0.0 if tight_linear else 1e-4
    linear = LinearConstraints(
        1,
        **{f"{channel}_matrix": [[0.0]], f"{channel}_rhs": [-linear_residual]},
        tolerance=linear_tolerance,
    )
    nonlinear = NonlinearConstraints(
        **{channel: lambda points: np.full((len(points), 1), nonlinear_residual)},
        tolerance=nonlinear_tolerance,
    )
    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2, [[0.0]], Bounds([-1.0], [1.0]), nonlinear, linear
    )
    assert not problem.evaluate_constraints([[0.0]]).feasible()[0]
    assert problem.evaluate_constraints([[0.0]]).violation(None)[0] == pytest.approx(9.999e-5)
    result = scipy_minimize(problem, options=ScipyMinimizeOptions(scipy_options={"maxiter": 2}))
    assert not result.success
    assert result.feasible is False


def test_integer_projection_respects_fractional_endpoints() -> None:
    """Projection selects feasible integers while preserving real coordinates."""
    problem = OptimizationProblem(
        lambda x: x[:, 0],
        [[0.2, -1.8, 0.5]],
        Bounds([0.2, -1.8, 0.0], [1.8, -0.2, 1.0]),
        integer_variables=np.array([0, 1]),
    )
    np.testing.assert_allclose(
        problem.project([[0.2, -0.2, 0.3], [1.8, -1.8, 0.7]]),
        [[1.0, -1.0, 0.3], [1.0, -1.0, 0.7]],
        atol=1e-12,
    )


def test_domain_qualification_checks_integers_without_repairing_points() -> None:
    """An in-box fractional integer coordinate is rejected without changing its value."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        [[0.0, 0.0]],
        [0.0, 0.0],
        [2.0, 1.0],
        integer_variables=[0],
    )
    samples = np.array([[1.0, 0.5], [0.5, 0.5], [3.0, 0.5]])
    assert problem.domain_contains(samples).tolist() == [True, False, False]
    assert samples[1, 0] == pytest.approx(0.5, abs=1e-12)
    assert problem.domain_contains(np.empty((0, 2))).shape == (0,)


def test_pickled_solve_result_keeps_its_merit() -> None:
    """A result whose callbacks are module-level functions survives pickle with its merit.

    The merit 10 * x**2 + (x - 1)**2 has its minimum 10/11 at x = 1/11. The result stores the
    evaluation policy, not a local function, so the restored result rebuilds the same merit.
    """
    problem = OptimizationProblem(_two_objectives, [[0.8]], Bounds([-2.0], [2.0]))
    evaluation = EvaluationOptions(scalarizer=_weighted_sum)
    result = solve(problem, "quasi-newton", options=LocalOptions(evaluation=evaluation))
    restored = pickle.loads(pickle.dumps(result))
    assert isinstance(restored, OptimizationResult)
    grid = np.linspace(-1.0, 1.0, 5).reshape(-1, 1)
    np.testing.assert_array_equal(restored.merit_function(grid), result.merit_function(grid))
    assert restored.merit_function(restored.point)[0] == pytest.approx(
        restored.objective_value, abs=1e-15
    )
    assert restored.objective_value == pytest.approx(10.0 / 11.0, abs=1e-8)


def test_array_records_have_exact_value_equality() -> None:
    """Independent records compare array shape/content without ambiguous truth values."""
    assert Bounds([0.0, 1.0], [2.0, 3.0]) == Bounds(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
    assert Bounds([0.0, 1.0], [2.0, 3.0]) != Bounds([0.0, 1.0], [2.0, 4.0])


def test_iteration_record_copies_and_freezes_array_payloads() -> None:
    """The record copies caller data and exposes read-only arrays."""

    source = np.array([1.0, 2.0])
    record = IterationRecord(iteration=1, point=source, objective_value=3.0)

    source[0] = 99.0
    np.testing.assert_allclose(record.point, [1.0, 2.0], rtol=0.0, atol=1e-12)
    assert not record.point.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.point[0] = 4.0


def test_line_search_trace_point_is_read_only() -> None:
    """Nested line-search traces expose read-only copies of recorded points."""

    record = LineSearchIteration(
        iteration=1,
        search_type="sectioning",
        step_size=0.5,
        point=np.array([0.5]),
        objective=0.25,
        working_interval=(0.0, 1.0),
    )

    assert not record.point.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.point[:] = 0.0
