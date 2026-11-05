# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check problem bounds, constraint composition, design domains, and result records.

Controlled residual callbacks give known output shapes, tolerances, and feasibility values.
Each constraint source keeps its own tolerance when sources combine.
Result records must own read-only copies of their numerical arrays.

Here, feasible means that the configured optimization constraints are satisfied.
"""

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import LocalOptions, solve
from designoptpy.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
    normalize_constraint_matrix,
)
from designoptpy.point.results import IterationRecord, LineSearchIteration, OptimizationResult


def _two_objectives(points: FloatArray) -> FloatArray:
    """Return the objective columns x**2 and (x - 1)**2 for each design row.

    Parameters
    ----------
    points : FloatArray
        Real design matrix with shape (n_samples, 1).

    Returns
    -------
    FloatArray
        Objective matrix with shape (n_samples, 2), containing x**2 and (x - 1)**2.

    Notes
    -----
    For a real scalar coordinate x, the two columns are x**2 and (1 - x)**2; their minima
    differ.
    """
    return np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1.0) ** 2))


def _weighted_sum(values: FloatArray) -> FloatArray:
    """Weight the first objective column ten times more than the second.

    Parameters
    ----------
    values : FloatArray
        Real objective matrix with shape (n_samples, 2).

    Returns
    -------
    FloatArray
        Weighted objective vector with shape (n_samples,), equal to 10*f1 + f2.

    Notes
    -----
    The two-column scalarization is 10*f1 + f2 and returns one scalar per sample row.
    """
    return 10.0 * values[:, 0] + values[:, 1]


def test_bounds_clip_contains_and_maximum_step() -> None:
    """Bounds operate sample-wise and preserve fixed dimensions.

    Regression: Clipping and maximum-step calculation must not violate fixed coordinates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A fixed coordinate has equal lower and upper bounds; a zero direction there does not
    limit feasible motion elsewhere.
    """

    bounds = Bounds(lower=np.array([-1.0, 2.0]), upper=np.array([3.0, 2.0]))
    clipped = bounds.clip(np.array([[5.0, 0.0], [1.0, 2.0]]))
    assert_allclose(clipped, np.array([[3.0, 2.0], [1.0, 2.0]]))
    assert bounds.contains(clipped).tolist() == [True, True]
    step = bounds.maximum_step(np.array([1.0, 2.0]), np.array([2.0, 0.0]))
    assert_allclose(step, np.array([1.0]))


def test_constraint_callbacks_are_normalized_sample_major() -> None:
    """Scalar and vector callbacks become explicit residual matrices.

    Regression: Constraint normalization must not misalign rows or confuse maximum and total
    violations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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
    """Mismatched residual batches are rejected at the data boundary.

    Regression: Residual records must reject unequal sample counts between callbacks.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Inequality and equality rows describe the same submitted designs and therefore require
    identical row counts.
    """

    with pytest.raises(ValueError):
        ConstraintValues(np.zeros((2, 1)), np.zeros((3, 1)))


def test_linear_constraints_are_combined_with_nonlinear_constraints() -> None:
    """The common evaluator sees both coefficient and callback residuals.

    Regression: Combining constraint sources must not drop linear rows or nonlinear equalities.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The problem keeps each source in its own field, exactly as supplied.

    The linear residual is x + y - 1; the nonlinear residual is x - y.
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


@pytest.mark.parametrize("callback_kind", ["inequality", "equality", "combined"])
@pytest.mark.parametrize("shape", [(0, 2), (3, 0), (1, 0, 2)])
def test_empty_constraint_shapes_cannot_remove_requested_rows(
    callback_kind: str, shape: tuple[int, ...]
) -> None:
    """Malformed empty matrices returned by the supplied function reject on either residual
    output group.

    Regression: Malformed empty constraint arrays must not erase requested sample rows.

    Parameters
    ----------
    callback_kind : str
        Constraint callback type: inequality, equality, or combined.
        Cases: ``'inequality'``, ``'equality'``, ``'combined'``.
    shape : tuple[int, ...]
        Intentionally malformed empty output shape returned for a nonempty request.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Zero columns can mean no constraints; zero or extra dimensions cannot replace a
    requested nonempty sample axis.
    """

    def callback(points: FloatArray) -> FloatArray:
        """Return the malformed controlled output-group shape.

        Parameters
        ----------
        points : FloatArray
            Requested design matrix with shape (2, 1); its values are ignored.

        Returns
        -------
        FloatArray
            Numerical result ``np.empty(shape)``.

        Notes
        -----
        The captured shape deliberately disagrees with a two-row request. Its empty size must
        not erase the requested sample axis.
        """
        return np.empty(shape)

    constraints = (
        NonlinearConstraints(combined=lambda points: (callback(points), []))
        if callback_kind == "combined"
        else NonlinearConstraints(**{callback_kind: callback})
    )
    with pytest.raises(ValueError, match=r"inequality|equality"):
        constraints.evaluate([[0.0], [1.0]])


def test_empty_constraint_batches_preserve_schema_and_absent_channels() -> None:
    """An explicit zero-row matrix keeps width; absent output groups remain aligned.

    Regression: An empty sample batch must preserve known constraint widths and absent-residual
    row
    alignment.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A valid zero-row matrix still declares its column count; absent residuals have zero
    columns.
    """
    constraints = NonlinearConstraints(combined=lambda points: (np.empty((0, 2)), None))
    values = constraints.evaluate(np.empty((0, 1)))
    assert values.inequality.shape == (0, 2)
    assert values.equality.shape == (0, 0)
    assert normalize_constraint_matrix([], 2).shape == (2, 0)
    assert normalize_constraint_matrix(np.empty((2, 0)), 2).shape == (2, 0)


@pytest.mark.parametrize("linear_tolerance,nonlinear_tolerance", [(1e-8, 1.0), (1.0, 1e-8)])
@pytest.mark.parametrize("callback_kind", ["inequality", "equality"])
def test_composed_sources_keep_their_feasibility_tolerance(
    linear_tolerance: float, nonlinear_tolerance: float, callback_kind: str
) -> None:
    """Adding a satisfied loose source cannot relax a tighter residual source.

    Regression: A loose constraint source must not relax another source's tighter feasibility
    tolerance.

    Parameters
    ----------
    linear_tolerance : float
        Feasibility tolerance assigned only to the linear constraint source. Cases:
        ``1e-08``, ``1.0``.
    nonlinear_tolerance : float
        Feasibility tolerance assigned only to the nonlinear constraint source. Cases:
        ``1.0``, ``1e-08``.
    callback_kind : str
        Constraint callback type: inequality, equality, or combined.
        Cases: ``'inequality'``, ``'equality'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each source retains its own tolerance before combined feasibility is calculated.
    """
    tight_linear = linear_tolerance < nonlinear_tolerance
    linear_residual = 1e-4 if tight_linear else 0.0
    nonlinear_residual = 0.0 if tight_linear else 1e-4
    linear = LinearConstraints(
        1,
        **{f"{callback_kind}_matrix": [[0.0]], f"{callback_kind}_rhs": [-linear_residual]},
        tolerance=linear_tolerance,
    )
    nonlinear = NonlinearConstraints(
        **{callback_kind: lambda points: np.full((len(points), 1), nonlinear_residual)},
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
    """Projection selects feasible integers while preserving real coordinates.

    Regression: Integer projection must not round outside fractional bound endpoints.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Only integers between ceil(lower) and floor(upper) are feasible; continuous coordinates
    retain their values.
    """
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
    """An in-box fractional integer coordinate is rejected without changing its value.

    Regression: Domain checks must not silently repair fractional integer coordinates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Qualification reports whether supplied points satisfy bounds and integrality, without
    changing the points.
    """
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

    Regression: Pickle restoration must not lose the scalarized merit policy or optimum.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The merit 10 * x**2 + (x - 1)**2 has its minimum 10/11 at x = 1/11. The result stores
    the evaluation policy, not a local function, so the restored result rebuilds the same
    merit.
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
    """Independent records compare array shape/content without ambiguous truth values.

    Regression: Array-backed record equality must not raise ambiguous-array truth errors.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Record equality compares numerical shape and values rather than asking an array for one
    truth value.
    """
    assert Bounds([0.0, 1.0], [2.0, 3.0]) == Bounds(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
    assert Bounds([0.0, 1.0], [2.0, 3.0]) != Bounds([0.0, 1.0], [2.0, 4.0])


def test_iteration_record_copies_and_freezes_array_payloads() -> None:
    """The record copies caller data and exposes read-only arrays.

    Regression: Caller writes must not alter iteration snapshots or make them writable.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Copying removes shared storage; read-only flags prevent direct writes through the stored
    record.
    """

    source = np.array([1.0, 2.0])
    record = IterationRecord(iteration=1, point=source, objective_value=3.0)

    source[0] = 99.0
    np.testing.assert_allclose(record.point, [1.0, 2.0], rtol=0.0, atol=1e-12)
    assert not record.point.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.point[0] = 4.0


def test_line_search_trace_point_is_read_only() -> None:
    """Nested line-search traces expose read-only copies of recorded points.

    Regression: Nested line-search points must reject writes to saved evidence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A trace point is a snapshot, so later writes must not revise the recorded search.
    """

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
