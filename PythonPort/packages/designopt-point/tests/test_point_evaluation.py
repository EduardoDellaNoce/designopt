"""Check objective evaluation, scalarization, penalty merits, and barrier rejection.

Literal objective and residual values give known scalar merits.
An explicitly marked positive infinity rejects a barrier design. Raw nonfinite output fails.
Stored scalarization settings must not change when callers modify their original arrays.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point.adapters import scipy_minimize
from designopt.point.evaluation import (
    EvaluationOptions,
    ObjectiveEvaluator,
    ScalarizationOptions,
    evaluate_optimization_constraint,
    logarithmic_barrier,
    objective_base_terms,
    scalarize_linear,
)
from designopt.point.problem import (
    Bounds,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designopt.point.workflow_wrappers import nonlinear_constraint_violation


def test_multiobjective_scalarization_and_penalty_record() -> None:
    """Evaluator retains raw objectives while exposing one merit value."""

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.column_stack((points[:, 0], points[:, 0] ** 2)),
        initial_design=np.array([1.0]),
        lower=np.array([-2.0]),
        upper=np.array([2.0]),
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 0.5),
    )
    scalarization = ScalarizationOptions(weights=np.array([2.0, 3.0]))
    evaluator = ObjectiveEvaluator(
        problem,
        EvaluationOptions(
            scalarizer=lambda values: scalarize_linear(values, scalarization),
            penalty_constant=2.0,
        ),
    )
    merits, records = evaluator.evaluate(np.array([[0.0], [1.0]]))
    assert_allclose(merits, np.array([0.0, 5.125]))
    assert_allclose(records[1].base_objectives, np.array([1.0, 1.0]))
    assert records[1].inequality_penalty == pytest.approx(0.25, abs=5e-8)
    assert evaluator.objective_evaluations == 2
    assert evaluator.constraint_evaluations == 2


def test_objective_meta_terms_derive_limit_normalization() -> None:
    """Only limit penalties are normalized using the available finite limit scale."""

    values = np.array([[2.0, 5.0], [4.0, 1.0]])
    options = ScalarizationOptions(
        weights=np.array([2.0, 1.0]),
        nominal=np.array([3.0, 2.0]),
        lower=np.array([1.0, 0.0]),
        upper=np.array([5.0, 4.0]),
    )
    raw, nominal, lower, upper = objective_base_terms(values, options)
    assert_allclose(raw, [[4.0, 5.0], [8.0, 1.0]])
    assert_allclose(nominal, [[2.0, 3.0], [2.0, 1.0]])
    assert_allclose(lower, np.zeros((2, 2)))
    assert_allclose(upper, [[0.0, 0.25], [0.0, 0.0]])
    assert_allclose(
        scalarize_linear(
            values,
            ScalarizationOptions(lower=np.array([1.0, 0.0]), upper=np.array([5.0, 4.0])),
        ),
        [0.25, 0.0],
    )


def test_log_barrier_marks_boundary_and_infeasible_values() -> None:
    """The strict logarithmic barrier is infinite at and beyond zero."""

    result = logarithmic_barrier(np.array([[-2.0, -1.0, 0.0, 1.0]]))
    assert_allclose(result[0, :2], np.array([-np.log(2.0), 0.0]))
    assert np.all(np.isinf(result[0, 2:]))


def test_scalarization_snapshots_caller_weights() -> None:
    """Changing caller storage cannot change an existing scalarization policy."""
    weights = np.array([2.0, 3.0])
    options = ScalarizationOptions(weights=weights)
    weights[:] = 100.0
    np.testing.assert_allclose(scalarize_linear(np.array([[1.0, 2.0]]), options), [8.0], atol=1e-12)


@pytest.mark.parametrize("kwargs", [dict(normalization=[-1.0]), dict(lower=[2.0], upper=[1.0])])
def test_violation_scalarization_rejects_reversed_sign_policy(kwargs: dict[str, Any]) -> None:
    """Reject target or divisor settings that reward a larger positive violation."""
    with pytest.raises(ValueError, match=r"normalization|lower"):
        ScalarizationOptions(**kwargs)


def test_violation_merit_is_monotone_with_positive_weight_and_divisor() -> None:
    """A hand-calculated upper-target excess grows with the violating output."""
    options = ScalarizationOptions(weights=[2.0], upper=[1.0], normalization=[4.0])
    np.testing.assert_allclose(
        scalarize_linear(np.array([[2.0], [3.0]]), options), [0.5, 1.0], atol=1e-12
    )


def test_missing_objective_column_rejects_but_explicit_zero_is_valid() -> None:
    """A missing output differs from a caller's valid constant-zero objective.

    An empty output group means unavailable data. A numeric zero is a valid measured
    objective.
    """
    problem = OptimizationProblem(
        lambda points: np.empty((len(points), 0)), [[0.0]], Bounds([-1.0], [1.0])
    )
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(problem).evaluate([[0.0]])
    zero = OptimizationProblem(lambda points: np.zeros(len(points)), [[0.0]], problem.bounds)
    assert scipy_minimize(zero).success


@pytest.mark.parametrize("dimension", [1, 2])
def test_empty_objective_batch_returns_aligned_values_and_no_records(dimension: int) -> None:
    """Return aligned empty values and no records for either valid design width.

    A vectorized objective can receive an empty batch and return known output columns.
    With no design rows, those columns do not create values or retained records.

    Parameters
    ----------
    dimension : int
        Number of design variables in the controlled problem.
    """

    def empty_objective(points: np.ndarray) -> np.ndarray:
        """Accept only the zero-row batch and expose two known objective columns."""
        assert points.shape == (0, dimension)
        return np.empty((0, 2))

    problem = OptimizationProblem(
        empty_objective,
        np.zeros((1, dimension)),
        Bounds(-np.ones(dimension), np.ones(dimension)),
    )
    values, records = ObjectiveEvaluator(problem).evaluate(np.empty((0, dimension)))
    assert values.shape == (0,)
    assert records == ()


def test_penalty_factor_and_single_column_policy_match_literal_merit() -> None:
    """Penalty divisors and multiplier terms match the documented numeric formula."""

    def scalarizer(values: np.ndarray) -> np.ndarray:
        raise AssertionError("single-column scalarizer should not run")

    problem = OptimizationProblem(
        lambda points: np.full(len(points), 3.0),
        [[0.0]],
        Bounds([-1.0], [1.0]),
        NonlinearConstraints(inequality=lambda points: np.full(len(points), 2.0)),
    )
    controls = EvaluationOptions(
        scalarizer=scalarizer,
        penalty_constant=4.0,
        inequality_lagrange=2.0,
        inequality_merit_weight=3.0,
    )
    values, _ = ObjectiveEvaluator(problem, controls).evaluate([[0.0]])
    np.testing.assert_allclose(values, [14.0], atol=1e-12)


def test_values_only_merits_keep_scalarization_constraint_terms_and_counts() -> None:
    """Two analytic rows retain the configured merit and all observed callback work."""
    observed = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        observed["objective"] += len(points)
        return np.column_stack((points[:, 0], 2 * points[:, 0]))

    def inequality(points: FloatArray) -> FloatArray:
        observed["constraints"] += len(points)
        return points[:, 0] - 1.0

    def equality(points: FloatArray) -> FloatArray:
        observed["constraints"] += len(points)
        return points[:, 0] - 0.5

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0],
        [-3.0],
        [3.0],
        constraints=NonlinearConstraints(inequality=inequality, equality=equality),
    )
    evaluator = ObjectiveEvaluator(
        problem,
        EvaluationOptions(penalty_constant=2.0, inequality_lagrange=0.5, equality_lagrange=-1.0),
    )
    values = evaluator.values([[0.0], [2.0]])
    assert_allclose(values, [0.125, 6.625], atol=1e-12)
    retained, records = evaluator.evaluate([[0.0], [2.0]])
    assert_allclose(retained, [0.125, 6.625], atol=1e-12)
    assert_allclose([record.objective for record in records], [0.125, 6.625], atol=1e-12)
    assert evaluator.objective_evaluations == observed["objective"]
    assert evaluator.constraint_evaluations == observed["constraints"]


@pytest.mark.parametrize("value", [np.nan, -np.inf, 1j])
def test_penalized_values_reject_undefined_arithmetic(value: float | complex) -> None:
    """Explicit rejection values still reject undefined, negative-infinite, and complex results.

    Positive infinity excludes designs from a strict barrier domain.
    The other values cannot rank designs.
    """
    with pytest.raises((TypeError, ValueError), match="penalized objective"):
        PenalizedObjectiveValues(np.array([value]))


@pytest.mark.parametrize("route", ["evaluate", "values", "scalar"])
def test_marked_barrier_rejection_survives_each_evaluator_route(route: str) -> None:
    """A marked positive infinity stays a rejection, while a raw positive infinity is invalid.

    Model outputs must be finite. Only an explicitly marked value excludes a barrier design.
    """
    marked = OptimizationProblem(
        lambda points: PenalizedObjectiveValues(np.where(points[:, 0] < 0.0, np.inf, 2.0)),
        [[0.5]],
        Bounds([-1.0], [1.0]),
    )
    raw = OptimizationProblem(lambda points: np.full(len(points), np.inf), [[0.5]], marked.bounds)

    def merits(problem: OptimizationProblem, rows: list[list[float]]) -> FloatArray:
        """Return one merit per row through the selected evaluator route."""
        evaluator = ObjectiveEvaluator(problem)
        if route == "evaluate":
            values, records = evaluator.evaluate(rows)
            assert all(
                np.isposinf(record.objective) == np.isposinf(value)
                for record, value in zip(records, values, strict=True)
            )
            return values
        if route == "values":
            return evaluator.values(rows)
        return np.array([evaluator.scalar(row) for row in rows])

    values = merits(marked, [[-0.5], [0.5]])
    assert np.isposinf(values[0])
    assert values[1] == pytest.approx(2.0, abs=1e-12)
    with pytest.raises(ValueError, match="objective"):
        merits(raw, [[0.5]])


@pytest.mark.parametrize("name", ["inequality_penalty", "equality_penalty", "inequality_barrier"])
def test_custom_merit_rejects_nan_and_bad_shapes(name: str) -> None:
    """Invalid custom policies fail before poisoning scalar merits or histories.

    A positive penalty constant makes the policies active in a scalar evaluation.
    """
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.0]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(
            inequality=lambda x: -np.ones(len(x)), equality=lambda x: np.zeros(len(x))
        ),
    )
    for policy in (
        lambda residuals: np.full_like(residuals, np.nan),
        lambda residuals: np.zeros((1, 2)),
    ):
        evaluator = ObjectiveEvaluator(
            problem, EvaluationOptions(penalty_constant=1.0, **{name: policy})
        )
        with pytest.raises(ValueError, match=name):
            evaluator.scalar([0.0])


def test_overflowing_squared_penalty_gives_positive_infinite_merit() -> None:
    """The square of the inequality residual 1e200 overflows, so the penalty saturates to +inf."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), 1e200)),
    )
    evaluator = ObjectiveEvaluator(problem, EvaluationOptions(penalty_constant=1.0))
    assert np.isposinf(evaluator.scalar([1.0]))


def test_zero_penalty_constant_skips_penalty_policies_in_scalar_evaluation() -> None:
    """With penalty_constant zero, the merit of x = 1 is the objective 1; no policy runs."""
    calls: list[str] = []

    def penalty(residuals: FloatArray) -> FloatArray:
        calls.append("penalty")
        return np.zeros_like(residuals)

    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), 1e200)),
    )
    options = EvaluationOptions(inequality_penalty=penalty, equality_penalty=penalty)
    assert ObjectiveEvaluator(problem, options).scalar([1.0]) == pytest.approx(1.0, abs=1e-12)
    assert calls == []


@pytest.mark.parametrize("name", ["inequality_merit_weight", "equality_merit_weight"])
def test_negative_merit_weight_is_rejected(name: str) -> None:
    """A negative merit weight would reward violation, so the options reject it."""
    with pytest.raises(ValueError, match="nonnegative"):
        EvaluationOptions(**{name: -3.0})


def test_default_equality_violation_weight_and_explicit_weight_follow_normalized_residuals() -> (
    None
):
    """One normalized equality output group has the same default weight as an inequality."""
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), 2.0), equality=lambda x: np.full(len(x), 3.0)
    )
    assert nonlinear_constraint_violation([[0.0]], constraints)[0] == pytest.approx(11.0, abs=1e-9)
    assert nonlinear_constraint_violation([[0.0]], constraints, equality_penalty_factor=2.0)[
        0
    ] == pytest.approx(20.0, abs=1e-9)


def test_nonlinear_violation_combines_positive_inequalities_and_equality_residuals() -> None:
    """Positive inequality residuals contribute linear violations. Equality residuals contribute
    weighted squares.
    """

    constraints = NonlinearConstraints(
        combined=lambda points: (points[:, [0]] - 1.0, points[:, [1]] - 2.0)
    )
    values = nonlinear_constraint_violation(
        np.array([[3.0, 5.0], [0.0, 2.0]]),
        constraints,
        equality_penalty_factor=10.0,
    )
    assert_allclose(values, np.array([92.0, 0.0]))


def test_constraint_callback_normalizes_residual_channels() -> None:
    """A single callback keeps residual rows and represents the absent equality output group."""

    inequality, equality, single = evaluate_optimization_constraint(
        lambda points, offset: points[:, [0]] - offset,
        np.array([[0.0], [2.0]]),
        1.0,
    )
    assert_allclose(inequality, np.array([[-1.0], [1.0]]))
    assert equality.shape == (2, 0)
    assert single
