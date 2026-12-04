# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check objective evaluation, scalarization, penalty merits, and barrier rejection."""

from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import scipy_minimize
from designoptpy.point.evaluation import (
    EvaluationOptions,
    ObjectiveEvaluator,
    ScalarizationOptions,
    evaluate_optimization_constraint,
    logarithmic_barrier,
    objective_base_terms,
    scalarize_linear,
)
from designoptpy.point.problem import (
    Bounds,
    NonlinearConstraints,
    OptimizationProblem,
    PenalizedObjectiveValues,
)
from designoptpy.point.workflow_wrappers import nonlinear_constraint_violation


def test_multiobjective_scalarization_and_penalty_record() -> None:
    """Scalarization and penalties keep raw objectives and count every evaluated row."""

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
    # At x = 1: weighted objectives 2*1 + 3*1 = 5, plus squared excess 0.25 / 2 = 0.125.
    assert_allclose(merits, np.array([0.0, 5.125]))
    assert_allclose(records[1].base_objectives, np.array([1.0, 1.0]))
    assert records[1].inequality_penalty == pytest.approx(0.25, abs=5e-8)
    assert evaluator.objective_evaluations == 2
    assert evaluator.constraint_evaluations == 2


def test_objective_meta_terms_derive_limit_normalization() -> None:
    """Limit normalization rescales only limit penalties, not raw or nominal terms."""

    values = np.array([[2.0, 5.0], [4.0, 1.0]])
    options = ScalarizationOptions(
        weights=np.array([2.0, 1.0]),
        nominal=np.array([3.0, 2.0]),
        lower=np.array([1.0, 0.0]),
        upper=np.array([5.0, 4.0]),
    )
    terms = objective_base_terms(values, options)
    # Column 1 upper excess (5 - 4) / width 4 = 0.25; raw and nominal terms keep units.
    assert_allclose(terms.raw, [[4.0, 5.0], [8.0, 1.0]])
    assert_allclose(terms.nominal, [[2.0, 3.0], [2.0, 1.0]])
    assert_allclose(terms.lower, np.zeros((2, 2)))
    assert_allclose(terms.upper, [[0.0, 0.25], [0.0, 0.0]])
    assert_allclose(
        scalarize_linear(
            values,
            ScalarizationOptions(lower=np.array([1.0, 0.0]), upper=np.array([5.0, 4.0])),
        ),
        [0.25, 0.0],
    )


def test_objective_base_terms_mark_the_defined_targets() -> None:
    """Base-term masks follow declared targets, and a zero weight gives an exact zero term."""
    # Case 1 of reference vector G109-objective-base-terms.json. Column 0 divides by the
    # width 5 - 1 = 4 (lower violation 0.5 / 4). Column 1 divides by abs(1) (upper
    # violation 2 * 1 / 1). Column 2 declares the lower limit -inf: zero violation, mask True.
    options = ScalarizationOptions(
        weights=np.array([1.0, 2.0, 0.5]),
        nominal=np.array([2.0, np.nan, np.nan]),
        lower=np.array([1.0, np.nan, -np.inf]),
        upper=np.array([5.0, 1.0, np.nan]),
    )
    values = np.array([[3.0, -1.0, 10.0], [0.5, 2.0, 4.0]])
    terms = objective_base_terms(values, options)
    nan = np.nan
    assert_allclose(terms.raw, [[3.0, -2.0, 5.0], [0.5, 4.0, 2.0]], rtol=1e-15)
    assert_allclose(terms.nominal, [[1.0, nan, nan], [1.5, nan, nan]], rtol=1e-15)
    assert_allclose(terms.lower, [[0.0, nan, 0.0], [0.125, nan, 0.0]], rtol=1e-15)
    assert_allclose(terms.upper, [[0.0, 0.0, nan], [0.0, 2.0, nan]], rtol=1e-15)
    np.testing.assert_array_equal(terms.has_nominal, [True, False, False])
    np.testing.assert_array_equal(terms.has_lower, [True, False, True])
    np.testing.assert_array_equal(terms.has_upper, [True, True, False])
    assert_allclose(scalarize_linear(values, options), [0.0, 2.125], rtol=1e-15)

    # Case 2: the nominal deviation 1e308 - (-1e308) overflows, but weight zero defines
    # the exact zero term with no overflow or invalid-value warning.
    with np.errstate(over="raise", invalid="raise"):
        overflow = objective_base_terms(
            np.array([[1e308]]),
            ScalarizationOptions(weights=np.array([0.0]), nominal=np.array([-1e308])),
        )
        selected = scalarize_linear(
            np.array([[1e308]]),
            ScalarizationOptions(weights=np.array([0.0]), nominal=np.array([-1e308])),
        )
    assert overflow.nominal[0, 0] == 0.0
    assert overflow.raw[0, 0] == 0.0
    assert np.isnan(overflow.lower[0, 0]) and np.isnan(overflow.upper[0, 0])
    np.testing.assert_array_equal(overflow.has_nominal, [True])
    np.testing.assert_array_equal(overflow.has_lower, [False])
    np.testing.assert_array_equal(overflow.has_upper, [False])
    assert selected[0] == 0.0


def test_log_barrier_marks_boundary_and_infeasible_values() -> None:
    """The strict logarithmic barrier -log(-c) is infinite at and beyond c = 0."""

    result = logarithmic_barrier(np.array([[-2.0, -1.0, 0.0, 1.0]]))
    assert_allclose(result[0, :2], np.array([-np.log(2.0), 0.0]))
    assert np.all(np.isinf(result[0, 2:]))


def test_scalarization_snapshots_caller_weights() -> None:
    """Scalarization options copy caller weights, so later caller mutation has no effect."""
    weights = np.array([2.0, 3.0])
    options = ScalarizationOptions(weights=weights)
    weights[:] = 100.0
    # Copied weights give 2*1 + 3*2 = 8 after the caller mutation.
    np.testing.assert_allclose(scalarize_linear(np.array([[1.0, 2.0]]), options), [8.0], atol=1e-12)


@pytest.mark.parametrize("kwargs", [dict(normalization=[-1.0]), dict(lower=[2.0], upper=[1.0])])
def test_violation_scalarization_rejects_reversed_sign_policy(
    kwargs: dict[str, list[float]],
) -> None:
    """Scalarization rejects a negative divisor or a lower target above the upper target."""
    # Either policy would reward a larger positive violation.
    with pytest.raises(ValueError, match=r"normalization|lower"):
        ScalarizationOptions(**kwargs)


def test_violation_merit_is_monotone_with_positive_weight_and_divisor() -> None:
    """A positive weight and divisor make the upper-target violation grow with the output."""
    options = ScalarizationOptions(weights=[2.0], upper=[1.0], normalization=[4.0])
    # Upper excess 2 * (f - 1) / 4 gives 0.5 and 1 for f = 2 and 3.
    np.testing.assert_allclose(
        scalarize_linear(np.array([[2.0], [3.0]]), options), [0.5, 1.0], atol=1e-12
    )


def test_missing_objective_column_rejects_but_explicit_zero_is_valid() -> None:
    """A missing objective column is rejected, but a constant-zero objective is valid."""
    # An empty output group means unavailable data; a numeric zero is a measured value.
    problem = OptimizationProblem(
        lambda points: np.empty((len(points), 0)), [[0.0]], Bounds([-1.0], [1.0])
    )
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(problem).evaluate([[0.0]])
    zero = OptimizationProblem(lambda points: np.zeros(len(points)), [[0.0]], problem.bounds)
    assert scipy_minimize(zero).success


@pytest.mark.parametrize("dimension", [1, 2])
def test_empty_objective_batch_returns_aligned_values_and_no_records(dimension: int) -> None:
    """An empty objective batch returns aligned empty values and no records."""

    def empty_objective(points: FloatArray) -> FloatArray:
        """Accept only a zero-row batch and return two objective columns with no rows."""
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
    """Penalty divisors and multiplier terms match the literal merit formula."""

    def scalarizer(values: FloatArray) -> NoReturn:
        """Fail if called, because one objective column needs no scalarization."""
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
    # Merit 3 + 2**2/4 + 2*2 + 3*2 = 14; one objective column bypasses the scalarizer.
    values, _ = ObjectiveEvaluator(problem, controls).evaluate([[0.0]])
    np.testing.assert_allclose(values, [14.0], atol=1e-12)


def test_values_only_merits_keep_scalarization_constraint_terms_and_counts() -> None:
    """Values-only and record evaluation give the same merits and complete work counts."""
    observed = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and return the columns x and 2*x."""
        observed["objective"] += len(points)
        return np.column_stack((points[:, 0], 2 * points[:, 0]))

    def inequality(points: FloatArray) -> FloatArray:
        """Count constraint rows and return the inequality residual x - 1."""
        observed["constraints"] += len(points)
        return points[:, 0] - 1.0

    def equality(points: FloatArray) -> FloatArray:
        """Count constraint rows and return the equality residual x - 0.5."""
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
    """PenalizedObjectiveValues rejects NaN, negative infinity, and complex values."""
    # Only +inf has a meaning: it excludes a design from a strict barrier domain.
    with pytest.raises((TypeError, ValueError), match="penalized objective"):
        PenalizedObjectiveValues(np.array([value]))


@pytest.mark.parametrize("route", ["evaluate", "values", "scalar"])
def test_marked_barrier_rejection_survives_each_evaluator_route(route: str) -> None:
    """Each evaluator route keeps a marked +inf as rejection and rejects a raw +inf output."""
    marked = OptimizationProblem(
        lambda points: PenalizedObjectiveValues(np.where(points[:, 0] < 0.0, np.inf, 2.0)),
        [[0.5]],
        Bounds([-1.0], [1.0]),
    )
    raw = OptimizationProblem(lambda points: np.full(len(points), np.inf), [[0.5]], marked.bounds)

    def merits(problem: OptimizationProblem, rows: list[list[float]]) -> FloatArray:
        """Return one merit per row through the evaluator route of the test case."""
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
    """Custom merit policies reject NaN values and residual shape changes."""
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[0.0]],
        Bounds([0.0], [1.0]),
        NonlinearConstraints(
            inequality=lambda x: -np.ones(len(x)), equality=lambda x: np.zeros(len(x))
        ),
    )
    # A positive penalty constant makes each policy active in scalar evaluation.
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
    """A squared penalty that overflows gives a positive-infinite merit."""
    # The square of the residual 1e200 exceeds the float64 range.
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), 1e200)),
    )
    evaluator = ObjectiveEvaluator(problem, EvaluationOptions(penalty_constant=1.0))
    assert np.isposinf(evaluator.scalar([1.0]))


def test_zero_penalty_constant_skips_penalty_policies_in_scalar_evaluation() -> None:
    """A zero penalty constant skips penalty policies, so the merit is only the objective."""
    calls: list[str] = []

    def penalty(residuals: FloatArray) -> FloatArray:
        """Record an unexpected penalty-policy call and return zero terms."""
        calls.append("penalty")
        return np.zeros_like(residuals)

    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), 1e200)),
    )
    options = EvaluationOptions(inequality_penalty=penalty, equality_penalty=penalty)
    # The merit at x = 1 is x**2 = 1, and the injected policy never runs.
    assert ObjectiveEvaluator(problem, options).scalar([1.0]) == pytest.approx(1.0, abs=1e-12)
    assert calls == []


def test_deferred_records_match_evaluate_and_keep_policy_errors_immediate() -> None:
    """Deferred records match evaluate records, and policy errors are not deferred."""
    # The objective reuses one output buffer, so a borrowing record would change later.
    buffer = np.zeros(2)

    def objective(points: FloatArray) -> FloatArray:
        """Write x**2 into the shared buffer and return a view of it."""
        buffer[: len(points)] = points[:, 0] ** 2
        return buffer[: len(points)]

    problem = OptimizationProblem(
        objective,
        [[1.0]],
        Bounds([0.0], [3.0]),
        NonlinearConstraints(inequality=lambda x: x[:, :1]),
    )
    evaluator = ObjectiveEvaluator(problem)
    _, expected = evaluator.evaluate([[1.0]])
    values, record = evaluator.evaluate_deferred([[1.0]])
    evaluator.evaluate_deferred([[2.0]])
    assert values.tolist() == [1.0]
    assert record(0) == expected[0]
    assert record(0).inequality_penalty == 1.0
    # Only the record object is deferred, so a policy shape error raises at once.
    wrong_shape = EvaluationOptions(inequality_penalty=lambda residuals: np.zeros(3))
    with pytest.raises(ValueError, match="inequality_penalty"):
        ObjectiveEvaluator(problem, wrong_shape).evaluate_deferred([[1.0]])


def _table_problem(
    objectives: list[list[float]],
    inequality: list[list[float]],
    equality: list[list[float]] | None,
) -> OptimizationProblem:
    """Return a one-variable problem whose design x = i gives row i of fixed tables."""
    tables = [np.asarray(table, dtype=np.float64) for table in (objectives, inequality)]
    equality_table = None if equality is None else np.asarray(equality, dtype=np.float64)

    def rows(table: FloatArray, points: FloatArray) -> FloatArray:
        """Select the table rows indexed by the design values."""
        return table[points[:, 0].astype(np.int64)]

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray | None]:
        """Return the inequality and equality rows of the design indices."""
        return rows(tables[1], points), (
            None if equality_table is None else rows(equality_table, points)
        )

    return OptimizationProblem(
        lambda points: rows(tables[0], points),
        [[0.0]],
        Bounds([0.0], [float(len(objectives) - 1)]),
        NonlinearConstraints(combined=combined),
    )


@pytest.mark.parametrize(
    ("case", "options", "merit", "terms"),
    [
        (
            "case 1",
            EvaluationOptions(
                penalty_constant=0.5,
                inequality_lagrange=np.array([0.1, 0.2]),
                equality_lagrange=np.array([-0.3]),
                inequality_merit_weight=1.0,
                equality_merit_weight=0.5,
            ),
            12.25,
            ([0.25, 0.0], [4.0], [0.0, 0.0]),
        ),
        (
            "case 3",
            EvaluationOptions(penalty_constant=2.0, inequality_barrier=logarithmic_barrier),
            1.0 + 2.0 * np.log(2.0),
            ([0.0, 0.0], [], [np.log(2.0), -0.0]),
        ),
        ("case 4", EvaluationOptions(), 1.0, ([0.25], [], [0.0])),
    ],
)
def test_evaluation_records_keep_per_constraint_policy_terms(
    case: str,
    options: EvaluationOptions,
    merit: float,
    terms: tuple[list[float], list[float], list[float]],
) -> None:
    """Records keep each unscaled penalty and barrier term per residual, with their sums."""
    # Cases of reference vector G116-objective-decomposition.json.
    # Case 1: r = 0.5 gives 3 - 0.15 - 0.6 + 0.5 + 1 + 4.25 / 0.5 = 12.25.
    # Case 3: barrier terms -log(0.5) = log 2 and -log(1) = -0 give 1 + 2 log 2.
    # Case 4: r = 0 gives merit 1, but the record still holds the default penalty 0.5**2.
    tables = {
        "case 1": ([[3.0]], [[0.5, -1.0]], [[2.0]]),
        "case 3": ([[1.0]], [[-0.5, -1.0]], None),
        "case 4": ([[1.0]], [[0.5]], None),
    }
    evaluator = ObjectiveEvaluator(_table_problem(*tables[case]), options)
    values, records = evaluator.evaluate([[0.0]])
    batch = evaluator.evaluate_batch([[0.0]])
    expected_inequality, expected_equality, expected_barrier = terms
    for record in (records[0], batch.record(0)):
        assert record.objective == pytest.approx(merit, rel=1e-14)
        assert_allclose(
            record.inequality_penalty_terms, expected_inequality, rtol=1e-14, atol=1e-15
        )
        assert_allclose(record.equality_penalty_terms, expected_equality, rtol=1e-14, atol=1e-15)
        assert_allclose(record.barrier_terms, expected_barrier, rtol=1e-14, atol=1e-15)
        assert record.inequality_penalty == pytest.approx(sum(expected_inequality), abs=1e-15)
        assert record.equality_penalty == pytest.approx(sum(expected_equality), abs=1e-15)
        assert record.barrier == pytest.approx(sum(expected_barrier), abs=1e-15)
    assert values[0] == batch.objective[0]


def test_evaluation_batch_keeps_sample_rows_in_matrices() -> None:
    """Batch records stack the per-design records, and a zero-row batch keeps its widths."""
    # Row 0 is case 1 of the reference vector. Row 1 gives the merit
    # 1 + 0.125 + 0.75 + 0.5625 / 0.5 = 3.
    problem = _table_problem([[3.0], [1.0]], [[0.5, -1.0], [-0.25, 0.75]], [[2.0], [0.0]])
    options = EvaluationOptions(
        penalty_constant=0.5,
        inequality_lagrange=np.array([0.1, 0.2]),
        equality_lagrange=np.array([-0.3]),
        inequality_merit_weight=1.0,
        equality_merit_weight=0.5,
    )
    points = np.array([[0.0], [1.0]])
    _, records = ObjectiveEvaluator(problem, options).evaluate(points)
    evaluator = ObjectiveEvaluator(problem, options)
    batch = evaluator.evaluate_batch(points)
    assert evaluator.objective_evaluations == 2
    assert evaluator.constraint_evaluations == 2
    assert_allclose(batch.objective, [12.25, 3.0], rtol=1e-14)
    assert_allclose(batch.inequality_penalty_terms, [[0.25, 0.0], [0.0, 0.5625]], rtol=1e-14)
    assert_allclose(batch.equality_penalty_terms, [[4.0], [0.0]], rtol=1e-14)
    for index, record in enumerate(records):
        assert batch.record(index) == record
    # A zero-row request returns zero-row tables, so the arrays keep the callback widths.
    empty = evaluator.evaluate_batch(np.empty((0, 1)))
    assert empty.points.shape == (0, 1)
    assert empty.base_objectives.shape == (0, 1)
    assert empty.objective.shape == (0,)
    assert empty.inequality_penalty_terms.shape == (0, 2)
    assert empty.barrier_terms.shape == (0, 2)
    assert empty.equality_penalty_terms.shape == (0, 1)
    with pytest.raises(IndexError):
        empty.record(0)


@pytest.mark.parametrize("name", ["inequality_merit_weight", "equality_merit_weight"])
def test_negative_merit_weight_is_rejected(name: str) -> None:
    """A negative merit weight is rejected, because it would reward constraint violation."""
    with pytest.raises(ValueError, match="nonnegative"):
        EvaluationOptions(**{name: -3.0})


def test_default_equality_violation_weight_and_explicit_weight_follow_normalized_residuals() -> (
    None
):
    """The default equality violation weight is one; an explicit weight scales the squares."""
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), 2.0), equality=lambda x: np.full(len(x), 3.0)
    )
    # Default: 2 + 3**2 = 11; equality weight 2: 2 + 2 * 3**2 = 20.
    assert nonlinear_constraint_violation([[0.0]], constraints)[0] == pytest.approx(11.0, abs=1e-9)
    assert nonlinear_constraint_violation([[0.0]], constraints, equality_residual_weight=2.0)[
        0
    ] == pytest.approx(20.0, abs=1e-9)


def test_nonlinear_violation_combines_positive_inequalities_and_equality_residuals() -> None:
    """Violation adds positive inequality residuals and weighted squared equality residuals."""

    constraints = NonlinearConstraints(
        combined=lambda points: (points[:, [0]] - 1.0, points[:, [1]] - 2.0)
    )
    values = nonlinear_constraint_violation(
        np.array([[3.0, 5.0], [0.0, 2.0]]),
        constraints,
        equality_residual_weight=10.0,
    )
    # At (3, 5) the residuals are 2 and 3, so the total is 2 + 10 * 3**2 = 92.
    assert_allclose(values, np.array([92.0, 0.0]))


@pytest.mark.parametrize(
    ("inequality", "equality", "weight", "expected"),
    [
        ([0.5, -1.0], [2.0], 1.0, 4.5),
        ([0.5, -1.0], [2.0], 3.0, 12.5),
        ([0.5, -1.0], [2.0], 0.0, 0.5),
        ([], [], 1.0, 0.0),
        ([1e154, 1e154], [], 1.0, 2e154),
    ],
)
def test_nonlinear_constraint_violation_weights_squared_equalities(
    inequality: list[float], equality: list[float], weight: float, expected: float
) -> None:
    """Violation adds positive inequalities and weighted squared equalities without overflow."""
    # Cases of reference vector G119-nonlinear-constraint-violation.json. With c = [0.5, -1]
    # and h = [2], weights 1, 3, and 0 give 4.5, 12.5, and 0.5. Inequalities of 1e154
    # add to 2e154 without squaring, so the sum stays finite.
    constraints = NonlinearConstraints(
        combined=lambda points: (
            np.tile(np.asarray(inequality, dtype=np.float64), (len(points), 1)),
            np.tile(np.asarray(equality, dtype=np.float64), (len(points), 1)),
        )
    )
    values = nonlinear_constraint_violation([[0.0]], constraints, equality_residual_weight=weight)
    assert values.shape == (1,)
    assert_allclose(values, [expected], rtol=1e-15, atol=0.0)
    with pytest.raises(
        ValueError, match=r"^equality_residual_weight must be finite and nonnegative\.$"
    ):
        nonlinear_constraint_violation([[0.0]], constraints, equality_residual_weight=-1.0)


def test_zero_equality_weight_ignores_overflowing_equalities() -> None:
    """A zero equality weight ignores an equality whose square overflows, instead of NaN."""
    constraints = NonlinearConstraints(
        combined=lambda points: (np.full((len(points), 1), 0.5), np.full((len(points), 1), 1e200))
    )
    # h = 1e200 squares to infinity; weight 0 must give 0.5, not 0 * inf = NaN.
    values = nonlinear_constraint_violation([[0.0]], constraints, equality_residual_weight=0.0)
    assert_allclose(values, [0.5], rtol=0.0, atol=0.0)


def test_constraint_callback_normalizes_residual_channels() -> None:
    """A single constraint callback keeps residual rows and gives an empty equality group."""

    inequality, equality, single = evaluate_optimization_constraint(
        lambda points, offset: points[:, [0]] - offset,
        np.array([[0.0], [2.0]]),
        1.0,
    )
    assert_allclose(inequality, np.array([[-1.0], [1.0]]))
    assert equality.shape == (2, 0)
    assert single
