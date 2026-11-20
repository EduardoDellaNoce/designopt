# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check objective evaluation, scalarization, penalty merits, and barrier rejection.

Literal objective and residual values give known scalar merits.
An explicitly marked positive infinity rejects a barrier design. Raw nonfinite output fails.
Stored scalarization settings must not change when callers modify their original arrays.

Here, feasible means that the configured optimization constraints are satisfied.
"""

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
    """Evaluator retains raw objectives while exposing one merit value.

    Regression: Scalarization and penalties must preserve raw objectives and count every evaluated
    row.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    At x = 1, weighted objectives sum to five and the squared excess 0.25 is divided by
    penalty_constant two.
    """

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
    """Only limit penalties are normalized using the available finite limit scale.

    Regression: Limit normalization must not rescale raw or nominal objective terms.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Only limit violations divide by their finite target scale; raw weights and nominal
    distances keep their own units.
    """

    values = np.array([[2.0, 5.0], [4.0, 1.0]])
    options = ScalarizationOptions(
        weights=np.array([2.0, 1.0]),
        nominal=np.array([3.0, 2.0]),
        lower=np.array([1.0, 0.0]),
        upper=np.array([5.0, 4.0]),
    )
    terms = objective_base_terms(values, options)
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
    """The base-term masks mark declared targets, and a zero weight gives an exact zero term.

    No explicit inputs. The two cases are also the cases of the cross-implementation reference
    vector ``G109-objective-base-terms.json``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Case 1 has three columns. Column 0 has every target, so its divisor is the width
    ``5 - 1 = 4`` and its lower violation at 0.5 is ``0.5 / 4``. Column 1 has only the upper
    limit 1, so its divisor is ``abs(1)`` and its upper violation at 2 is ``2 * 1 / 1``. Column 2
    has only the lower limit negative infinity: the violation is zero, but the limit is declared,
    so its mask is True. The linear scalars add the selected terms per row: ``[0, 2.125]``.
    Case 2 has weight zero and the nominal deviation ``1e308 - (-1e308)``, which overflows. The
    defined term is the exact zero, with no NumPy overflow or invalid-value warning.

    Regression: the masks follow NaN term values instead of the declared targets, the selection
    changes, or a zero-weight overflow gives NaN.
    """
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
    """The strict logarithmic barrier is infinite at and beyond zero.

    Regression: The strict logarithmic barrier must reject boundary and infeasible residuals.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The barrier -log(-c) is finite only for c < 0 and tends to positive infinity at the
    boundary.
    """

    result = logarithmic_barrier(np.array([[-2.0, -1.0, 0.0, 1.0]]))
    assert_allclose(result[0, :2], np.array([-np.log(2.0), 0.0]))
    assert np.all(np.isinf(result[0, 2:]))


def test_scalarization_snapshots_caller_weights() -> None:
    """Changing caller storage cannot change an existing scalarization policy.

    Regression: Scalarization weights must not alias mutable caller storage.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Copying the policy weights preserves the weighted value 2*1 + 3*2 = 8 after caller
    mutation.
    """
    weights = np.array([2.0, 3.0])
    options = ScalarizationOptions(weights=weights)
    weights[:] = 100.0
    np.testing.assert_allclose(scalarize_linear(np.array([[1.0, 2.0]]), options), [8.0], atol=1e-12)


@pytest.mark.parametrize("kwargs", [dict(normalization=[-1.0]), dict(lower=[2.0], upper=[1.0])])
def test_violation_scalarization_rejects_reversed_sign_policy(
    kwargs: dict[str, list[float]],
) -> None:
    """Reject target or divisor settings that reward a larger positive violation.

    Regression: Invalid sign or target ordering must not reward larger violations.

    Parameters
    ----------
    kwargs : dict[str, list[float]]
        Policy keyword values or additional callback arguments supplied by this case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A positive divisor preserves penalty monotonicity, and lower targets must not exceed
    upper targets.
    """
    with pytest.raises(ValueError, match=r"normalization|lower"):
        ScalarizationOptions(**kwargs)


def test_violation_merit_is_monotone_with_positive_weight_and_divisor() -> None:
    """A hand-calculated upper-target excess grows with the violating output.

    Regression: Positive violation weights and divisors must preserve monotone merit growth.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The upper excess is 2*(f - 1)/4, giving one-half and one for the two violating outputs.
    """
    options = ScalarizationOptions(weights=[2.0], upper=[1.0], normalization=[4.0])
    np.testing.assert_allclose(
        scalarize_linear(np.array([[2.0], [3.0]]), options), [0.5, 1.0], atol=1e-12
    )


def test_missing_objective_column_rejects_but_explicit_zero_is_valid() -> None:
    """A missing output differs from a caller's valid constant-zero objective.

    Regression: Missing objective columns must not be accepted as a measured zero objective.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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

    Regression: Empty objective batches must not create records or lose output alignment.

    Parameters
    ----------
    dimension : int
        Number of design variables in the controlled problem. Cases: ``1``, ``2``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A vectorized objective can receive an empty batch and return known output columns. With
    no design rows, those columns do not create values or retained records.
    """

    def empty_objective(points: FloatArray) -> FloatArray:
        """Accept only the zero-row batch and expose two known objective columns.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.empty((0, 2))``.

        Notes
        -----
        Only shape (0, dimension) is accepted; the two-column response declares schema without
        supplying any objective row.
        """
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
    """Penalty divisors and multiplier terms match the documented numeric formula.

    Regression: Penalty factors and multiplier terms must follow the literal documented merit
    formula.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The merit is 3 + 4/4 + 2*2 + 3*2 = 14; a single objective column bypasses scalarization.
    """

    def scalarizer(values: FloatArray) -> NoReturn:
        """Reject scalarizer invocation for an already scalar objective.

        Parameters
        ----------
        values : FloatArray
            Numerical values consumed by the callback or supplied by the parametrized case.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        The callback intentionally raises; one objective column needs no scalarization.
        """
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
    """Two analytic rows retain the configured merit and all observed callback work.

    Regression: Values-only evaluation must retain scalarization, constraint terms, and complete
    work counts.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The configured objective and residual formulas give merits 0.125 and 6.625 through both
    evaluator routes.
    """
    observed = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and return the columns x and 2*x.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.column_stack((points[:, 0], 2 * points[:, 0]))``.

        Notes
        -----
        Both columns contribute to the configured scalar merit and retain their sample
        alignment.
        """
        observed["objective"] += len(points)
        return np.column_stack((points[:, 0], 2 * points[:, 0]))

    def inequality(points: FloatArray) -> FloatArray:
        """Count constraint rows and return inequality residual x - 1.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points[:, 0] - 1.0``.

        Notes
        -----
        A positive residual violates x <= 1 and contributes to the configured penalty and
        multiplier terms.
        """
        observed["constraints"] += len(points)
        return points[:, 0] - 1.0

    def equality(points: FloatArray) -> FloatArray:
        """Count constraint rows and return equality residual x - 0.5.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points[:, 0] - 0.5``.

        Notes
        -----
        The equality contributes its signed multiplier and squared residual penalty.
        """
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
    """Explicit rejection values still reject undefined, negative-infinite, and complex
    results.

    Regression: Explicit barrier-value wrappers must reject NaN, negative infinity, and complex
    arithmetic.

    Parameters
    ----------
    value : float | complex
        Invalid scalar placed in the marked objective array. Cases: ``np.nan``,
        ``-np.inf``, ``1j``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Positive infinity excludes designs from a strict barrier domain. The other values cannot
    rank designs.
    """
    with pytest.raises((TypeError, ValueError), match="penalized objective"):
        PenalizedObjectiveValues(np.array([value]))


@pytest.mark.parametrize("route", ["evaluate", "values", "scalar"])
def test_marked_barrier_rejection_survives_each_evaluator_route(route: str) -> None:
    """A marked positive infinity stays a rejection, while a raw positive infinity is invalid.

    Regression: Evaluator routes must preserve marked barrier rejection while rejecting raw infinite
    outputs.

    Parameters
    ----------
    route : str
        Evaluator route selected from evaluate, values, and scalar. Cases: ``'evaluate'``,
        ``'values'``, ``'scalar'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Model outputs must be finite. Only an explicitly marked value excludes a barrier design.
    """
    marked = OptimizationProblem(
        lambda points: PenalizedObjectiveValues(np.where(points[:, 0] < 0.0, np.inf, 2.0)),
        [[0.5]],
        Bounds([-1.0], [1.0]),
    )
    raw = OptimizationProblem(lambda points: np.full(len(points), np.inf), [[0.5]], marked.bounds)

    def merits(problem: OptimizationProblem, rows: list[list[float]]) -> FloatArray:
        """Return one merit per row through the selected evaluator route.

        Parameters
        ----------
        problem : OptimizationProblem
            Controlled optimization problem whose objective and constraints the callback
            consumes.
        rows : list[list[float]]
            Finite design rows submitted through the selected evaluator route.

        Returns
        -------
        FloatArray
            one merit per row through the selected evaluator route.

        Notes
        -----
        The captured route selects record-producing, values-only, or scalar evaluation. Explicit
        positive-infinity rejection must retain the same meaning through each route.
        """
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

    Regression: Custom merit policies must reject NaN and incompatible residual shapes.

    Parameters
    ----------
    name : str
        Merit-policy or weight option whose validation the case exercises. Cases:
        ``'inequality_penalty'``, ``'equality_penalty'``, ``'inequality_barrier'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A positive penalty constant makes the policies active in a scalar evaluation.

    An active policy must return one valid value per supplied residual without changing its
    matrix shape.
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
    """The square of the inequality residual 1e200 overflows, so the penalty saturates to +inf.

    Regression: Overflowing squared violations must become rejecting positive-infinite merit.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The positive square of 1e200 exceeds float64; saturation cannot create a favorable
    finite objective.
    """
    problem = OptimizationProblem(
        lambda x: x[:, 0] ** 2,
        [[1.0]],
        Bounds([0.0], [2.0]),
        NonlinearConstraints(inequality=lambda x: np.full(len(x), 1e200)),
    )
    evaluator = ObjectiveEvaluator(problem, EvaluationOptions(penalty_constant=1.0))
    assert np.isposinf(evaluator.scalar([1.0]))


def test_zero_penalty_constant_skips_penalty_policies_in_scalar_evaluation() -> None:
    """With penalty_constant zero, the merit of x = 1 is the objective 1; no policy runs.

    Regression: A zero penalty constant must not invoke penalty policies.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    When penalties are disabled, the scalar merit is only x**2 and the injected policy has
    no work.
    """
    calls: list[str] = []

    def penalty(residuals: FloatArray) -> FloatArray:
        """Record an unexpected penalty-policy call and return a zero residual matrix.

        Parameters
        ----------
        residuals : FloatArray
            Sample-major constraint residual matrix accepted by the injected penalty policy.

        Returns
        -------
        FloatArray
            Numerical result ``np.zeros_like(residuals)``.

        Notes
        -----
        With penalty_constant zero, scalar evaluation must never invoke this callback.
        """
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


def test_deferred_records_match_evaluate_and_keep_policy_errors_immediate() -> None:
    """A deferred record equals the evaluate record, and a policy error still surfaces at once.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The objective writes ``x**2`` into one reused output buffer, so a record that borrowed the
    buffer would change after the next call. The record of row 0 built after a later call must
    still equal the record that ``evaluate`` returns for x = 1 (objective 1, residual 1, squared
    penalty 1). A penalty policy that returns a wrong shape must raise in ``evaluate_deferred``
    itself, not when a record is built, because only the record object is deferred.

    Regression: Prevent deferred records from borrowing callback buffers or from postponing
    policy errors to record construction.
    """
    buffer = np.zeros(2)

    def objective(points: FloatArray) -> FloatArray:
        """Write ``x**2`` into the shared buffer and return a view of it.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 1), with at most two rows.

        Returns
        -------
        FloatArray
            View of the reused buffer with ``points[:, 0] ** 2``, shape (n_rows,).
        """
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
    wrong_shape = EvaluationOptions(inequality_penalty=lambda residuals: np.zeros(3))
    with pytest.raises(ValueError, match="inequality_penalty"):
        ObjectiveEvaluator(problem, wrong_shape).evaluate_deferred([[1.0]])


@pytest.mark.parametrize("name", ["inequality_merit_weight", "equality_merit_weight"])
def test_negative_merit_weight_is_rejected(name: str) -> None:
    """A negative merit weight would reward violation, so the options reject it.

    Regression: Negative merit weights must fail rather than reward constraint violation.

    Parameters
    ----------
    name : str
        Merit-policy or weight option whose validation the case exercises. Cases:
        ``'inequality_merit_weight'``, ``'equality_merit_weight'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Nonnegative violation weights preserve the ordering of satisfied and violated designs.
    """
    with pytest.raises(ValueError, match="nonnegative"):
        EvaluationOptions(**{name: -3.0})


def test_default_equality_violation_weight_and_explicit_weight_follow_normalized_residuals() -> (
    None
):
    """One normalized equality output group has the same default weight as an inequality.

    Regression: Default equality violation weighting must count normalized residual columns.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The default gives 2 + 3**2 = 11; explicit equality factor two gives 2 + 2*3**2 = 20.
    """
    constraints = NonlinearConstraints(
        inequality=lambda x: np.full(len(x), 2.0), equality=lambda x: np.full(len(x), 3.0)
    )
    assert nonlinear_constraint_violation([[0.0]], constraints)[0] == pytest.approx(11.0, abs=1e-9)
    assert nonlinear_constraint_violation([[0.0]], constraints, equality_penalty_factor=2.0)[
        0
    ] == pytest.approx(20.0, abs=1e-9)


def test_nonlinear_violation_combines_positive_inequalities_and_equality_residuals() -> None:
    """Positive inequality residuals contribute linear violations. Equality residuals
    contribute weighted squares.

    Regression: Combined constraint violation must preserve positive inequality excess and weighted
    equality squares.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    At (3, 5), the residuals are two and three, so the total is 2 + 10*3**2 = 92.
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
    """A single callback keeps residual rows and represents the absent equality output group.

    Regression: Single constraint callbacks must preserve residual rows and the absent equality
    callback kind.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Two requested designs produce two inequality rows and an equality matrix with shape (2,
    0).
    """

    inequality, equality, single = evaluate_optimization_constraint(
        lambda points, offset: points[:, [0]] - offset,
        np.array([[0.0], [2.0]]),
        1.0,
    )
    assert_allclose(inequality, np.array([[-1.0], [1.0]]))
    assert equality.shape == (2, 0)
    assert single
