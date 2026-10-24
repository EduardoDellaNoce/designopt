"""Check coefficient recovery from callbacks and the callback linear and quadratic program solvers.

Analytic polynomials give known constants, linear terms, and symmetric cross terms.
Independent validation samples compare variations, so a large constant cannot hide a wrong degree.
Callbacks receive bounded batches inside their domain. Reported counts include every callback row.
Rounded probe offsets raise before a callback runs. Recovered models are finite and symmetric, or
extraction raises; a dependence below the response resolution gives a warning.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.arrays import FloatArray
from designopt.point.coefficients import (
    AffineCoefficients,
    CoefficientProbeOptions,
    FunctionEvaluation,
    QuadraticCoefficients,
    extract_affine_coefficients,
    extract_program_coefficients,
    extract_quadratic_coefficients,
)
from designopt.point.methods.active_set import ActiveSetOptions, QuadraticProgrammingResult
from designopt.point.methods.simplex import SimplexOptions
from designopt.point.problem import Bounds
from designopt.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designopt.point.results import LinearProgrammingResult, OptimizationStatus


def test_affine_recovery_returns_every_output_column() -> None:
    def function(points: np.ndarray) -> np.ndarray:
        return points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]

    coefficients = extract_affine_coefficients(function, 2)
    assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]])
    assert_allclose(coefficients.constant, [5.0, 6.0])


def test_affine_recovery_with_129_variables() -> None:
    slopes = 0.5 * np.arange(1.0, 130.0) - 30.0

    def function(points: np.ndarray) -> np.ndarray:
        return points @ slopes + 7.25

    coefficients = extract_affine_coefficients(function, 129)
    # Each unit probe differs from the origin probe by one slope; rounding stays near 1e-14.
    assert_allclose(coefficients.linear, [slopes], rtol=0.0, atol=1e-12)
    assert_allclose(coefficients.constant, [7.25], rtol=0.0, atol=1e-12)


def test_quadratic_recovery_returns_symmetric_cross_terms() -> None:
    matrix = np.array([[2.0, 0.75], [0.75, -1.0]])

    def function(points: np.ndarray) -> np.ndarray:
        return np.einsum("ni,ij,nj->n", points, matrix, points) + points @ [3.0, 4.0] + 5.0

    coefficients = extract_quadratic_coefficients(function, 2)
    assert_allclose(coefficients.quadratic[0], matrix)
    assert_allclose(coefficients.linear[0], [3.0, 4.0])
    assert_allclose(coefficients.constant, [5.0])


def test_physical_domain_affine_and_quadratic_coefficients() -> None:
    """Restricted callbacks recover literal models in original coordinates."""
    bounds = Bounds([2.0, 4.0], [3.0, 6.0])
    controls = CoefficientProbeOptions(bounds=bounds, batch_size=2, retain_probes=False)

    def affine(points: FloatArray) -> FloatArray:
        """Evaluate a literal affine (linear terms plus a constant) model only within its physical
        box.
        """
        assert np.all(bounds.contains(points))
        return 2 * points[:, 0] - 3 * points[:, 1] + 7

    def quadratic(points: FloatArray) -> FloatArray:
        """Evaluate a literal quadratic model only within its physical box."""
        assert np.all(bounds.contains(points))
        return (
            points[:, 0] ** 2
            + 2 * points[:, 0] * points[:, 1]
            + 3 * points[:, 1] ** 2
            + 4 * points[:, 0]
            - 5 * points[:, 1]
            + 6
        )

    model = extract_affine_coefficients(affine, 2, probe_options=controls)
    np.testing.assert_allclose(model.linear, [[2, -3]], atol=1e-10)
    np.testing.assert_allclose(model.constant, [7], atol=1e-10)
    model = extract_quadratic_coefficients(quadratic, 2, probe_options=controls)
    np.testing.assert_allclose(model.quadratic, [[[1, 1], [1, 3]]], atol=1e-10)
    np.testing.assert_allclose(model.linear, [[4, -5]], atol=1e-9)
    np.testing.assert_allclose(model.constant, [6], atol=1e-9)


def test_one_point_probe_batch_reads_a_vector_as_one_output_row() -> None:
    def function(points: np.ndarray) -> np.ndarray:
        values = points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]
        return values[0] if points.shape[0] == 1 else values

    coefficients = extract_affine_coefficients(
        function, 2, probe_options=CoefficientProbeOptions(batch_size=1)
    )
    # Unit probes about the origin difference exact affine values; rounding stays near 1e-15.
    assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]], rtol=0.0, atol=1e-12)
    assert_allclose(coefficients.constant, [5.0, 6.0], rtol=0.0, atol=1e-12)


def test_empty_vector_output_is_a_group_without_columns() -> None:
    coefficients = extract_affine_coefficients(lambda points: [], 3)
    assert not isinstance(coefficients, tuple)
    assert coefficients.linear.shape == (0, 3)
    assert coefficients.constant.shape == (0,)


def test_empty_function_returns_typed_empty_coefficients() -> None:
    """Absent coefficient callbacks produce empty typed records."""

    affine = extract_affine_coefficients(None, 3)
    quadratic = extract_quadratic_coefficients([], 3)
    assert not isinstance(affine, tuple)
    assert not isinstance(quadratic, tuple)
    assert affine.linear.shape == (0, 3)
    assert affine.constant.shape == (0,)
    assert quadratic.quadratic.shape == (0, 3, 3)
    assert quadratic.linear.shape == (0, 3)
    assert quadratic.constant.shape == (0,)


@pytest.mark.parametrize("change", ["width", "groups"])
def test_coefficient_probes_reject_a_changing_output_schema(change: str) -> None:
    """A changed output width or group count between batches cannot form one output matrix.

    With one row per batch, the probes at x = 0 and x = 1 reach the callback separately.
    """

    def function(batch: FloatArray) -> object:
        """Change the requested part of the output schema for designs at or above 0.5."""
        if change == "width":
            return np.ones((len(batch), 1 if batch[0, 0] < 0.5 else 2))
        return (batch[:, 0],) if batch[0, 0] < 0.5 else (batch[:, 0], batch[:, 0] ** 2)

    with pytest.raises(ValueError, match=change):
        extract_affine_coefficients(
            function, 1, probe_options=CoefficientProbeOptions(batch_size=1)
        )


@pytest.mark.parametrize("extract", [extract_affine_coefficients, extract_quadratic_coefficients])
def test_materially_rounded_probe_offsets_raise_before_any_callback(
    extract: Callable[..., object],
) -> None:
    """Center 1e16 with scale 3 stores the probe 1e16 + 4, a realized offset of 4/3 scales.

    Recovery divides by the nominal offset 3, so f(x) = x would get the slope 4/3. The offset
    differs from one scale by far more than 1e-6, so extraction raises before any callback.
    """
    calls: list[int] = []

    def function(points: FloatArray) -> FloatArray:
        """Record each submitted batch and return the identity response."""
        calls.append(len(points))
        return points[:, 0]

    with pytest.raises(ValueError, match="rounding materially changed probe spacing"):
        extract(function, 1, probe_options=CoefficientProbeOptions(center=[1e16], scale=[3.0]))
    assert calls == []


@pytest.mark.parametrize("extract", [extract_affine_coefficients, extract_quadratic_coefficients])
def test_constant_beyond_probe_resolution_returns_its_model_with_a_warning(
    extract: Callable[..., AffineCoefficients | tuple[AffineCoefficients, ...]],
) -> None:
    """f = 1e20 is a valid constant, but its value spacing 16384 exceeds the unit probe scale.

    A slope below 16384 cannot change a probe value, so the zero slope is exact or unresolved.
    Extraction returns the model with a RuntimeWarning instead of raising.
    """
    with pytest.warns(RuntimeWarning, match="unresolved"):
        model = extract(lambda points: np.full(len(points), 1e20), 1)
    assert isinstance(model, AffineCoefficients)
    assert_allclose(model.linear, [[0.0]], rtol=0.0, atol=0.0)
    assert_allclose(model.constant, [1e20], rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("function", "scale", "error"),
    [
        (lambda points: np.full(len(points), 1e308), [1.0], None),
        (lambda points: (points[:, 0] / 1e-200) ** 2, [1e-200], "leaves the float64 range"),
        (lambda points: 1e-250 * (points[:, 0] * points[:, 1]), [1e-100, 1e100], "underflows"),
    ],
)
def test_quadratic_recovery_returns_finite_symmetric_models_or_raises(
    function: Callable[[FloatArray], FloatArray], scale: list[float], error: str | None
) -> None:
    """Finite probe values never give a NaN, infinite, or asymmetric quadratic model.

    The constant 1e308 has finite coefficients, because the diagonal difference subtracts the
    center value before the two probe values are added. Its value spacing exceeds the probe scale,
    so it also warns. The curvature 1e400 of (x / 1e-200)**2 is not representable. For
    1e-250 * x1 * x2 with scales 1e-100 and 1e100, the row division of the scaled entry 5e-251 by
    1e100 underflows, so the two halves of the symmetric pair would differ (5e-251 and 0).
    """
    options = CoefficientProbeOptions(scale=scale)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            extract_quadratic_coefficients(function, len(scale), probe_options=options)
        return
    with pytest.warns(RuntimeWarning, match="unresolved"):
        model = extract_quadratic_coefficients(function, len(scale), probe_options=options)
    assert isinstance(model, QuadraticCoefficients)
    assert_allclose(model.quadratic, [[[0.0]]], rtol=0.0, atol=0.0)
    assert_allclose(model.linear, [[0.0]], rtol=0.0, atol=0.0)
    assert_allclose(model.constant, [1e308], rtol=0.0, atol=0.0)


def test_tuple_constraint_groups_survive_bounded_validation_batches() -> None:
    """Two inequality groups keep their rows when every callback receives one design."""

    def inequality(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the groups x - 0.8 and -x while enforcing one submitted row."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return batch[:, 0] - 0.8, -batch[:, 0]

    model = extract_program_coefficients(
        lambda batch: batch[:, 0] + 2.0,
        inequality,
        None,
        1,
        probe_options=CoefficientProbeOptions(batch_size=1),
    )
    assert_allclose(model.inequality, [[1.0], [-1.0]], atol=1e-12)
    assert_allclose(model.inequality_bound, [0.8, 0.0], atol=1e-12)


def test_adapter_values_are_owned_and_keep_single_output_group_semantics() -> None:
    """Snapshotting adapter numeric lists does not reinterpret rows as output groups."""
    values = [[1.0], [3.0]]
    evaluation = FunctionEvaluation(values)
    values[0][0] = 9.0
    np.testing.assert_allclose(evaluation.values, [[1.0], [3.0]], atol=1e-12)
    model = extract_affine_coefficients(
        lambda points: 2 * points[:, 0] + 1,
        1,
        evaluation_adapter=lambda function, points: FunctionEvaluation(function(points).tolist()),
    )
    np.testing.assert_allclose(model.linear, [[2.0]], atol=1e-12)
    np.testing.assert_allclose(model.constant, [1.0], atol=1e-12)


def test_evaluation_trace_and_route_specific_adapters_are_retained() -> None:
    """Objective and constraint routes retain separate evaluation records.
    Each route also retains its adapter metadata.
    """

    calls: list[str] = []

    def objective_adapter(
        function: Callable[[np.ndarray], object],
        points: np.ndarray,
    ) -> FunctionEvaluation:
        calls.append("objective")
        return FunctionEvaluation(function(points), {"route": "objective"})

    def constraint_adapter(
        function: Callable[[np.ndarray], object],
        points: np.ndarray,
    ) -> FunctionEvaluation:
        calls.append("constraint")
        return FunctionEvaluation(function(points), {"route": "constraint"})

    coefficients = extract_program_coefficients(
        lambda points: points[:, 0] + 2.0,
        lambda points: points[:, 0] - 3.0,
        None,
        1,
        objective_evaluation_adapter=objective_adapter,
        constraint_evaluation_adapter=constraint_adapter,
    )

    assert coefficients.objective_evaluation is not None
    assert coefficients.inequality_evaluation is not None
    assert coefficients.objective_evaluation.metadata == {"route": "objective"}
    assert coefficients.inequality_evaluation.metadata == {"route": "constraint"}
    assert "objective" in calls
    assert "constraint" in calls
    assert not coefficients.linear.flags.writeable
    assert not coefficients.objective_evaluation.points.flags.writeable


def test_standard_form_program_extraction_and_validation() -> None:
    """Numeric callbacks yield coefficients in the standard quadratic-program form."""

    coefficients = extract_program_coefficients(
        lambda points: points[:, 0] ** 2 + points[:, 0] * points[:, 1] + 3.0,
        lambda points: np.column_stack((points[:, 0] - 2.0, -points[:, 1] - 1.0)),
        [lambda points: points[:, 0] + points[:, 1] - 4.0],
        2,
        programming="quadratic",
    )
    assert coefficients.quadratic is not None
    assert_allclose(coefficients.quadratic, [[2.0, 1.0], [1.0, 0.0]])
    assert_allclose(coefficients.linear, [0.0, 0.0])
    assert coefficients.constant == pytest.approx(3.0, abs=1e-12)
    assert_allclose(coefficients.inequality, [[1.0, 0.0], [0.0, -1.0]])
    assert_allclose(coefficients.inequality_bound, [2.0, 1.0])
    assert_allclose(coefficients.equality, [[1.0, 1.0]])
    assert_allclose(coefficients.equality_bound, [4.0])
    with pytest.raises(ValueError, match="degree"):
        extract_program_coefficients(
            lambda points: points[:, 0] ** 3,
            None,
            None,
            1,
            programming="quadratic",
        )


def test_offset_independent_validation_detects_hidden_nonaffinity() -> None:
    """A large constant cannot permit nonlinear coefficient recovery.

    Validation compares variations so a large constant offset cannot conceal a nonlinear
    response. The probe scale 10 exceeds the value spacing 2 of 1e16, so recovery resolves the
    slope and validation rejects the curvature.
    """
    with pytest.raises(ValueError, match="polynomial degree"):
        extract_program_coefficients(
            lambda points: 1e16 + 2 * points[:, 0] ** 2,
            None,
            None,
            1,
            probe_options=CoefficientProbeOptions(bounds=Bounds([-10], [10])),
        )


@pytest.mark.parametrize(
    ("quadratic", "power", "accepted"), [(False, 2, False), (True, 4, False), (True, 2, True)]
)
def test_large_constant_cannot_hide_the_objective_degree(
    quadratic: bool, power: int, accepted: bool
) -> None:
    """Validation compares changes between samples, so the constant 1e10 cannot hide a degree.

    A linear model cannot fit (x - 0.25)**2 and a quadratic model cannot fit (x - 0.25)**4.
    A quadratic model fits (x - 0.25)**2, whose bounded minimum is x = 0.25.
    """
    solver = optimization_quadratic_programming if quadratic else optimization_linear_programming

    def objective(points: FloatArray) -> FloatArray:
        """Add a large constant to a shifted polynomial of the selected degree."""
        return 1e10 + (points[:, 0] - 0.25) ** power

    if not accepted:
        with pytest.raises(ValueError, match="polynomial degree"):
            solver(objective, [0.0], [-1.0], [1.0])
        return
    result = solver(objective, [0.0], [-1.0], [1.0])
    assert result.success
    assert_allclose(result.point, [0.25], atol=1e-7, rtol=0.0)


def test_large_constant_cannot_hide_a_nonlinear_constraint() -> None:
    """Constraint validation also compares changes, so 1e10 + x**2 is not accepted as affine.

    Recovery at x = 0 and x = 1 gives the model 1e10 + x. At the validation designs, its error
    is at most 1.3, below the level tolerance of about 100 for values near 1e10. The change
    tolerance is about 5e-6, so the change comparison rejects the curvature.
    """
    with pytest.raises(ValueError, match="inequality constraint is not affine"):
        extract_program_coefficients(
            lambda points: points[:, 0],
            lambda points: 1e10 + points[:, 0] ** 2,
            None,
            1,
            probe_options=CoefficientProbeOptions(bounds=Bounds([-1.0], [1.0])),
        )


def test_large_constant_affine_model_keeps_analytic_endpoint() -> None:
    """Callback rounding at a large constant does not reject a valid wide-domain slope."""
    result = optimization_linear_programming(
        lambda points: 1e16 - points[:, 0], [0.0], [0.0], [1000.0]
    )
    assert result.success
    assert_allclose(result.point, [1000.0], atol=1e-7, rtol=0.0)
    assert_allclose(result.objective_value - 1e16, -1000.0, atol=2.0, rtol=0.0)


def test_callback_lp_reaches_the_vertex_of_a_small_slope_with_simplex_evidence() -> None:
    """The dense simplex keeps the slope -1e-8 material, so it moves from x = 0 to x = 1.

    HiGHS treats this reduced cost as zero under its absolute tolerance 1e-7 and reports the
    start vertex x = 0 as optimal. The callback LP returns every pivot and its Phase II status.
    """
    result = optimization_linear_programming(
        lambda points: -1e-8 * points[:, 0],
        [0.5],
        [0.0],
        [1.0],
        options=SimplexOptions(max_iterations=10),
    )
    assert result.success
    assert_allclose(result.point, [1.0], atol=1e-12, rtol=0.0)
    assert result.history
    assert result.phase_two_status is result.status


@pytest.mark.parametrize("quadratic", [False, True])
def test_callback_program_rejects_a_candidate_that_the_true_constraint_violates(
    quadratic: bool,
) -> None:
    """The concave c(x) = 0.1 - (x - 1)**2 looks affine to its two probes, x <= 0.8.

    Without model validation the coefficient solver stops at x = 0.8, where the true c is 0.06.
    The final callback check rejects that design: INFEASIBLE, not a success, and infeasible.
    It costs one more constraint row than the two recovery probes.
    """
    solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
    result = solve(
        (lambda x: (x[:, 0] - 2.0) ** 2) if quadratic else (lambda x: -x[:, 0]),
        [0.5],
        [0.0],
        [1.0],
        lambda x: 0.1 - (x[:, [0]] - 1.0) ** 2,
        validate_model=False,
    )
    assert_allclose(result.point, [0.8], atol=1e-9, rtol=0.0)
    assert result.status is OptimizationStatus.INFEASIBLE
    assert result.solver_status is OptimizationStatus.INFEASIBLE
    assert not result.success
    assert result.feasible is False
    assert result.counts.constraints == 3


@pytest.mark.parametrize("validate", [False, True])
def test_zero_model_validation_tolerance_is_rejected_before_any_callback(validate: bool) -> None:
    """A zero tolerance would demand bit-exact agreement, so it is an invalid option."""
    calls = {"rows": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count callback rows; the option check must reject the call before any row."""
        calls["rows"] += len(points)
        return -0.1 * points[:, 0] - 0.2 * points[:, 0]

    for solve in (optimization_linear_programming, optimization_quadratic_programming):
        with pytest.raises(ValueError, match="validation_tolerance"):
            solve(
                objective,
                [0.5],
                [0.0],
                [1.0],
                validate_model=validate,
                validation_tolerance=0.0,
            )
    with pytest.raises(ValueError, match="tolerance"):
        extract_program_coefficients(objective, None, None, 1, validate=validate, tolerance=0.0)
    assert calls["rows"] == 0


def test_numeric_affine_validation_rejects_a_deliberate_nonpolynomial_callback() -> None:
    """Finite independent probes detect a common sine mismatch without claiming proof."""
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: np.sin(x[:, 0]), [0.5], [0.0], [2.0])


def test_callable_programs_support_absent_constraints_and_reject_nonmatching_models() -> None:
    """Bound-only affine (linear terms plus a constant)/quadratic programs solve while a cubic
    affine claim fails.
    """
    linear = optimization_linear_programming(lambda x: x[:, 0], [0.5], [0.0], [1.0])
    quadratic = optimization_quadratic_programming(
        lambda x: (x[:, 0] - 0.25) ** 2, [0.5], [0.0], [1.0]
    )
    assert linear.success and quadratic.success
    np.testing.assert_allclose(linear.point, [0.0], atol=1e-8)
    np.testing.assert_allclose(quadratic.point, [0.25], atol=1e-8)
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: -(x[:, 0] ** 3), [0.5], [0.0], [2.0])


@pytest.mark.parametrize("quadratic", [False, True])
def test_low_level_validation_honors_objective_constraint_and_adapter_row_caps(
    quadratic: bool,
) -> None:
    """Every callback receives a bounded matrix while the analytic model remains correct."""
    bounds = Bounds([0.0], [1.0])

    def objective(batch: FloatArray) -> FloatArray:
        """Evaluate a valid model only inside its domain and one-row interface."""
        if len(batch) > 1 or not np.all(bounds.contains(batch)):
            raise ValueError("callback row cap or domain")
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def inequality(batch: FloatArray) -> FloatArray:
        """Keep both inequality outputs in the declared one-row interface."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return np.column_stack((batch[:, 0] - 0.8, -batch[:, 0]))

    def equality(batch: FloatArray) -> FloatArray:
        """Retain an independent equality callback and its one-row cap."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return batch[:, 0] - 0.5

    def adapter(function: Callable[[FloatArray], object], batch: FloatArray) -> FunctionEvaluation:
        """Apply the same row cap when callers supply an evaluation adapter."""
        if len(batch) > 1:
            raise ValueError("adapter row cap")
        return FunctionEvaluation(function(batch))

    model = extract_program_coefficients(
        objective,
        [inequality],
        equality,
        1,
        programming="quadratic" if quadratic else "linear",
        evaluation_adapter=adapter,
        probe_options=CoefficientProbeOptions(bounds=bounds, batch_size=1),
    )
    assert_allclose(model.linear, [-0.5] if quadratic else [1.0], atol=1e-12)
    assert_allclose(model.inequality, [[1], [-1]], atol=1e-12)
    assert_allclose(model.inequality_bound, [0.8, 0.0], atol=1e-12)
    assert_allclose(model.equality, [[1]], atol=1e-12)
    assert_allclose(model.equality_bound, [0.5], atol=1e-12)
    if quadratic:
        assert_allclose(model.quadratic, [[2.0]], atol=1e-12)


def _counted_wrapper(
    quadratic: bool,
    constrained: bool,
    validate: bool,
    observed: dict[str, int],
    probes: CoefficientProbeOptions,
) -> LinearProgrammingResult | QuadraticProgrammingResult:
    """Solve an analytic scalar problem with independently counted bounded callbacks."""

    def objective(batch: FloatArray) -> FloatArray:
        """Count submitted model rows and reject a batch above the caller's cap."""
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["objective"] += len(batch)
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def constraints(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count one combined callback for inequality and equality residuals."""
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["constraints"] += len(batch)
        return batch[:, 0] - 0.8, batch[:, 0] - 0.5

    solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
    return solve(
        objective,
        [0.5],
        [0.0],
        [1.0],
        constraints if constrained else None,
        validate_model=validate,
        probe_options=probes,
    )


@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("validate", [False, True])
def test_wrapper_reported_work_covers_complete_operation(
    quadratic: bool, constrained: bool, validate: bool
) -> None:
    """Reported counts include every recovery and validation row of the analytic solve."""
    observed = {"objective": 0, "constraints": 0}
    baseline = _counted_wrapper(
        quadratic, constrained, validate, observed, CoefficientProbeOptions(batch_size=1)
    )
    expected_point = 0.5 if constrained else 0.25 if quadratic else 0.0
    assert baseline.success
    assert_allclose(baseline.point, [expected_point], atol=1e-7, rtol=0.0)
    assert baseline.counts.objective == observed["objective"]
    assert baseline.counts.constraints == observed["constraints"]


@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize("validate", [False, True])
def test_callback_programs_probe_within_domain_and_report_all_model_work(
    quadratic: bool, validate: bool
) -> None:
    """Recovery and independent validation stay bounded and count actual batches/rows."""
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: np.ndarray) -> np.ndarray:
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 20.0) ** 2 if quadratic else -points[:, 0]

    def constraint(points: np.ndarray) -> np.ndarray:
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["constraints"] += len(points)
        batches["constraints"] += 1
        return points[:, :1] - 18.0, np.empty((len(points), 0))

    function = optimization_quadratic_programming if quadratic else optimization_linear_programming
    result = function(objective, [15.0], [10.0], [20.0], constraint, validate_model=validate)
    assert result.success
    np.testing.assert_allclose(result.point, [18.0], atol=1e-6)
    assert result.counts.objective == rows["objective"]
    assert result.counts.constraints == rows["constraints"]
    assert result.counts.objective_batches == batches["objective"]
    assert result.counts.constraint_batches == batches["constraints"]
    np.testing.assert_array_equal(
        result.problem.evaluate_constraints([[18.0], [19.0]]).feasible(), [True, False]
    )


def test_callback_lp_qp_facades_and_history_controls() -> None:
    """Callback-based linear and quadratic programs recover coefficients and apply requested
    history retention.
    """

    linear = optimization_linear_programming(
        lambda points: points[:, 0],
        np.array([0.0]),
        np.array([0.0]),
        np.array([2.0]),
        lambda points: 1.0 - points[:, [0]],
    )
    assert linear.point[0] == pytest.approx(1.0, abs=5e-8)
    quadratic = optimization_quadratic_programming(
        lambda points: (points[:, 0] - 1.5) ** 2,
        np.array([0.0]),
        np.array([-2.0]),
        np.array([2.0]),
        options=ActiveSetOptions(save_tableau=False),
    )
    assert quadratic.point[0] == pytest.approx(1.5, abs=5e-8)
    assert quadratic.n_iterations > 0
    assert quadratic.history == ()
