# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check coefficient recovery from callbacks and the callback linear and quadratic programs.

Covers recovered models, probe geometry, model validation, row caps, and reported counts.

"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import FloatArray
from designoptpy.core.numdiff import FunctionEvaluation
from designoptpy.point.coefficients import (
    AffineCoefficients,
    CoefficientProbeOptions,
    ProbeGeometry,
    QuadraticCoefficients,
    extract_affine_coefficients,
    extract_program_coefficients,
    extract_quadratic_coefficients,
)
from designoptpy.point.methods.active_set import (
    ActiveSetOptions,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)
from designoptpy.point.methods.simplex import SimplexOptions
from designoptpy.point.problem import Bounds
from designoptpy.point.program_models import QuadraticProgram
from designoptpy.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designoptpy.point.results import LinearProgrammingResult, OptimizationStatus


def test_affine_recovery_returns_every_output_column() -> None:
    """Affine recovery returns both objective columns in their original order."""

    def function(points: FloatArray) -> FloatArray:
        """Return 2*x + 3*y + 5 and -x + 4*y + 6 as two columns."""
        return points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]

    # Unit probes isolate the slopes (2, 3) and (-1, 4); the origin gives the constants.
    coefficients = extract_affine_coefficients(function, 2)
    assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]])
    assert_allclose(coefficients.constant, [5.0, 6.0])


def test_affine_recovery_with_129_variables() -> None:
    """Affine recovery returns every slope of a 129-variable objective."""
    slopes = 0.5 * np.arange(1.0, 130.0) - 30.0

    def function(points: FloatArray) -> FloatArray:
        """Return the 129-coordinate affine response with the constant 7.25."""
        return points @ slopes + 7.25

    coefficients = extract_affine_coefficients(function, 129)
    # Each unit probe differs from the origin probe by one slope; rounding stays near 1e-14.
    assert_allclose(coefficients.linear, [slopes], rtol=0.0, atol=1e-12)
    assert_allclose(coefficients.constant, [7.25], rtol=0.0, atol=1e-12)


def test_quadratic_recovery_returns_symmetric_cross_terms() -> None:
    """Quadratic recovery returns the symmetric matrix without doubled or lost cross terms."""
    matrix = np.array([[2.0, 0.75], [0.75, -1.0]])

    def function(points: FloatArray) -> FloatArray:
        """Return x.T Q x + (3, 4).T x + 5 for each row."""
        return np.einsum("ni,ij,nj->n", points, matrix, points) + points @ [3.0, 4.0] + 5.0

    coefficients = extract_quadratic_coefficients(function, 2)
    # The cross coefficient of x.T Q x is twice the symmetric off-diagonal entry 0.75.
    assert_allclose(coefficients.quadratic[0], matrix)
    assert_allclose(coefficients.linear[0], [3.0, 4.0])
    assert_allclose(coefficients.constant, [5.0])


def test_physical_domain_affine_and_quadratic_coefficients() -> None:
    """Bounded probes recover the coefficients in physical design coordinates."""
    bounds = Bounds([2.0, 4.0], [3.0, 6.0])
    controls = CoefficientProbeOptions(bounds=bounds, batch_size=2, retain_probes=False)

    def affine(points: FloatArray) -> FloatArray:
        """Return 2*x1 - 3*x2 + 7 and assert that each probe is in the bounds."""
        assert np.all(bounds.contains(points))
        return 2 * points[:, 0] - 3 * points[:, 1] + 7

    def quadratic(points: FloatArray) -> FloatArray:
        """Return the literal quadratic and assert that each probe is in the bounds."""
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
    # The cross coefficient 2 of x1 * x2 gives both symmetric Q entries the value 1.
    np.testing.assert_allclose(model.quadratic, [[[1, 1], [1, 3]]], atol=1e-10)
    np.testing.assert_allclose(model.linear, [[4, -5]], atol=1e-9)
    np.testing.assert_allclose(model.constant, [6], atol=1e-9)


def test_one_point_probe_batch_reads_a_vector_as_one_output_row() -> None:
    """A vector returned for a one-row batch is one sample row with two output columns."""

    def function(points: FloatArray) -> FloatArray:
        """Return two affine outputs, as a vector when the batch has one row."""
        values = points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]
        return values[0] if points.shape[0] == 1 else values

    coefficients = extract_affine_coefficients(
        function, 2, probe_options=CoefficientProbeOptions(batch_size=1)
    )
    # Unit probes about the origin difference exact affine values; rounding stays near 1e-15.
    assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]], rtol=0.0, atol=1e-12)
    assert_allclose(coefficients.constant, [5.0, 6.0], rtol=0.0, atol=1e-12)


def test_empty_vector_output_is_a_group_without_columns() -> None:
    """An empty output vector gives one affine group with zero rows and three columns."""
    coefficients = extract_affine_coefficients(lambda points: [], 3)
    assert not isinstance(coefficients, tuple)
    assert coefficients.linear.shape == (0, 3)
    assert coefficients.constant.shape == (0,)


def test_empty_function_returns_typed_empty_coefficients() -> None:
    """Absent callbacks give empty affine and quadratic coefficients of the declared width."""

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
    """A change of output width or group count between batches raises a ValueError."""

    def function(batch: FloatArray) -> FloatArray | tuple[FloatArray, ...]:
        """Change the output width or group count for designs at or above 0.5."""
        if change == "width":
            return np.ones((len(batch), 1 if batch[0, 0] < 0.5 else 2))
        return (batch[:, 0],) if batch[0, 0] < 0.5 else (batch[:, 0], batch[:, 0] ** 2)

    # One row per batch sends the probes x = 0 and x = 1 to separate callback calls.
    with pytest.raises(ValueError, match=change):
        extract_affine_coefficients(
            function, 1, probe_options=CoefficientProbeOptions(batch_size=1)
        )


@pytest.mark.parametrize("extract", [extract_affine_coefficients, extract_quadratic_coefficients])
def test_materially_rounded_probe_offsets_raise_before_any_callback(
    extract: Callable[..., AffineCoefficients | tuple[AffineCoefficients, ...]],
) -> None:
    """A probe offset that rounding changes materially raises before any callback runs."""
    calls: list[int] = []

    def function(points: FloatArray) -> FloatArray:
        """Record each batch and return the first coordinate."""
        calls.append(len(points))
        return points[:, 0]

    # Center 1e16 with scale 3 stores the probe 1e16 + 4, an offset of 4/3 scales.
    # Division by the nominal offset 3 would give f(x) = x the slope 4/3.
    with pytest.raises(ValueError, match="rounding materially changed probe spacing"):
        extract(function, 1, probe_options=CoefficientProbeOptions(center=[1e16], scale=[3.0]))
    assert calls == []


@pytest.mark.parametrize("extract", [extract_affine_coefficients, extract_quadratic_coefficients])
def test_constant_beyond_probe_resolution_returns_its_model_with_a_warning(
    extract: Callable[..., AffineCoefficients | tuple[AffineCoefficients, ...]],
) -> None:
    """A constant beyond the probe resolution returns its model with a RuntimeWarning."""
    # The value spacing at 1e20 is 16384, so no slope below 16384 changes a probe value.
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
    """Quadratic recovery returns a finite symmetric model or raises a ValueError."""
    # 1e308: the diagonal difference subtracts the center first, so it stays finite.
    # (x / 1e-200)**2: the curvature 1e400 is not representable.
    # 1e-250 * x1 * x2: 5e-251 / 1e100 underflows, so the pair would differ (5e-251, 0).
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
    """Tuple inequality groups keep separate rows when each callback receives one design."""

    def inequality(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the groups x - 0.8 and -x, and reject batches above one row."""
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
    """Adapter evaluations copy caller lists and keep rows as samples, not output groups."""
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


def test_retained_probes_keep_each_batch_as_the_callback_received_it() -> None:
    """Retained probe rows do not alias callback inputs that a later callback overwrites."""
    received: list[FloatArray] = []

    def identity(points: FloatArray) -> FloatArray:
        """Return the first coordinate and overwrite the input of the previous call."""
        if received:
            received[-1][...] = 99.0
        received.append(points)
        return points[:, 0].copy()

    # Probes 0 and 1 go in separate batches; each call fills the previous input with 99.
    model = extract_affine_coefficients(
        identity, 1, probe_options=CoefficientProbeOptions(batch_size=1)
    )
    assert model.evaluation is not None
    np.testing.assert_array_equal(model.evaluation.points, [[0.0], [1.0]])
    np.testing.assert_allclose(model.linear, [[1.0]], atol=1e-12)
    np.testing.assert_allclose(model.constant, [0.0], atol=1e-12)


def test_evaluation_trace_and_route_specific_adapters_are_retained() -> None:
    """Objective and constraint routes keep separate traces and metadata, with frozen arrays."""

    calls: list[str] = []

    def objective_adapter(
        function: Callable[[FloatArray], FloatArray],
        points: FloatArray,
    ) -> FunctionEvaluation:
        """Evaluate objective probes and attach objective-route metadata."""
        calls.append("objective")
        return FunctionEvaluation(function(points), {"route": "objective"})

    def constraint_adapter(
        function: Callable[[FloatArray], FloatArray],
        points: FloatArray,
    ) -> FunctionEvaluation:
        """Evaluate constraint probes and attach constraint-route metadata."""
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
    """Program extraction returns standard-form coefficients and rejects a cubic objective."""

    coefficients = extract_program_coefficients(
        lambda points: points[:, 0] ** 2 + points[:, 0] * points[:, 1] + 3.0,
        lambda points: np.column_stack((points[:, 0] - 2.0, -points[:, 1] - 1.0)),
        [lambda points: points[:, 0] + points[:, 1] - 4.0],
        2,
        programming="quadratic",
    )
    assert coefficients.quadratic is not None
    # The standard objective is 0.5 x.T H x + c.T x + k, so H doubles the square term.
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
    """Affine validation rejects curvature hidden under a large constant offset."""
    # The probe scale 10 exceeds the value spacing 2 at 1e16, so recovery resolves the slope.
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
    """A large constant does not hide a wrong objective degree from validation."""
    solver = optimization_quadratic_programming if quadratic else optimization_linear_programming
    # Only the quadratic program takes a start design.
    start = ([0.0],) if quadratic else ()

    def objective(points: FloatArray) -> FloatArray:
        """Return 1e10 plus the shifted polynomial of the selected power."""
        return 1e10 + (points[:, 0] - 0.25) ** power

    # A linear model cannot fit (x - 0.25)**2; a quadratic model cannot fit (x - 0.25)**4.
    if not accepted:
        with pytest.raises(ValueError, match="polynomial degree"):
            solver(objective, *start, [-1.0], [1.0])
        return
    result = solver(objective, *start, [-1.0], [1.0])
    assert result.success
    assert_allclose(result.point, [0.25], atol=1e-7, rtol=0.0)


def test_large_constant_cannot_hide_a_nonlinear_constraint() -> None:
    """Constraint validation rejects 1e10 + x**2 as nonaffine despite the large constant."""
    # Recovery at x = 0 and 1 gives 1e10 + x. Its error of at most 1.3 is below the level
    # tolerance near 100, but far above the change tolerance near 5e-6.
    with pytest.raises(ValueError, match="inequality constraint is not affine"):
        extract_program_coefficients(
            lambda points: points[:, 0],
            lambda points: 1e10 + points[:, 0] ** 2,
            None,
            1,
            probe_options=CoefficientProbeOptions(bounds=Bounds([-1.0], [1.0])),
        )


def test_large_constant_affine_model_keeps_analytic_endpoint() -> None:
    """Rounding near a large constant does not reject a valid slope over a wide domain."""
    # Over the width 1000, the slope changes the value by 1000; the value spacing is near 2.
    result = optimization_linear_programming(lambda points: 1e16 - points[:, 0], [0.0], [1000.0])
    assert result.success
    assert_allclose(result.point, [1000.0], atol=1e-7, rtol=0.0)
    assert_allclose(result.objective_value - 1e16, -1000.0, atol=2.0, rtol=0.0)


def test_callback_lp_reaches_the_vertex_of_a_small_slope_with_simplex_evidence() -> None:
    """The callback LP keeps the slope -1e-8 and pivots to the vertex x = 1."""
    # HiGHS treats this reduced cost as zero under its absolute tolerance 1e-7.
    result = optimization_linear_programming(
        lambda points: -1e-8 * points[:, 0],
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
    """The final callback check gives INFEASIBLE when the true constraint rejects a candidate."""
    solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
    # The two probes see c(x) = 0.1 - (x - 1)**2 as x <= 0.8, but the true c(0.8) is 0.06.
    start = ([0.5],) if quadratic else ()
    result = solve(
        (lambda x: (x[:, 0] - 2.0) ** 2) if quadratic else (lambda x: -x[:, 0]),
        *start,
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
    # The final check adds one constraint row to the two recovery probes.
    assert result.counts.constraints == 3


@pytest.mark.parametrize("validate", [False, True])
def test_zero_model_validation_tolerance_is_rejected_before_any_callback(validate: bool) -> None:
    """A zero validation tolerance raises before any callback, also with validation disabled."""
    calls = {"rows": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count callback rows and return about -0.3 * x."""
        calls["rows"] += len(points)
        return -0.1 * points[:, 0] - 0.2 * points[:, 0]

    for solve, start in (
        (optimization_linear_programming, ()),
        (optimization_quadratic_programming, ([0.5],)),
    ):
        with pytest.raises(ValueError, match="validation_tolerance"):
            solve(
                objective,
                *start,
                [0.0],
                [1.0],
                validate_model=validate,
                validation_tolerance=0.0,
            )
    with pytest.raises(ValueError, match="tolerance"):
        extract_program_coefficients(objective, None, None, 1, validate=validate, tolerance=0.0)
    assert calls["rows"] == 0


def test_wrong_options_type_is_rejected_before_any_callback() -> None:
    """Both wrappers and the direct active-set solver reject a wrong options type with TypeError."""

    def forbidden(points: FloatArray) -> FloatArray:
        """Fail when invalid options reach a callback."""
        raise RuntimeError("callback reached")

    with pytest.raises(TypeError, match="options must be SimplexOptions"):
        optimization_linear_programming(
            forbidden,
            [0.0],
            [1.0],
            options=ActiveSetOptions(),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="options must be ActiveSetOptions"):
        optimization_quadratic_programming(
            forbidden,
            [0.5],
            [0.0],
            [1.0],
            options=SimplexOptions(),  # type: ignore[arg-type]
        )
    program = QuadraticProgram(np.eye(1), np.zeros(1), 0.0, Bounds([0.0], [1.0]))
    with pytest.raises(TypeError, match="options must be ActiveSetOptions"):
        solve_quadratic_program(program, [0.5], options=SimplexOptions())  # type: ignore[arg-type]


def test_numeric_affine_validation_rejects_a_deliberate_nonpolynomial_callback() -> None:
    """Independent validation rejects a sine callback given as an affine objective."""
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: np.sin(x[:, 0]), [0.0], [2.0])


def test_callable_programs_support_absent_constraints_and_reject_nonmatching_models() -> None:
    """Bound-only callback programs solve, and a cubic objective fails the affine check."""
    linear = optimization_linear_programming(lambda x: x[:, 0], [0.0], [1.0])
    quadratic = optimization_quadratic_programming(
        lambda x: (x[:, 0] - 0.25) ** 2, [0.5], [0.0], [1.0]
    )
    assert linear.success and quadratic.success
    np.testing.assert_allclose(linear.point, [0.0], atol=1e-8)
    np.testing.assert_allclose(quadratic.point, [0.25], atol=1e-8)
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: -(x[:, 0] ** 3), [0.0], [2.0])


@pytest.mark.parametrize("quadratic", [False, True])
def test_low_level_validation_honors_objective_constraint_and_adapter_row_caps(
    quadratic: bool,
) -> None:
    """Recovery and validation honor the one-row cap of the callbacks and the adapter."""
    bounds = Bounds([0.0], [1.0])

    def objective(batch: FloatArray) -> FloatArray:
        """Return x + 5 or (x - 0.25)**2; reject batches above one row or outside [0, 1]."""
        if len(batch) > 1 or not np.all(bounds.contains(batch)):
            raise ValueError("callback row cap or domain")
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def inequality(batch: FloatArray) -> FloatArray:
        """Return x - 0.8 and -x as two columns; reject batches above one row."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return np.column_stack((batch[:, 0] - 0.8, -batch[:, 0]))

    def equality(batch: FloatArray) -> FloatArray:
        """Return x - 0.5; reject batches above one row."""
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return batch[:, 0] - 0.5

    def adapter(
        function: Callable[[FloatArray], FloatArray], batch: FloatArray
    ) -> FunctionEvaluation:
        """Wrap the callback values; reject batches above one row."""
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
    """Solve a scalar program on [0, 1] with callbacks that count rows and enforce the cap.

    Parameters
    ----------
    quadratic : bool
        Minimize (x - 0.25)**2 when true; otherwise minimize x + 5.
    constrained : bool
        Add the constraints x <= 0.8 and x = 0.5.
    observed : dict[str, int]
        Counters for the objective and constraint callback rows.
    """

    def objective(batch: FloatArray) -> FloatArray:
        """Count objective rows and return x + 5 or (x - 0.25)**2."""
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["objective"] += len(batch)
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def constraints(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count constraint rows and return the residuals of x <= 0.8 and x = 0.5."""
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["constraints"] += len(batch)
        return batch[:, 0] - 0.8, batch[:, 0] - 0.5

    solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
    start = ([0.5],) if quadratic else ()
    return solve(
        objective,
        *start,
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
    """Reported counts include every recovery, validation, and final-check callback row."""
    observed = {"objective": 0, "constraints": 0}
    baseline = _counted_wrapper(
        quadratic, constrained, validate, observed, CoefficientProbeOptions(batch_size=1)
    )
    # The equality fixes x = 0.5; otherwise the minimum is 0.25 or the lower bound 0.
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
    """Callback programs probe only inside the bounds and count every model row and batch."""
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and batches and return (x - 20)**2 or -x."""
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 20.0) ** 2 if quadratic else -points[:, 0]

    def constraint(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count constraint rows and batches and return x <= 18 with no equalities."""
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["constraints"] += len(points)
        batches["constraints"] += 1
        return points[:, :1] - 18.0, np.empty((len(points), 0))

    # The active bound x <= 18 fixes the optimum of both -x and (x - 20)**2 on [10, 20].
    function = optimization_quadratic_programming if quadratic else optimization_linear_programming
    start = ([15.0],) if quadratic else ()
    result = function(objective, *start, [10.0], [20.0], constraint, validate_model=validate)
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
    """Callback LP and QP solve analytic problems, and the QP keeps no disabled history."""

    linear = optimization_linear_programming(
        lambda points: points[:, 0],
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
        options=ActiveSetOptions(retain_history=False),
    )
    assert quadratic.point[0] == pytest.approx(1.5, abs=5e-8)
    assert quadratic.n_iterations > 0
    assert quadratic.history == ()


_INFINITE_PLANE = Bounds([-np.inf, -np.inf], [np.inf, np.inf])


@pytest.mark.parametrize("quadratic", [False, True])
@pytest.mark.parametrize(
    ("bounds", "center", "scale", "free", "domain"),
    [
        (
            Bounds([2.0, 0.0], [2.0, 4.0]),
            [2.0, 2.0],
            [0.0, 2.0],
            [1],
            Bounds([2.0, 0.0], [2.0, 4.0]),
        ),
        (None, [0.0, 0.0], [1.0, 1.0], [0, 1], _INFINITE_PLANE),
    ],
)
def test_recovered_models_report_their_probe_geometry(
    quadratic: bool,
    bounds: Bounds | None,
    center: list[float],
    scale: list[float],
    free: list[int],
    domain: Bounds,
) -> None:
    """Each recovered model reports the probe geometry that reproduces its probes."""

    def function(points: FloatArray) -> FloatArray:
        """Return the affine or quadratic test polynomial inside the declared domain."""
        assert np.all(domain.contains(points))
        first, second = points[:, 0], points[:, 1]
        if quadratic:
            return first**2 + first * second + second**2
        return 3.0 * first + 2.0 * second + 7.0

    # [0, 4] gives the center 2 and the half width 2; equal first bounds give the step 0.
    # Without bounds, the probes use the origin, unit steps, and an infinite domain.
    extract = extract_quadratic_coefficients if quadratic else extract_affine_coefficients
    model = extract(function, 2, probe_options=CoefficientProbeOptions(bounds=bounds))
    assert isinstance(model, AffineCoefficients)
    geometry = model.geometry
    assert isinstance(geometry, ProbeGeometry)
    assert_array_equal(geometry.center, center)
    assert_array_equal(geometry.scale, scale)
    assert geometry.free_coordinates.dtype == np.int64
    assert_array_equal(geometry.free_coordinates, free)
    assert_array_equal(geometry.bounds.lower, domain.lower)
    assert_array_equal(geometry.bounds.upper, domain.upper)
    assert model.evaluation is not None
    assert np.all(geometry.bounds.contains(model.evaluation.points))

    replay = extract(
        function,
        2,
        probe_options=CoefficientProbeOptions(
            bounds=geometry.bounds, center=geometry.center, scale=geometry.scale
        ),
    )
    assert isinstance(replay, type(model))
    assert replay.evaluation is not None
    assert_array_equal(replay.evaluation.points, model.evaluation.points)
    assert replay == model
    absent = extract(None, 2)
    assert isinstance(absent, AffineCoefficients)
    assert absent.geometry is None


@pytest.mark.parametrize(
    ("quadratic", "n_dimension", "bounds", "cap", "required", "accepted"),
    [
        (True, 2, None, 5, 6, False),
        (True, 2, None, 6, 6, True),
        (True, 2, None, None, 6, True),
        (False, 2, Bounds([2.0, 0.0], [2.0, 4.0]), 2, 2, True),
        (True, 2, Bounds([2.0, 0.0], [2.0, 4.0]), 2, 3, False),
        (False, 1, None, 0, 2, False),
    ],
)
def test_max_evaluations_rejects_a_recovery_before_any_callback(
    quadratic: bool,
    n_dimension: int,
    bounds: Bounds | None,
    cap: int | None,
    required: int,
    accepted: bool,
) -> None:
    """A row cap below the planned probe rows raises before the callback receives any row."""
    received: list[int] = []

    def function(points: FloatArray) -> FloatArray:
        """Record the rows of each batch and return two columns."""
        received.append(len(points))
        return np.column_stack((points.sum(axis=1), points[:, 0]))

    extract = extract_quadratic_coefficients if quadratic else extract_affine_coefficients
    # Rows are n_free + 1 (affine) or (n_free + 1)(n_free + 2)/2 (quadratic). A cap on
    # batches (3 for 6 rows) would accept 5; a cap on row-column products (12) would reject 6.
    options = CoefficientProbeOptions(bounds=bounds, batch_size=2, max_evaluations=cap)
    if not accepted:
        message = (
            f"coefficient recovery needs {required} probe rows, which exceeds "
            f"max_evaluations ({cap})"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            extract(function, n_dimension, probe_options=options)
        assert received == []
    else:
        extract(function, n_dimension, probe_options=options)
        assert sum(received) == required
    # An absent callback returns the empty model before the cap check, also for the cap 0.
    empty = extract(None, n_dimension, probe_options=CoefficientProbeOptions(max_evaluations=0))
    assert isinstance(empty, AffineCoefficients)
    assert empty.constant.shape == (0,)
    assert empty.geometry is None


@pytest.mark.parametrize(
    ("value", "error", "stored"),
    [
        (True, TypeError, None),
        (2.0, TypeError, None),
        ("3", TypeError, None),
        (-1, ValueError, None),
        (None, None, None),
        (0, None, 0),
        (np.int64(7), None, 7),
    ],
)
def test_max_evaluations_accepts_only_a_nonnegative_integer_or_none(
    value: object, error: type[Exception] | None, stored: int | None
) -> None:
    """The row cap accepts only None or a nonnegative integer and stores a built-in int."""
    if error is not None:
        with pytest.raises(error, match="max_evaluations"):
            CoefficientProbeOptions(max_evaluations=value)  # type: ignore[arg-type]
        return
    options = CoefficientProbeOptions(max_evaluations=value)  # type: ignore[arg-type]
    assert options.max_evaluations == stored
    assert options.max_evaluations is None or type(options.max_evaluations) is int


@pytest.mark.parametrize(
    "route",
    [
        "extract_program_coefficients",
        "optimization_linear_programming",
        "optimization_quadratic_programming",
    ],
)
@pytest.mark.parametrize("validate", [False, True])
def test_program_routes_check_the_validation_rows_before_any_callback(
    route: str, validate: bool
) -> None:
    """A cap below the four validation rows raises before any callback when validating."""
    rows = {"objective": 0}
    quadratic = route == "optimization_quadratic_programming"

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and return x + 5 or (x - 0.25)**2."""
        rows["objective"] += len(points)
        return (points[:, 0] - 0.25) ** 2 if quadratic else points[:, 0] + 5.0

    # Recovery needs 2 (affine) or 3 (quadratic) rows and fits the cap 3; validation needs 4.
    probes = CoefficientProbeOptions(bounds=Bounds([0.0], [1.0]), max_evaluations=3)

    def run() -> None:
        """Call the selected program function with the capped probe options."""
        if route == "extract_program_coefficients":
            extract_program_coefficients(
                objective, None, None, 1, validate=validate, probe_options=probes
            )
            return
        solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
        start = ([0.5],) if quadratic else ()
        solve(objective, *start, [0.0], [1.0], validate_model=validate, probe_options=probes)

    if validate:
        message = "coefficient validation needs 4 rows, which exceeds max_evaluations (3)"
        with pytest.raises(ValueError, match=re.escape(message)):
            run()
        assert rows["objective"] == 0
        return
    run()
    assert rows["objective"] == (3 if quadratic else 2)
