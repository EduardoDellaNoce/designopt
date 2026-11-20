# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check coefficient recovery from callbacks and the callback linear and quadratic program solvers.

Analytic polynomials give known constants, linear terms, and symmetric cross terms.
Independent validation samples compare variations, so a large constant cannot hide a wrong degree.
Callbacks receive bounded batches inside their domain. Reported counts include every callback row.
Rounded probe offsets raise before a callback runs. Recovered models are finite and symmetric, or
extraction raises; a dependence below the response resolution gives a warning.
Recovered models report the probe geometry that produced them. A row cap below the planned rows
raises before any callback runs.

Here, feasible means that the configured optimization constraints are satisfied.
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
from designoptpy.point.methods.active_set import ActiveSetOptions, QuadraticProgrammingResult
from designoptpy.point.methods.simplex import SimplexOptions
from designoptpy.point.problem import Bounds
from designoptpy.point.programming import (
    optimization_linear_programming,
    optimization_quadratic_programming,
)
from designoptpy.point.results import LinearProgrammingResult, OptimizationStatus


def test_affine_recovery_returns_every_output_column() -> None:
    """Recover both affine objective columns in their original order.

    Regression: Affine recovery must not drop or transpose objective columns.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Unit probes recover slopes (2, 3) and (-1, 4), with constants five and six.

    Each unit probe isolates one slope; subtracting the origin response gives the stated
    coefficient rows.
    """

    def function(points: FloatArray) -> FloatArray:
        """Return two affine columns with known slopes and offsets.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]``.

        Notes
        -----
        The columns are 2*x + 3*y + 5 and -x + 4*y + 6.
        """
        return points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]

    coefficients = extract_affine_coefficients(function, 2)
    assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]])
    assert_allclose(coefficients.constant, [5.0, 6.0])


def test_affine_recovery_with_129_variables() -> None:
    """Recover every slope of a 129-variable affine objective.

    Regression: Affine recovery must not impose an accidental 128-variable limit.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each unit probe changes the output by one slope; the origin gives constant 7.25.

    The 129 unit probes isolate all 129 slopes, including the final coordinate.
    """
    slopes = 0.5 * np.arange(1.0, 130.0) - 30.0

    def function(points: FloatArray) -> FloatArray:
        """Return the known 129-coordinate affine response.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points @ slopes + 7.25``.

        Notes
        -----
        The response is the dot product with the captured slope vector plus 7.25.
        """
        return points @ slopes + 7.25

    coefficients = extract_affine_coefficients(function, 129)
    # Each unit probe differs from the origin probe by one slope; rounding stays near 1e-14.
    assert_allclose(coefficients.linear, [slopes], rtol=0.0, atol=1e-12)
    assert_allclose(coefficients.constant, [7.25], rtol=0.0, atol=1e-12)


def test_quadratic_recovery_returns_symmetric_cross_terms() -> None:
    """Recover the symmetric quadratic matrix, linear vector, and constant.

    Regression: Quadratic recovery must not double cross terms or lose symmetric coupling.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The literal two-variable polynomial defines the expected coefficients independently of
    the recovery stencil.

    The cross coefficient in x.T Q x is twice the symmetric off-diagonal entry.
    """
    matrix = np.array([[2.0, 0.75], [0.75, -1.0]])

    def function(points: FloatArray) -> FloatArray:
        """Evaluate the captured symmetric quadratic and its linear and constant terms.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.einsum('ni,ij,nj->n', points, matrix, points) + points @ [3.0,
            4.0] + 5.0``.

        Notes
        -----
        Each row gives x.T Q x + (3, 4).T x + 5, using the captured two-by-two matrix.
        """
        return np.einsum("ni,ij,nj->n", points, matrix, points) + points @ [3.0, 4.0] + 5.0

    coefficients = extract_quadratic_coefficients(function, 2)
    assert_allclose(coefficients.quadratic[0], matrix)
    assert_allclose(coefficients.linear[0], [3.0, 4.0])
    assert_allclose(coefficients.constant, [5.0])


def test_physical_domain_affine_and_quadratic_coefficients() -> None:
    """Restricted callbacks recover literal models in original coordinates.

    Regression: Probe scaling must not change coefficients expressed in physical design coordinates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Changing the probe origin and scale changes the stencil, while the literal polynomial in
    physical coordinates stays fixed.
    """
    bounds = Bounds([2.0, 4.0], [3.0, 6.0])
    controls = CoefficientProbeOptions(bounds=bounds, batch_size=2, retain_probes=False)

    def affine(points: FloatArray) -> FloatArray:
        """Evaluate a literal affine (linear terms plus a constant) model only within its physical
        box.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``2 * points[:, 0] - 3 * points[:, 1] + 7``.

        Notes
        -----
        The physical box is [2, 3] by [4, 6]. The exact slopes are (2, -3) with constant seven.
        """
        assert np.all(bounds.contains(points))
        return 2 * points[:, 0] - 3 * points[:, 1] + 7

    def quadratic(points: FloatArray) -> FloatArray:
        """Evaluate a literal quadratic model only within its physical box.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result. The values are ``points[:, 0] ** 2 + 2 * points[:, 0] *
            points[:, 1] + 3 * points[:, 1] ** 2 + 4 * points[:, 0] - 5 * points[:, 1] + 6``.

        Notes
        -----
        The same physical box bounds every probe. In x.T Q x, the cross coefficient two gives
        both symmetric Q entries one.
        """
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
    """Recover two output columns from callbacks that return vectors for one-row batches.

    Regression: A one-row vector response must not be mistaken for multiple sample rows.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The callback squeezes only the sample axis; the two output columns remain distinct.

    With one submitted design, the vector indexes objective columns and remains one sample
    row.
    """

    def function(points: FloatArray) -> FloatArray:
        """Return two affine outputs, squeezing the sample axis only for a single design.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``values[0] if points.shape[0] == 1 else values``.

        Notes
        -----
        A one-row response is a length-two vector; multiple rows form a two-column matrix.
        """
        values = points @ np.array([[2.0, -1.0], [3.0, 4.0]]) + [5.0, 6.0]
        return values[0] if points.shape[0] == 1 else values

    coefficients = extract_affine_coefficients(
        function, 2, probe_options=CoefficientProbeOptions(batch_size=1)
    )
    # Unit probes about the origin difference exact affine values; rounding stays near 1e-15.
    assert_allclose(coefficients.linear, [[2.0, 3.0], [-1.0, 4.0]], rtol=0.0, atol=1e-12)
    assert_allclose(coefficients.constant, [5.0, 6.0], rtol=0.0, atol=1e-12)


def test_empty_vector_output_is_a_group_without_columns() -> None:
    """Recover one empty affine output group for a three-variable callback.

    Regression: An empty output vector must not become multiple groups or a nonempty objective.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    An empty vector has no output columns; its coefficient matrix still has three variable
    columns.

    Zero output columns give a coefficient matrix with zero rows and the declared variable
    width.
    """
    coefficients = extract_affine_coefficients(lambda points: [], 3)
    assert not isinstance(coefficients, tuple)
    assert coefficients.linear.shape == (0, 3)
    assert coefficients.constant.shape == (0,)


def test_empty_function_returns_typed_empty_coefficients() -> None:
    """Absent coefficient callbacks produce empty typed records.

    Regression: Absent callbacks must retain typed empty affine and quadratic coefficient shapes.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A model with no output columns still carries the declared number of design variables.
    """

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

    Regression: Changing callback group count or width must not silently combine incompatible
    batches.

    Parameters
    ----------
    change : str
        Output-schema mutation to simulate: changed column width or changed group count.
        Cases: ``'width'``, ``'groups'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With one row per batch, the probes at x = 0 and x = 1 reach the callback separately.
    """

    def function(batch: FloatArray) -> FloatArray | tuple[FloatArray, ...]:
        """Change the requested part of the output schema for designs at or above 0.5.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        FloatArray | tuple[FloatArray, ...]
            A one- or two-column matrix for changed width, or a one- or two-array tuple for
            changed group count.

        Notes
        -----
        The captured change selects a changed width or tuple length across x = 0.5; one-row
        batches expose the incompatible schemas.
        """
        if change == "width":
            return np.ones((len(batch), 1 if batch[0, 0] < 0.5 else 2))
        return (batch[:, 0],) if batch[0, 0] < 0.5 else (batch[:, 0], batch[:, 0] ** 2)

    with pytest.raises(ValueError, match=change):
        extract_affine_coefficients(
            function, 1, probe_options=CoefficientProbeOptions(batch_size=1)
        )


@pytest.mark.parametrize("extract", [extract_affine_coefficients, extract_quadratic_coefficients])
def test_materially_rounded_probe_offsets_raise_before_any_callback(
    extract: Callable[..., AffineCoefficients | tuple[AffineCoefficients, ...]],
) -> None:
    """Center 1e16 with scale 3 stores the probe 1e16 + 4, a realized offset of 4/3 scales.

    Regression: Rounded probe locations must not produce coefficients using unrealized nominal
    offsets.

    Parameters
    ----------
    extract : Callable[..., AffineCoefficients | tuple[AffineCoefficients, ...]]
        Affine or quadratic coefficient extractor exercised by this parametrized case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Recovery divides by the nominal offset 3, so f(x) = x would get the slope 4/3. The
    offset differs from one scale by far more than 1e-6, so extraction raises before any
    callback.
    """
    calls: list[int] = []

    def function(points: FloatArray) -> FloatArray:
        """Record each submitted batch and return the identity response.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points[:, 0]``.

        Notes
        -----
        This identity callback exposes any accidental evaluation. The invalid geometry must
        raise before the captured call log changes.
        """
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

    Regression: Unresolved constant responses must warn without rejecting a finite constant model.

    Parameters
    ----------
    extract : Callable[..., AffineCoefficients | tuple[AffineCoefficients, ...]]
        Affine or quadratic coefficient extractor exercised by this parametrized case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A slope below 16384 cannot change a probe value, so the zero slope is exact or
    unresolved. Extraction returns the model with a RuntimeWarning instead of raising.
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

    Regression: Finite probes must not yield nonfinite or asymmetric recovered coefficients.

    Parameters
    ----------
    function : Callable[[FloatArray], FloatArray]
        Vectorized numerical callback evaluated on sample-major design rows.
    scale : list[float]
        Numerical scale selected by the parametrization for the controlled model or data.
    error : str | None
        Expected ValueError message pattern; None selects the accepted branch.
        Cases: ``None``, ``'leaves the float64 range'``, ``'underflows'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The constant 1e308 has finite coefficients, because the diagonal difference subtracts
    the center value before the two probe values are added. Its value spacing exceeds the
    probe scale, so it also warns. The curvature 1e400 of (x / 1e-200)**2 is not
    representable. For 1e-250 * x1 * x2 with scales 1e-100 and 1e100, the row division of
    the scaled entry 5e-251 by 1e100 underflows. The two halves of the symmetric pair
    would then differ (5e-251 and 0).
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
    """Two inequality groups keep their rows when every callback receives one design.

    Regression: Bounded batching must not flatten away tuple constraint groups.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The two groups represent x <= 0.8 and x >= 0 and therefore require two separate
    coefficient rows.
    """

    def inequality(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the groups x - 0.8 and -x while enforcing one submitted row.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(batch[:, 0] - 0.8, -batch[:, 0])``.

        Notes
        -----
        At most one scalar design is accepted per call; the returned tuple preserves two
        independent inequality output groups.
        """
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
    """Snapshotting adapter numeric lists does not reinterpret rows as output groups.

    Regression: Adapter snapshots must not alias caller lists or reinterpret samples as output
    groups.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Rows index designs. Owning a copy changes storage ownership without changing row and
    column meaning.
    """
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
    """A callback that changes an earlier input array cannot change the retained probes.

    Regression: Prevent the retained probe rows from aliasing the arrays passed to the
    callback, which a later callback could overwrite.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Affine recovery in one variable probes the center 0 and the point 1, one row per batch.
    The callback keeps each input array and fills the previous one with 99 at its next call.
    Its outputs are correct for each design, so the model is ``x`` with slope 1 and constant
    0. The retained probe rows must be the evaluated designs 0 and 1.
    """
    received: list[FloatArray] = []

    def identity(points: FloatArray) -> FloatArray:
        """Return the first coordinate and overwrite the input of the previous call.

        Parameters
        ----------
        points : FloatArray
            Probe rows, shape (n_rows, 1).

        Returns
        -------
        FloatArray
            The first coordinate of each row, shape (n_rows,).
        """
        if received:
            received[-1][...] = 99.0
        received.append(points)
        return points[:, 0].copy()

    model = extract_affine_coefficients(
        identity, 1, probe_options=CoefficientProbeOptions(batch_size=1)
    )
    assert model.evaluation is not None
    np.testing.assert_array_equal(model.evaluation.points, [[0.0], [1.0]])
    np.testing.assert_allclose(model.linear, [[1.0]], atol=1e-12)
    np.testing.assert_allclose(model.constant, [0.0], atol=1e-12)


def test_evaluation_trace_and_route_specific_adapters_are_retained() -> None:
    """Objective and constraint routes retain separate evaluation records. Each route also
    retains its adapter metadata.

    Regression: Objective and constraint adapters must not lose their separate traces or metadata.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each route records its own evaluation metadata and freezes its coefficient and probe
    arrays.
    """

    calls: list[str] = []

    def objective_adapter(
        function: Callable[[FloatArray], FloatArray],
        points: FloatArray,
    ) -> FunctionEvaluation:
        """Evaluate objective probes and attach objective-route metadata.

        Parameters
        ----------
        function : Callable[[FloatArray], FloatArray]
            Vectorized numerical callback evaluated on sample-major design rows.
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FunctionEvaluation
            Owned callback values and metadata ``{"route": "objective"}``.

        Notes
        -----
        Append the objective route to the captured call log without changing the returned
        values.
        """
        calls.append("objective")
        return FunctionEvaluation(function(points), {"route": "objective"})

    def constraint_adapter(
        function: Callable[[FloatArray], FloatArray],
        points: FloatArray,
    ) -> FunctionEvaluation:
        """Evaluate constraint probes and attach constraint-route metadata.

        Parameters
        ----------
        function : Callable[[FloatArray], FloatArray]
            Vectorized numerical callback evaluated on sample-major design rows.
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FunctionEvaluation
            Owned callback values and metadata ``{"route": "constraint"}``.

        Notes
        -----
        Append the constraint route to the captured call log without changing the returned
        values.
        """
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
    """Numeric callbacks yield coefficients in the standard quadratic-program form.

    Regression: Program extraction must not mix quadratic conventions or accept an unsupported
    polynomial degree.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The standard objective is one-half x.T H x + c.T x + k, so its Hessian doubles diagonal
    square terms.
    """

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

    Regression: A large constant offset must not hide curvature during affine validation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Validation compares variations so a large constant offset cannot conceal a nonlinear
    response. The probe scale 10 exceeds the value spacing 2 of 1e16, so recovery resolves
    the slope and validation rejects the curvature.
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

    Regression: Objective validation must not accept the wrong polynomial degree under a large
    constant.

    Parameters
    ----------
    quadratic : bool
        Use the quadratic objective or solver when true; otherwise use the affine case.
        Cases: ``False``, ``True``.
    power : int
        Exponent of the shifted polynomial used to expose its true degree. Cases: ``2``,
        ``4``.
    accepted : bool
        Whether the selected objective degree matches the requested model family. Cases:
        ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A linear model cannot fit (x - 0.25)**2 and a quadratic model cannot fit (x - 0.25)**4.
    A quadratic model fits (x - 0.25)**2, whose bounded minimum is x = 0.25.
    """
    solver = optimization_quadratic_programming if quadratic else optimization_linear_programming

    def objective(points: FloatArray) -> FloatArray:
        """Add a large constant to a shifted polynomial of the selected degree.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``10000000000.0 + (points[:, 0] - 0.25) ** power``.

        Notes
        -----
        The captured power is two or four. Subtracting the large constant between validation
        samples reveals the polynomial variation.
        """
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

    Regression: Constraint validation must not hide nonlinearity beneath a large constant.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Recovery at x = 0 and x = 1 gives the model 1e10 + x. At the validation designs, its
    error is at most 1.3, below the level tolerance of about 100 for values near 1e10. The
    change tolerance is about 5e-6, so the change comparison rejects the curvature.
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
    """Callback rounding at a large constant does not reject a valid wide-domain slope.

    Regression: Large-offset callback rounding must not reject a valid wide-domain affine model.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Over the width 1000, the slope resolves a change of 1000 despite value spacing near two.
    """
    result = optimization_linear_programming(
        lambda points: 1e16 - points[:, 0], [0.0], [0.0], [1000.0]
    )
    assert result.success
    assert_allclose(result.point, [1000.0], atol=1e-7, rtol=0.0)
    assert_allclose(result.objective_value - 1e16, -1000.0, atol=2.0, rtol=0.0)


def test_callback_lp_reaches_the_vertex_of_a_small_slope_with_simplex_evidence() -> None:
    """The dense simplex keeps the slope -1e-8 material, so it moves from x = 0 to x = 1.

    Regression: A small nonzero callback slope must not be discarded before a simplex pivot.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    HiGHS treats this reduced cost as zero under its absolute tolerance 1e-7 and reports the
    start vertex x = 0 as optimal. The callback LP returns every pivot and its Phase II
    status.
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

    Regression: Unvalidated coefficient models must not certify points rejected by the actual
    constraint callback.

    Parameters
    ----------
    quadratic : bool
        Use the quadratic objective or solver when true; otherwise use the affine case.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without model validation the coefficient solver stops at x = 0.8, where the true c is
    0.06. The final callback check rejects that design: INFEASIBLE, not a success, and
    infeasible. It costs one more constraint row than the two recovery probes.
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
    """A zero tolerance would demand bit-exact agreement, so it is an invalid option.

    Regression: Invalid zero validation tolerance must fail before any model row is evaluated.

    Parameters
    ----------
    validate : bool
        Enable independent numerical model validation when true. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A positive tolerance permits floating-point error. Zero instead demands exact bit
    agreement and is invalid even when validation is disabled.
    """
    calls = {"rows": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Count callback rows; the option check must reject the call before any row.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``-0.1 * points[:, 0] - 0.2 * points[:, 0]``.

        Notes
        -----
        The affine response is -0.3*x up to rounding. The captured counter must remain zero
        after option validation rejects tolerance zero.
        """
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
    """Finite independent probes detect a common sine mismatch without claiming proof.

    Regression: Independent validation must reject a sine callback presented as an affine objective.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Finite independent samples detect this mismatch; they do not prove polynomial identity
    for every possible callback.
    """
    with pytest.raises(ValueError, match="objective_function"):
        optimization_linear_programming(lambda x: np.sin(x[:, 0]), [0.5], [0.0], [2.0])


def test_callable_programs_support_absent_constraints_and_reject_nonmatching_models() -> None:
    """Bound-only affine (linear terms plus a constant)/quadratic programs solve while a cubic
    affine claim fails.

    Regression: Bound-only callback programs must solve without constraints and reject a false
    affine cubic claim.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The affine minimum is the lower endpoint; the shifted square has its minimum at 0.25.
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
    """Every callback receives a bounded matrix while the analytic model remains correct.

    Regression: Recovery and validation must honor callback and adapter row caps.

    Parameters
    ----------
    quadratic : bool
        Use the quadratic objective or solver when true; otherwise use the affine case.
        Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A one-row cap changes batching, while exact polynomial coefficients and constraint
    callbacks remain unchanged.
    """
    bounds = Bounds([0.0], [1.0])

    def objective(batch: FloatArray) -> FloatArray:
        """Evaluate a valid model only inside its domain and one-row interface.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        FloatArray
            Numerical result ``(batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0``.

        Notes
        -----
        The domain is [0, 1] and the row cap is one. The affine response is x + 5; the quadratic
        response is (x - 0.25)**2.
        """
        if len(batch) > 1 or not np.all(bounds.contains(batch)):
            raise ValueError("callback row cap or domain")
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def inequality(batch: FloatArray) -> FloatArray:
        """Keep both inequality outputs in the declared one-row interface.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        FloatArray
            Numerical result ``np.column_stack((batch[:, 0] - 0.8, -batch[:, 0]))``.

        Notes
        -----
        One-row calls return two columns, x - 0.8 and -x, which encode 0 <= x <= 0.8.
        """
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return np.column_stack((batch[:, 0] - 0.8, -batch[:, 0]))

    def equality(batch: FloatArray) -> FloatArray:
        """Retain an independent equality callback and its one-row cap.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        FloatArray
            Numerical result ``batch[:, 0] - 0.5``.

        Notes
        -----
        The row cap is one. Residual x - 0.5 fixes the scalar design at 0.5.
        """
        if len(batch) > 1:
            raise ValueError("callback row cap")
        return batch[:, 0] - 0.5

    def adapter(
        function: Callable[[FloatArray], FloatArray], batch: FloatArray
    ) -> FunctionEvaluation:
        """Apply the same row cap when callers supply an evaluation adapter.

        Parameters
        ----------
        function : Callable[[FloatArray], FloatArray]
            Vectorized numerical callback evaluated on sample-major design rows.
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        FunctionEvaluation
            Owned callback values with no metadata.

        Notes
        -----
        The adapter enforces the same one-row limit as the callback and wraps its values without
        changing their layout.
        """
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
    """Solve an analytic scalar problem with independently counted bounded callbacks.

    Parameters
    ----------
    quadratic : bool
        Use the quadratic objective or solver when true; otherwise use the affine case.
    constrained : bool
        Include the combined inequality and equality callback when true.
    validate : bool
        Enable independent numerical model validation when true.
    observed : dict[str, int]
        Mutable local counters updated with the actual callback row counts.
    probes : CoefficientProbeOptions
        Bounded coefficient-probe controls, including the callback batch-size cap.

    Returns
    -------
    LinearProgrammingResult | QuadraticProgrammingResult
        Completed scalar program result with independently observed callback work.

    Notes
    -----
    The scalar domain is [0, 1]. Without constraints, the minimizing coordinates are zero
    for x + 5 and 0.25 for (x - 0.25)**2. Equality fixes the coordinate at 0.5.
    """

    def objective(batch: FloatArray) -> FloatArray:
        """Count submitted model rows and reject a batch above the caller's cap.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        FloatArray
            Numerical result ``(batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0``.

        Notes
        -----
        The captured batch-size cap bounds callback traffic. The callback returns x + 5 or
        (x - 0.25)**2 and increments the objective row counter.
        """
        if len(batch) > probes.batch_size:
            raise ValueError("callback row cap")
        observed["objective"] += len(batch)
        return (batch[:, 0] - 0.25) ** 2 if quadratic else batch[:, 0] + 5.0

    def constraints(batch: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count one combined callback for inequality and equality residuals.

        Parameters
        ----------
        batch : FloatArray
            Sample-major finite probe rows; callback-specific limits are stated in Notes.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(batch[:, 0] - 0.8, batch[:, 0] - 0.5)``.

        Notes
        -----
        The captured cap bounds each call. The tuple encodes x <= 0.8 and x = 0.5 while counting
        one combined callback per row.
        """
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
    """Reported counts include every recovery and validation row of the analytic solve.

    Regression: Reported wrapper counts must include every recovery, validation, and final-check
    row.

    Parameters
    ----------
    quadratic : bool
        Use the quadratic objective or solver when true; otherwise use the affine case.
        Cases: ``False``, ``True``.
    constrained : bool
        Include the combined inequality and equality callback when true. Cases: ``False``,
        ``True``.
    validate : bool
        Enable independent numerical model validation when true. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The observed callback row totals count the complete operation independently of stored
    traces.
    """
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
    """Recovery and independent validation stay bounded and count actual batches/rows.

    Regression: Callback programs must not probe outside physical bounds or omit model work counts.

    Parameters
    ----------
    quadratic : bool
        Use the quadratic objective or solver when true; otherwise use the affine case.
        Cases: ``False``, ``True``.
    validate : bool
        Enable independent numerical model validation when true. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The active bound x <= 18 fixes the optimum for both -x and (x - 20)**2 on [10, 20].
    """
    rows = {"objective": 0, "constraints": 0}
    batches = {"objective": 0, "constraints": 0}

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the selected polynomial and count objective rows and batches inside [10, 20].

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``(points[:, 0] - 20.0) ** 2 if quadratic else -points[:, 0]``.

        Notes
        -----
        Return (x - 20)**2 for the quadratic case and -x for the affine case.
        """
        assert np.all((points >= 10.0) & (points <= 20.0))
        rows["objective"] += len(points)
        batches["objective"] += 1
        return (points[:, 0] - 20.0) ** 2 if quadratic else -points[:, 0]

    def constraint(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count bounded constraint work and return x <= 18 with no equalities.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(points[:, :1] - 18.0, np.empty((len(points), 0)))``.

        Notes
        -----
        Every row must stay inside [10, 20]; the absent equality matrix retains the sample
        count.
        """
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

    Regression: Callback facades must preserve analytic solutions when tableau retention is
    disabled.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The affine inequality gives x >= 1; the unconstrained shifted square minimizes at 1.5.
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
    """Each recovered model reports the center, steps, free coordinates, and domain of its probes.

    Regression: The probe geometry stays private, or the reported geometry differs from the
    probes that the callback received.

    Parameters
    ----------
    quadratic : bool
        Use quadratic recovery when true; otherwise use affine recovery. Cases: ``False``,
        ``True``.
    bounds : Bounds | None
        Probe bounds. Cases: the box ``[2, 2] x [0, 4]`` with a fixed first coordinate, and no
        bounds.
    center, scale : list[float]
        Expected probe center and half-steps.
    free : list[int]
        Expected zero-based indices of the moved coordinates.
    domain : Bounds
        Expected declared domain: the supplied bounds, or infinite bounds without them.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The interval ``[0, 4]`` gives the midpoint 2 and the half width 2. The equal bounds of the
    first coordinate give the step 0, so only coordinate 1 moves. Without bounds, the probes use
    the origin and unit steps, and the domain is infinite. An explicit center and scale take
    precedence over the defaults, so the reported geometry reproduces the same probe rows and
    the same coefficients.
    """

    def function(points: FloatArray) -> FloatArray:
        """Evaluate the affine or quadratic test polynomial inside the declared domain.

        Parameters
        ----------
        points : FloatArray
            Probe rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            ``x1**2 + x1*x2 + x2**2`` for quadratic recovery, else ``3*x1 + 2*x2 + 7``.

        Notes
        -----
        The assertion fails when a probe row leaves the declared domain.
        """
        assert np.all(domain.contains(points))
        first, second = points[:, 0], points[:, 1]
        if quadratic:
            return first**2 + first * second + second**2
        return 3.0 * first + 2.0 * second + 7.0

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
    """A row cap below the planned probe rows raises before the callback receives any row.

    Regression: The cap counts fixed coordinates, counts batches or columns instead of rows, or
    rejects only after callbacks ran.

    Parameters
    ----------
    quadratic : bool
        Use quadratic recovery when true; otherwise use affine recovery.
    n_dimension : int
        Number of design variables.
    bounds : Bounds | None
        Probe bounds; ``[2, 2] x [0, 4]`` fixes the first coordinate.
    cap : int | None
        ``CoefficientProbeOptions.max_evaluations``; None sets no cap.
    required : int
        Probe rows of the recovery: ``n_free + 1`` (affine) or ``(n_free + 1)(n_free + 2)/2``
        (quadratic), where ``n_free`` counts the moved coordinates.
    accepted : bool
        Whether the cap admits the recovery.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The callback returns two columns and receives at most two rows per batch. A cap on batches
    (3 for 6 rows) would accept the cap 5, and a cap on row-column products (12 for 6 rows)
    would reject the cap 6. The fixed coordinate moves in no probe, so it adds no row: the
    affine recovery needs 2 rows and the quadratic recovery 3. An absent callback returns the
    empty model before the cap check, also for the cap 0.
    """
    received: list[int] = []

    def function(points: FloatArray) -> FloatArray:
        """Record the rows of each batch and return two affine columns.

        Parameters
        ----------
        points : FloatArray
            Probe rows, shape (n_rows, n_dimension).

        Returns
        -------
        FloatArray
            The row sums and the first coordinates, shape (n_rows, 2).
        """
        received.append(len(points))
        return np.column_stack((points.sum(axis=1), points[:, 0]))

    extract = extract_quadratic_coefficients if quadratic else extract_affine_coefficients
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
    """The row cap is None or a nonnegative integer, stored as a built-in ``int``.

    Regression: A Boolean or fractional cap silently becomes a count.

    Parameters
    ----------
    value : object
        Candidate ``max_evaluations``.
    error : type[Exception] | None
        Expected exception type, or None for an accepted value.
    stored : int | None
        Expected stored value of an accepted candidate.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``True`` and ``2.0`` are not counts, although Python can compare them with integers. A
    negative count is the right kind of value outside its domain, so it raises ValueError.
    """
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
    """A cap below the four validation rows raises before any callback when validation is on.

    Regression: Validation rows escape the cap, or the cap fails only after recovery callbacks
    ran.

    Parameters
    ----------
    route : str
        Program function under test. Cases: ``'extract_program_coefficients'`` (linear mode),
        ``'optimization_linear_programming'``, ``'optimization_quadratic_programming'``.
    validate : bool
        Enable model validation when true. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    One variable on ``[0, 1]`` and the cap 3. Affine recovery needs 2 rows and quadratic
    recovery 3, so both fit. Validation needs 4 rows, so it raises before the recovery
    callbacks run. Without validation, the objective receives only its recovery rows; no
    constraint callback exists, so no final check row is evaluated.
    """
    rows = {"objective": 0}
    quadratic = route == "optimization_quadratic_programming"

    def objective(points: FloatArray) -> FloatArray:
        """Count objective rows and return an affine or quadratic scalar.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 1).

        Returns
        -------
        FloatArray
            ``(x - 0.25)**2`` for the quadratic route, else ``x + 5``.
        """
        rows["objective"] += len(points)
        return (points[:, 0] - 0.25) ** 2 if quadratic else points[:, 0] + 5.0

    probes = CoefficientProbeOptions(bounds=Bounds([0.0], [1.0]), max_evaluations=3)

    def run() -> None:
        """Call the selected program function with the capped probe options.

        Returns
        -------
        None
            The function discards the result; the test checks only the callback rows.
        """
        if route == "extract_program_coefficients":
            extract_program_coefficients(
                objective, None, None, 1, validate=validate, probe_options=probes
            )
            return
        solve = optimization_quadratic_programming if quadratic else optimization_linear_programming
        solve(objective, [0.5], [0.0], [1.0], validate_model=validate, probe_options=probes)

    if validate:
        message = "coefficient validation needs 4 rows, which exceeds max_evaluations (3)"
        with pytest.raises(ValueError, match=re.escape(message)):
            run()
        assert rows["objective"] == 0
        return
    run()
    assert rows["objective"] == (3 if quadratic else 2)
