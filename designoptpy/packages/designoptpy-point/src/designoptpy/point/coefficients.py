# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Recover affine and quadratic coefficient models from callback values.

Linear and quadratic program solvers need explicit coefficients. This module recovers them from
batched callbacks, so a model can stay written as a function. An affine function is a linear
function plus a constant.

Probes. The extractors evaluate a callback at probe designs ``x = center + z * scale``. The
normalized offsets z are 0 (the center) and +1 for each free coordinate. A quadratic model also
uses -1 for each free coordinate and +1 on both coordinates of each pair. The probe geometry
(:class:`ProbeGeometry`) holds the center, the half-steps ``scale``, and the declared domain. A
coordinate with zero scale is fixed: it keeps its center value and gets zero coefficients,
because the probes cannot identify its effect. Every probe lies inside the declared bounds, so
the callback is never evaluated outside its domain. The extractor solves the interpolation
equations in z and maps the model back to the design coordinates x.

Interpolation, not proof. For a callback that is affine (or quadratic) in the free coordinates,
the probe differences give its exact coefficients, apart from rounding. For any other callback
they give the model that interpolates the probes. Model validation compares the model with the
callback at other designs. Agreement there is evidence, not proof: a polynomial of higher degree
can vanish at every probe and every validation design. For a callback written with arithmetic
operations, :func:`extract_program_coefficients_symbolic` differentiates with SymPy and proves
the degree exactly.

Resolution limit. A probe step changes a callback value only when the change exceeds the
floating-point spacing of the value, ``spacing(|f|)``. A coefficient smaller than
``spacing(|f|) / scale`` cannot change any probe value, so recovery returns zero for it. To
resolve such a dependence, increase the probe scale or subtract a known offset from the
callback.

Output groups. A callback receives design rows, shape (n_samples, n_variables), and returns one
output row per sample, as :func:`designoptpy.core.arrays.as_output_group` defines. A vector with
one entry per sample is one output column. A tuple returned by one callback defines separate
output groups, and each group gets its own model. The callbacks of a sequence contribute
columns to one group. The groups and their widths must not change between probe batches.

Examples
--------
>>> from designoptpy.point.coefficients import extract_affine_coefficients
>>> model = extract_affine_coefficients(lambda x: 3.0 * x[:, 0] - 2.0 * x[:, 1] + 1.0, 2)
>>> model.linear.tolist(), model.constant.tolist()
([[3.0, -2.0]], [1.0])
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_output_group,
    snapshot_value,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import FunctionEvaluation
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import Bounds, _as_real_scalar

if TYPE_CHECKING:
    from sympy import Expr

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]
SymbolicFunction = Callable[[NDArray[np.object_]], object]

# Rows of one model validation: the probe center and three off-center patterns of
# _validation_designs. The row cap max_evaluations compares with this count.
_VALIDATION_ROWS: Final = 4


@dataclass(frozen=True, slots=True, eq=False)
class CoefficientProbeOptions(ImmutableArrayRecord):
    """Probe domain, batch size, row cap, and probe retention of a coefficient recovery.

    The module docstring explains the probes. Arrays are stored as read-only copies.

    Attributes
    ----------
    bounds : Bounds | None, default=None
        Declared callback domain. Every probe and validation design stays inside it. None sets no
        domain.
    center, scale : FloatArray | None, default=None
        Probe center and nonnegative half-steps, finite vectors of length n_variables. Every probe
        ``center +/- scale`` must lie inside ``bounds``, up to rounding. None derives them per
        coordinate: a finite interval uses its midpoint and half width; a single finite bound uses a
        center one unit inside it and scale 1; no bound uses center 0 and scale 1. An explicit
        scale always applies. An explicit center with bounds and no scale uses the largest
        symmetric step inside the bounds, or 1 when both bounds of the coordinate are infinite.
        A center on a bound of a movable coordinate then raises ValueError; supply the scale.
        Rounding must not change a probe offset materially, or the recovery raises ValueError;
        then increase the scale or rescale the coordinates.
    batch_size : int, default=256
        Largest number of design rows in one callback call, at least 1.
    retain_probes : bool, default=True
        True keeps the probe designs, outputs, and adapter metadata in the ``evaluation`` of each
        model. Tradeoff: memory. A probe row holds ``n_variables + n_outputs`` floats. An affine
        model uses ``n_free + 1`` rows and a quadratic model ``(n_free + 1) * (n_free + 2) / 2``
        rows, where ``n_free`` counts the coordinates with positive scale.
    max_evaluations : int | None, default=None
        Largest number of design rows of one operation, at least 0: the probe rows of one recovery,
        or the four designs of one program validation. None sets no cap, and 0 rejects every
        operation with a callback. The operation compares its rows with the cap before any callback
        runs and raises ValueError when they exceed it. Batching, output columns, and the callbacks
        of a sequence do not change the row count; fixed coordinates add no probe rows. A partial
        probe set cannot determine the interpolation equations, so the extractor refuses instead of
        returning an incomplete model. To use fewer rows, fix coordinates with a zero scale or use
        the affine model.

    Raises
    ------
    TypeError
        ``batch_size`` or ``max_evaluations`` is not an integer (a bool or a float such as ``2.0``
        is not), ``retain_probes`` is not a bool, or ``bounds`` is not Bounds or None.
    ValueError
        ``batch_size`` is below 1, ``max_evaluations`` is negative, ``center`` or ``scale`` is not a
        finite vector, or ``scale`` has a negative entry.
    """

    bounds: Bounds | None = None
    center: FloatArray | None = None
    scale: FloatArray | None = None
    batch_size: int = 256
    retain_probes: bool = True
    max_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        object.__setattr__(
            self, "batch_size", validate_integer(self.batch_size, "batch_size", minimum=1)
        )
        if self.max_evaluations is not None:
            object.__setattr__(
                self,
                "max_evaluations",
                validate_integer(self.max_evaluations, "max_evaluations", minimum=0),
            )
        if not isinstance(self.retain_probes, bool):
            raise TypeError("retain_probes must be boolean")
        if self.bounds is not None and not isinstance(self.bounds, Bounds):
            raise TypeError("bounds must be Bounds or None")
        for name in ("center", "scale"):
            value = getattr(self, name)
            if value is not None:
                values = as_float_array(value, name=name)
                if values.ndim != 1 or not np.all(np.isfinite(values)):
                    raise ValueError(f"{name} must be a finite vector")
                if name == "scale" and np.any(values < 0):
                    raise ValueError("scale must be nonnegative")
                object.__setattr__(self, name, values)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ProbeGeometry(ImmutableArrayRecord):
    """Resolved center, half-steps, and declared domain of one coefficient recovery.

    The module docstring describes the probes ``x = center + z * scale``. In a record that an
    extractor returns, every probe ``center +/- scale`` lies inside ``bounds`` up to rounding, so a
    caller can place further validation designs in the same domain. A hand-built record is checked
    only for shapes, finite values, and a nonnegative scale, not for containment.
    ``CoefficientProbeOptions(bounds=g.bounds, center=g.center, scale=g.scale)`` reproduces the
    probes of a geometry ``g``, because an explicit center and scale take precedence over the
    derived ones and infinite bounds clip nothing.

    Attributes
    ----------
    center : FloatArray
        Probe center, shape (n_variables,), finite.
    scale : FloatArray
        Probe half-steps, shape (n_variables,), finite and nonnegative. Zero marks a fixed
        coordinate.
    bounds : Bounds
        Declared probe domain with ``bounds.dimension == n_variables``. An infinite entry marks an
        absent bound; without probe bounds, every entry is infinite.

    Raises
    ------
    TypeError
        ``bounds`` is not a Bounds record.
    ValueError
        ``center`` or ``scale`` is not a finite vector of length ``bounds.dimension``, or ``scale``
        has a negative entry.
    """

    center: FloatArray
    scale: FloatArray
    bounds: Bounds

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        if not isinstance(self.bounds, Bounds):
            raise TypeError("bounds must be Bounds")
        for name in ("center", "scale"):
            values = as_float_array(getattr(self, name), name=name)
            if values.shape != (self.bounds.dimension,) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be a finite vector matching bounds")
            object.__setattr__(self, name, values)
        if np.any(self.scale < 0.0):
            raise ValueError("scale must be nonnegative")
        ImmutableArrayRecord.__post_init__(self)

    @property
    def free_coordinates(self) -> IntArray:
        """Indices of the coordinates with positive scale, in ascending order.

        Returns
        -------
        IntArray
            Zero-based ``numpy.int64`` indices. Empty when every coordinate is fixed.
        """
        return np.flatnonzero(self.scale > 0.0).astype(np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class CoefficientEvaluation(ImmutableArrayRecord):
    """Probe designs, callback outputs, and adapter metadata of one coefficient recovery.

    Attributes
    ----------
    points : FloatArray
        Probe designs, shape (n_samples, n_variables).
    outputs : tuple[FloatArray, ...]
        One array per output group, shape (n_samples, n_outputs_in_group).
    metadata : object | None
        Adapter metadata of the probe calls: the value of the only batch, or a tuple with one entry
        per batch. In a batch, a callback sequence gives a tuple with one entry per callback. A
        call without metadata gives None.
    """

    points: FloatArray
    outputs: tuple[FloatArray, ...]
    metadata: object | None = None

    def __post_init__(self) -> None:
        """Convert the points and outputs to real float64 arrays."""
        object.__setattr__(self, "points", as_float_array(self.points, name="points"))
        object.__setattr__(
            self, "outputs", tuple(as_float_array(value, name="outputs") for value in self.outputs)
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class AffineCoefficients(ImmutableArrayRecord):
    """Affine coefficients ``f(x) = linear @ x + constant``, one model per output.

    Attributes
    ----------
    linear : FloatArray
        Coefficients, shape (n_outputs, n_variables). Row j belongs to output j.
    constant : FloatArray
        Offsets, shape (n_outputs,).
    evaluation : CoefficientEvaluation | None
        Probe evidence of the recovery that produced the model. None when ``retain_probes`` is
        False, for an absent callback, and for a hand-built record. Keyword-only, excluded from
        comparison.
    geometry : ProbeGeometry | None
        Probe geometry of the recovery that produced the model, independent of ``retain_probes``.
        All models of one recovery share one record. None for an absent callback and for a
        hand-built record. Keyword-only, excluded from comparison.
    """

    linear: FloatArray
    constant: FloatArray
    evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    geometry: ProbeGeometry | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Convert the coefficients to real float64 arrays; shapes, NaN, and infinity are kept."""
        object.__setattr__(self, "linear", as_float_array(self.linear, name="linear"))
        object.__setattr__(self, "constant", as_float_array(self.constant, name="constant"))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class QuadraticCoefficients(AffineCoefficients):
    """Quadratic, linear, and constant coefficients, one model per output.

    For output j the value is ``x.T @ quadratic[j] @ x + linear[j] @ x + constant[j]``, without the
    one-half factor of the standard form. The extractors return symmetric matrices, so the
    coefficient of a cross product ``x_i * x_k`` is ``2 * quadratic[j, i, k]``. A hand-built record
    is not checked for symmetry. The other attributes are those of :class:`AffineCoefficients`.

    Attributes
    ----------
    quadratic : FloatArray
        Matrices, shape (n_outputs, n_variables, n_variables).
    """

    quadratic: FloatArray

    def __post_init__(self) -> None:
        """Convert the coefficients to real float64 arrays; shapes, NaN, and infinity are kept."""
        object.__setattr__(self, "quadratic", as_float_array(self.quadratic, name="quadratic"))
        AffineCoefficients.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class ProgramCoefficients(ImmutableArrayRecord):
    """Standard-form coefficients of a linear or quadratic program.

    The objective is ``0.5 * x.T @ quadratic @ x + linear @ x + constant``, so ``quadratic`` is the
    objective Hessian. The constraints are ``inequality @ x <= inequality_bound`` and
    ``equality @ x == equality_bound``. The record converts the arrays to real float64 arrays and
    keeps their shapes. :class:`~designoptpy.point.program_models.LinearProgram` and
    :class:`~designoptpy.point.program_models.QuadraticProgram` check the dimensions and the finite
    values.

    Attributes
    ----------
    quadratic : FloatArray | None
        Symmetric Hessian, shape (n, n), or None for a linear program.
    linear : FloatArray
        Objective coefficients, shape (n,).
    constant : float
        Objective offset.
    equality, equality_bound : FloatArray
        Equality rows, shape (k, n), and right-hand sides, shape (k,).
    inequality, inequality_bound : FloatArray
        Inequality rows, shape (m, n), and right-hand sides, shape (m,).
    objective_evaluation, inequality_evaluation, equality_evaluation : CoefficientEvaluation | None
        Probe evidence of each recovery. None when probes are not retained, for an absent
        constraint group, and from the symbolic route. Keyword-only, excluded from comparison.
    """

    quadratic: FloatArray | None
    linear: FloatArray
    constant: float
    equality: FloatArray
    equality_bound: FloatArray
    inequality: FloatArray
    inequality_bound: FloatArray
    objective_evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    inequality_evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    equality_evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Convert the arrays to real float64 arrays and ``constant`` to a real scalar."""
        for name in (
            "quadratic",
            "linear",
            "equality",
            "equality_bound",
            "inequality",
            "inequality_bound",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, as_float_array(value, name=name))
        object.__setattr__(self, "constant", _as_real_scalar(self.constant, name="constant"))
        ImmutableArrayRecord.__post_init__(self)


def extract_affine_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    probe_options: CoefficientProbeOptions | None = None,
) -> AffineCoefficients | tuple[AffineCoefficients, ...]:
    """Recover affine coefficients ``linear @ x + constant`` from centered, scaled probes.

    The module docstring explains the probes, the output groups, and the resolution limit. The
    recovery evaluates the center and one ``+1`` probe per free coordinate: ``n_free + 1`` rows. It
    is exact for a callback that is affine in the free coordinates, apart from rounding. For another
    callback it returns the affine model that interpolates the probes.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Batched callback, or a sequence of callbacks whose outputs form one group. None or an empty
        sequence returns empty coefficients.
    n_dimension : int
        Number of design variables, at least 1.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Optional ``(callback, points) -> values`` wrapper for each probe batch. It returns the
        callback output, or a :class:`~designoptpy.core.numdiff.FunctionEvaluation` with that output
        and metadata. None calls each callback directly.
    probe_options : CoefficientProbeOptions | None
        Probe domain, center, scale, batch size, row cap, and retention. None uses
        ``CoefficientProbeOptions()``.

    Returns
    -------
    AffineCoefficients | tuple[AffineCoefficients, ...]
        One model for one output group, or a tuple with one model per group, in design
        coordinates. Each model has linear shape (n_outputs, n_dimension) and constant shape
        (n_outputs,), and every coefficient is finite. Fixed coordinates get zero coefficients. All
        models of one call share one :class:`ProbeGeometry`. An absent callback gives empty arrays
        and ``geometry=None``.

    Raises
    ------
    ValueError
        The probe geometry is invalid, the probe rows exceed ``max_evaluations``, the output groups
        or widths change between batches, an output is not finite, or a recovered coefficient is
        not finite. The geometry and row-cap checks run before any callback.

    Warns
    -----
    RuntimeWarning
        Every coefficient of an output is zero while the floating-point spacing of its center value
        exceeds the largest probe scale. The output is constant, or its dependence is below the
        resolution limit. The model is still returned.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return AffineCoefficients(np.empty((0, n_dimension)), np.empty(0))
    controls = probe_options or CoefficientProbeOptions()
    geometry = _probe_geometry(n_dimension, controls, factors=(1.0,))
    free = geometry.free_coordinates.tolist()
    # The center row and one +e_i row per free coordinate; check the cap before any callback.
    _require_row_budget(len(free) + 1, controls, "recovery")
    descriptors: list[tuple[tuple[int, float], ...]] = [()] + [((index, 1.0),) for index in free]
    outputs, evaluation = _probe_outputs(
        function, descriptors, geometry.center, geometry.scale, controls, evaluation_adapter
    )
    # A list comprehension adds no stack frame, so a resolution warning points at the caller.
    models = [_affine_from_values(values, geometry, evaluation) for values in outputs]
    return models[0] if len(models) == 1 else tuple(models)


def extract_quadratic_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    probe_options: CoefficientProbeOptions | None = None,
) -> QuadraticCoefficients | tuple[QuadraticCoefficients, ...]:
    """Recover symmetric quadratic, linear, and constant coefficients from probes.

    The module docstring explains the probes, the output groups, and the resolution limit. The
    recovery evaluates the center, the probes ``+1`` and ``-1`` per free coordinate, and one probe
    per pair of free coordinates: ``(n_free + 1) * (n_free + 2) / 2`` rows. It is exact for a
    callback that is quadratic in the free coordinates, apart from rounding. For another callback it
    returns the quadratic model that interpolates the probes.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Batched callback, or a sequence of callbacks whose outputs form one group. None or an empty
        sequence returns empty coefficients.
    n_dimension : int
        Number of design variables, at least 1.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Optional wrapper for each probe batch, as in :func:`extract_affine_coefficients`.
    probe_options : CoefficientProbeOptions | None
        Probe domain, center, scale, batch size, row cap, and retention. None uses
        ``CoefficientProbeOptions()``.

    Returns
    -------
    QuadraticCoefficients | tuple[QuadraticCoefficients, ...]
        One model for one output group, or a tuple with one model per group, in design
        coordinates and without the one-half factor. Each model has quadratic shape
        (n_outputs, n_dimension, n_dimension), linear shape (n_outputs, n_dimension), and constant
        shape (n_outputs,). Every coefficient is finite and each matrix is symmetric. Fixed
        coordinates get zero coefficients. All models of one call share one :class:`ProbeGeometry`.
        An absent callback gives empty arrays and ``geometry=None``.

    Raises
    ------
    ValueError
        As for :func:`extract_affine_coefficients`. Also, a nonzero quadratic coefficient
        underflows below the normal float64 range in the transform to design coordinates.

    Warns
    -----
    RuntimeWarning
        As for :func:`extract_affine_coefficients`.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return QuadraticCoefficients(
            np.empty((0, n_dimension)),
            np.empty(0),
            np.empty((0, n_dimension, n_dimension)),
        )
    controls = probe_options or CoefficientProbeOptions()
    geometry = _probe_geometry(n_dimension, controls, factors=(1.0, -1.0))
    free = geometry.free_coordinates.tolist()
    # The center row, the rows +e_i and -e_i per free coordinate, and one row per pair i < j:
    # 1 + 2 * n + n * (n - 1) / 2 = (n + 1) * (n + 2) / 2. Check the cap before any callback.
    _require_row_budget((len(free) + 1) * (len(free) + 2) // 2, controls, "recovery")
    descriptors: list[tuple[tuple[int, float], ...]] = [()]
    for dimension in free:
        descriptors.extend((((dimension, 1.0),), ((dimension, -1.0),)))
    # The pair rows follow in the row-major order of the upper triangle, np.triu_indices(n, 1).
    for first in range(len(free) - 1):
        for second in range(first + 1, len(free)):
            descriptors.append(((free[first], 1.0), (free[second], 1.0)))
    outputs, evaluation = _probe_outputs(
        function, descriptors, geometry.center, geometry.scale, controls, evaluation_adapter
    )
    # A list comprehension adds no stack frame, so a resolution warning points at the caller.
    models = [
        _transform_quadratic(
            _quadratic_coefficients_from_values(values, len(free)),
            geometry,
            evaluation,
        )
        for values in outputs
    ]
    return models[0] if len(models) == 1 else tuple(models)


def _require_row_budget(
    required: int,
    options: CoefficientProbeOptions,
    operation: Literal["recovery", "validation"],
) -> None:
    """Raise ValueError when the planned rows of one operation exceed ``max_evaluations``.

    The callers check before they build or evaluate any row, so a rejected operation calls no
    callback. :attr:`CoefficientProbeOptions.max_evaluations` explains why a cap below the required
    rows is an input conflict and not a budget stop.

    Parameters
    ----------
    required : int
        Nonnegative number of design rows that the operation evaluates.
    options : CoefficientProbeOptions
        Probe options whose ``max_evaluations`` sets the cap. None sets no cap.
    operation : {"recovery", "validation"}
        Operation named in the error message.

    Raises
    ------
    ValueError
        ``required`` exceeds ``options.max_evaluations``.
    """
    maximum = options.max_evaluations
    if maximum is None or required <= maximum:
        return
    if operation == "recovery":
        raise ValueError(
            f"coefficient recovery needs {required} probe rows, which exceeds "
            f"max_evaluations ({maximum})"
        )
    raise ValueError(
        f"coefficient validation needs {required} rows, which exceeds max_evaluations ({maximum})"
    )


def _quadratic_coefficients_from_values(
    values: FloatArray,
    n_dimension: int,
    evaluation: CoefficientEvaluation | None = None,
) -> QuadraticCoefficients:
    """Recover a symmetric quadratic model in scaled coordinates from probe values.

    The probes use scaled coordinates ``u`` and the model ``c + b @ u + u.T @ Q @ u``. With the
    probe values f(+e_i) and f(-e_i), ``b_i = (f(+e_i) - f(-e_i)) / 2`` and
    ``Q_ii = ((f(+e_i) - c) + (f(-e_i) - c)) / 2``. A pair probe f(e_i + e_j) contains both single
    contributions, so ``Q_ij = Q_ji = (f(e_i + e_j) - f(e_i) - f(e_j) + c) / 2``. These differences
    are exact for a quadratic callback, apart from rounding.

    The diagonal formula subtracts the center value before the sum. Thus ``f(+e_i) + f(-e_i)``
    cannot overflow for large values, and a large constant cancels before the two changes add.

    Parameters
    ----------
    values : FloatArray
        Probe outputs, shape (n_probes, n_outputs). Row 0 is the center. Then each coordinate gives
        the rows ``+e_i`` and ``-e_i``. Then each pair ``i < j`` gives one row ``e_i + e_j``, in
        the row-major order of the upper triangle (``np.triu_indices``).
    n_dimension : int
        Number of free coordinates.
    evaluation : CoefficientEvaluation | None
        Probe evidence to attach, or None.

    Returns
    -------
    QuadraticCoefficients
        Model in scaled coordinates: linear shape (n_outputs, n_dimension), constant shape
        (n_outputs,), and symmetric quadratic shape (n_outputs, n_dimension, n_dimension).
    """
    n_output = values.shape[1]
    constant = values[0].copy()
    # Probe rows: 1, 3, 5, ... hold f(+e_i), 2, 4, 6, ... hold f(-e_i), then one row per pair.
    positive = values[1 : 1 + 2 * n_dimension : 2]
    negative = values[2 : 2 + 2 * n_dimension : 2]
    first, second = np.triu_indices(n_dimension, k=1)
    linear = np.empty((n_output, n_dimension), dtype=np.float64)
    linear[:] = ((positive - negative) / 2.0).T
    quadratic = np.zeros((n_output, n_dimension, n_dimension), dtype=np.float64)
    diagonal = np.arange(n_dimension)
    quadratic[:, diagonal, diagonal] = (((positive - constant) + (negative - constant)) / 2.0).T
    cross_total = values[1 + 2 * n_dimension :] - positive[first] - positive[second] + constant
    quadratic[:, first, second] = (cross_total / 2.0).T
    quadratic[:, second, first] = (cross_total / 2.0).T
    return QuadraticCoefficients(linear, constant, quadratic, evaluation=evaluation)


def _probe_geometry(
    dimension: int,
    options: CoefficientProbeOptions,
    *,
    factors: tuple[float, ...] = (1.0,),
) -> ProbeGeometry:
    """Resolve the probe center, half-steps, and declared domain, and check them.

    :attr:`CoefficientProbeOptions.center` states the derived defaults. Every probe
    ``center +/- scale`` must lie inside the bounds, up to the rounding allowance
    ``4 * spacing(|center| + scale)``. Midpoint arithmetic can put a probe a few rounding units
    outside a bound, for example on ``[0.1, 0.7]``. :func:`_probe_outputs` clips the probe rows to
    the bounds, and the offset check below uses the clipped probes.

    Recovery divides each probe difference by the nominal offset ``factor * scale``. The stored
    probe coordinate ``center + factor * scale`` is rounded, so its realized offset can differ. For
    each free coordinate and each probe factor, the normalized realized offset
    ``((center + factor * scale) - center) / scale`` must be within
    ``max(1e-6 * |factor|, 32 * eps)`` of ``factor``, where eps is the float64 machine epsilon. A
    larger difference would give wrong coefficients without a signal: for example, a slope of 4/3
    instead of 1 at center 1e16 and scale 3. The rule also keeps every probe row distinct.

    Parameters
    ----------
    dimension : int
        Number of design coordinates.
    options : CoefficientProbeOptions
        Probe bounds, optional center and scale.
    factors : tuple[float, ...]
        Probe offsets in units of the scale: ``(1.0,)`` for affine recovery and validation,
        ``(1.0, -1.0)`` for quadratic recovery, whose pair probes reuse the ``+1`` offsets.

    Returns
    -------
    ProbeGeometry
        The resolved geometry. Its bounds are ``options.bounds`` (the same record) or, without
        probe bounds, infinite bounds.

    Raises
    ------
    ValueError
        The geometry has another length, is not finite, or leaves the bounds; the center lies on a
        bound of a movable coordinate without an explicit scale; or rounding changes a probe offset
        materially. All checks run before any callback.
    """
    bounds = options.bounds
    if bounds is not None and bounds.dimension != dimension:
        raise ValueError("bounds must match n_dimension")
    center = np.zeros(dimension)
    scale = np.ones(dimension)
    if bounds is not None:
        for index, (lower, upper) in enumerate(zip(bounds.lower, bounds.upper, strict=True)):
            if np.isfinite(lower) and np.isfinite(upper):
                center[index] = lower / 2.0 + upper / 2.0
                scale[index] = upper / 2.0 - lower / 2.0
            elif np.isfinite(lower):
                center[index] = lower + 1.0
            elif np.isfinite(upper):
                center[index] = upper - 1.0
    if options.center is not None:
        if options.center.size != dimension:
            raise ValueError("center must match n_dimension")
        center = options.center.copy()
    if options.scale is not None:
        if options.scale.size != dimension:
            raise ValueError("scale must match n_dimension")
        scale = options.scale.copy()
    elif bounds is not None and options.center is not None:
        # The largest symmetric step that keeps both probes inside the bounds.
        scale = np.minimum(center - bounds.lower, bounds.upper - center)
        scale[~np.isfinite(scale)] = 1.0
        if np.any((scale == 0.0) & (bounds.upper > bounds.lower)):
            raise ValueError("center lies on a bound of a movable coordinate; supply scale")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
        raise ValueError("coefficient probe geometry must be finite")
    if bounds is not None:
        # A negative derived scale means a center outside the bounds. Allow only the rounding
        # of the midpoint arithmetic beyond a bound; _probe_outputs clips the probes.
        allowance = 4.0 * np.spacing(np.abs(center) + np.abs(scale))
        if np.any(
            (scale < 0.0)
            | (center - scale < bounds.lower - allowance)
            | (center + scale > bounds.upper + allowance)
        ):
            raise ValueError("center and scale probes must remain inside bounds")
    free = np.flatnonzero(scale > 0.0).tolist()
    # The factor 0 checks the center row, which clipping can also move.
    for factor in (0.0, *factors):
        probe = center[free] + factor * scale[free]
        if bounds is not None:
            probe = np.clip(probe, bounds.lower[free], bounds.upper[free])
        with np.errstate(over="ignore", invalid="ignore"):
            realized = (probe - center[free]) / scale[free]
        allowed = max(1e-6 * abs(factor), 32.0 * np.finfo(np.float64).eps)
        if not np.all(np.isfinite(probe)) or np.any(~(np.abs(realized - factor) <= allowed)):
            raise ValueError(
                "rounding materially changed probe spacing; increase scale or rescale coordinates"
            )
    if bounds is None:
        # Without probe bounds the domain is unrestricted: outward infinities clip nothing.
        bounds = Bounds(np.full(dimension, -np.inf), np.full(dimension, np.inf))
    return ProbeGeometry(center=center, scale=scale, bounds=bounds)


def _probe_outputs(
    function: BatchedFunction | Sequence[BatchedFunction],
    descriptors: Sequence[tuple[tuple[int, float], ...]],
    center: FloatArray,
    scale: FloatArray,
    options: CoefficientProbeOptions,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[tuple[FloatArray, ...], CoefficientEvaluation | None]:
    """Evaluate sparse probe descriptions in batches and collect each output group.

    The function builds the probe rows from coordinate moves, clips them to the probe bounds (this
    removes only the rounding that :func:`_probe_geometry` allows), and sends at most
    ``batch_size`` rows per call.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction]
        Callback, or callbacks whose outputs form the columns of one group.
    descriptors : Sequence[tuple[tuple[int, float], ...]]
        One probe per entry. Each pair ``(coordinate, factor)`` moves that coordinate by
        ``factor * scale[coordinate]`` from the center. An empty entry is the center.
    center, scale : FloatArray
        Probe center and half-steps, shape (n_variables,).
    options : CoefficientProbeOptions
        Bounds, batch size, and retention setting.
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter that receives each probe batch.

    Returns
    -------
    outputs : tuple[FloatArray, ...]
        One finite matrix per output group, shape (n_probes, n_columns), in descriptor order.
    evaluation : CoefficientEvaluation | None
        Probe rows, outputs, and adapter metadata, or None when probes are not retained.

    Raises
    ------
    ValueError
        The number of output groups or a group width changes between batches.
    """
    count = len(descriptors)
    # Flatten the descriptors once: entry k moves coordinate ``coordinates[k]`` of probe row
    # ``rows[k]`` by ``factors[k] * scale[coordinate]``. The rows ascend.
    rows = np.array(
        [row for row, descriptor in enumerate(descriptors) for _ in descriptor], dtype=np.intp
    )
    coordinates = np.array(
        [coordinate for descriptor in descriptors for coordinate, _ in descriptor], dtype=np.intp
    )
    factors = np.array(
        [factor for descriptor in descriptors for _, factor in descriptor], dtype=np.float64
    )
    parts: list[list[FloatArray]] | None = None
    # The retained probe rows of all batches, filled batch by batch.
    retained_points = np.empty((count, center.size)) if options.retain_probes else None
    retained_metadata: list[object] = []
    for start in range(0, count, options.batch_size):
        stop = min(start + options.batch_size, count)
        points = np.tile(center, (stop - start, 1))
        first, last = np.searchsorted(rows, (start, stop))
        # np.add.at adds the moves in descriptor order, also when a probe moves one coordinate
        # twice.
        np.add.at(
            points,
            (rows[first:last] - start, coordinates[first:last]),
            factors[first:last] * scale[coordinates[first:last]],
        )
        if options.bounds is not None:
            # Remove rounding-level excursions of the midpoint arithmetic beyond a bound.
            points = options.bounds.clip(points)
        outputs, metadata = _evaluate_outputs_with_metadata(function, points, adapter)
        if parts is None:
            parts = [[] for _ in outputs]
        if len(parts) != len(outputs):
            raise ValueError("function output groups must remain stable between probe batches")
        for values, part in zip(outputs, parts, strict=True):
            if part and part[0].shape[1] != values.shape[1]:
                raise ValueError("function output widths must remain stable between probe batches")
            part.append(values)
        if retained_points is not None:
            # Copy the batch rows and snapshot the metadata now: the callback can keep its input
            # array and change it in a later call, and an adapter can reuse one mutable object.
            retained_points[start:stop] = points
            retained_metadata.append(snapshot_value(metadata))
    assert parts is not None
    combined = tuple(np.vstack(part) for part in parts)
    evaluation = None
    if retained_points is not None:
        # One record holds the probe rows; one batch keeps its metadata unwrapped.
        evaluation = CoefficientEvaluation(
            retained_points,
            combined,
            retained_metadata[0] if len(retained_metadata) == 1 else tuple(retained_metadata),
        )
    return combined, evaluation


def _warn_unresolved(
    free: list[int],
    scale: FloatArray,
    center_values: FloatArray,
    all_zero: NDArray[np.bool_],
    *,
    stacklevel: int,
) -> None:
    """Warn when the callback resolution can hide every design dependence of an output.

    The function issues one RuntimeWarning that lists each output whose recovered coefficients are
    all zero while ``spacing(|center value|)`` exceeds the largest free probe scale. The module
    docstring explains this resolution limit.

    Parameters
    ----------
    free : list[int]
        Indices of the probed coordinates. An empty list gives no warning.
    scale : FloatArray
        Probe half-steps, shape (n_variables,).
    center_values : FloatArray
        Callback value of each output at the probe center, shape (n_outputs,).
    all_zero : NDArray[np.bool_]
        True for each output whose recovered coefficients are all zero, shape (n_outputs,).
    stacklevel : int
        Warning stack level that points at the caller of the public extractor.

    Notes
    -----
    Zero coefficients then mean a constant output or an unresolved dependence, and the probes
    cannot tell which. A warning with the returned model states what is known: an error would
    reject a valid constant, and silence would hide an unresolved slope. The test compares the
    value spacing with the coordinate scale, so it assumes coefficients of unit size.
    """
    if not free:
        return
    unresolved = all_zero & (np.spacing(np.abs(center_values)) > float(np.max(scale[free])))
    if np.any(unresolved):
        warnings.warn(
            "coefficient recovery is unresolved at the callback's floating-point resolution for "
            f"output(s) {np.flatnonzero(unresolved).tolist()}: every recovered coefficient is "
            "zero, but the spacing of the center value exceeds the largest probe scale. The "
            "output is a constant or depends on the design below this resolution; increase the "
            "probe scale or subtract the known offset.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def _affine_from_values(
    values: FloatArray,
    geometry: ProbeGeometry,
    evaluation: CoefficientEvaluation | None,
) -> AffineCoefficients:
    """Convert affine probe differences to a model in design coordinates.

    The slope of free coordinate i is ``(f(+e_i) - f(center)) / scale_i``, and the constant is
    ``f(center) - linear @ center``. Fixed coordinates get zero coefficients.

    Parameters
    ----------
    values : FloatArray
        Probe outputs, shape (1 + n_free, n_outputs): the center, then one ``+e_i`` probe per free
        coordinate, in the order of ``geometry.free_coordinates``.
    geometry : ProbeGeometry
        Probe geometry. The model carries this record.
    evaluation : CoefficientEvaluation | None
        Probe evidence to attach, or None.

    Returns
    -------
    AffineCoefficients
        Finite linear rows, shape (n_outputs, n_variables), and finite constants, shape
        (n_outputs,).

    Raises
    ------
    ValueError
        A coefficient is not finite, for example because a tiny scale makes a quotient overflow.

    Warns
    -----
    RuntimeWarning
        See :func:`_warn_unresolved`. The warning points at the caller of the public extractor.
    """
    center, scale = geometry.center, geometry.scale
    free = geometry.free_coordinates.tolist()
    linear = np.zeros((values.shape[1], center.size))
    with np.errstate(over="ignore", invalid="ignore"):
        linear[:, free] = (values[1:] - values[0]).T / scale[free]
        constant = values[0] - linear @ center
    if not np.all(np.isfinite(linear)) or not np.all(np.isfinite(constant)):
        raise ValueError("a recovered affine coefficient leaves the float64 range")
    _warn_unresolved(free, scale, values[0], ~np.any(linear != 0.0, axis=1), stacklevel=4)
    return AffineCoefficients(linear, constant, evaluation=evaluation, geometry=geometry)


def _transform_quadratic(
    model: QuadraticCoefficients,
    geometry: ProbeGeometry,
    evaluation: CoefficientEvaluation | None,
) -> QuadraticCoefficients:
    """Transform a quadratic model from scaled coordinates back to design coordinates.

    Let ``u = (x - center) / scale`` and let the scaled model be ``c + b @ u + u.T @ Q @ u``. The
    model in x then has the quadratic matrix ``R = Q / outer(scale, scale)``, the linear row
    ``b / scale - 2 * R @ center``, and the constant ``c - (b / scale) @ center +
    center.T @ R @ center``. Fixed coordinates get zero rows and columns.

    The function forms ``R`` in two divisions: rows by ``scale_i``, then columns by ``scale_j``. A
    nonzero entry whose intermediate quotient falls below the smallest normal float64 value has lost
    precision or vanished. The two halves of a symmetric pair can then round differently, for
    example ``Q_12 = 5e-251`` but ``Q_21 = 0`` for the scales 1e-100 and 1e100. The function rejects
    this case, and every coefficient that is not finite, instead of returning an asymmetric or
    nonfinite model.

    Parameters
    ----------
    model : QuadraticCoefficients
        Model in scaled free coordinates, in the order of ``geometry.free_coordinates``.
    geometry : ProbeGeometry
        Probe geometry. The returned model carries this record.
    evaluation : CoefficientEvaluation | None
        Probe evidence to attach, or None.

    Returns
    -------
    QuadraticCoefficients
        Equivalent finite model in design coordinates, without the one-half factor.

    Raises
    ------
    ValueError
        A nonzero quadratic entry underflows in the row division, or a coefficient is not finite.

    Warns
    -----
    RuntimeWarning
        See :func:`_warn_unresolved`. The warning points at the caller of the public extractor.
    """
    center, scale = geometry.center, geometry.scale
    free = geometry.free_coordinates.tolist()
    _warn_unresolved(
        free,
        scale,
        model.constant,
        ~np.any(model.linear != 0.0, axis=1) & ~np.any(model.quadratic != 0.0, axis=(1, 2)),
        stacklevel=4,
    )
    quadratic = np.zeros((model.constant.size, center.size, center.size))
    linear = np.zeros((model.constant.size, center.size))
    if free:
        indices = np.asarray(free)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            row_quotient = model.quadratic / scale[indices, None]
        if np.any((model.quadratic != 0.0) & (np.abs(row_quotient) < np.finfo(np.float64).tiny)):
            raise ValueError(
                "a quadratic coefficient underflows below the normal float64 range in the "
                "coordinate transform"
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            quadratic[:, indices[:, None], indices] = row_quotient / scale[indices]
            linear[:, indices] = model.linear / scale[indices]
    with np.errstate(over="ignore", invalid="ignore"):
        original_linear = linear - 2.0 * np.einsum("oij,j->oi", quadratic, center)
        constant = (
            model.constant - linear @ center + np.einsum("i,oij,j->o", center, quadratic, center)
        )
    if not (
        np.all(np.isfinite(quadratic))
        and np.all(np.isfinite(original_linear))
        and np.all(np.isfinite(constant))
    ):
        raise ValueError("a recovered quadratic coefficient leaves the float64 range")
    return QuadraticCoefficients(
        original_linear, constant, quadratic, evaluation=evaluation, geometry=geometry
    )


def extract_program_coefficients(
    objective: BatchedFunction,
    inequality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    equality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    programming: str = "linear",
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    objective_evaluation_adapter: FunctionEvaluationAdapter | None = None,
    constraint_evaluation_adapter: FunctionEvaluationAdapter | None = None,
    validate: bool = True,
    tolerance: float = 1e-8,
    probe_options: CoefficientProbeOptions | None = None,
) -> ProgramCoefficients:
    """Recover and optionally validate standard-form linear or quadratic program coefficients.

    The function recovers one scalar objective and affine inequality and equality rows. With
    ``validate``, it then compares the model with the callbacks at four validation designs. The
    module docstring explains why this agreement is evidence and not proof. Use
    :func:`extract_program_coefficients_symbolic` for an exact degree check. This numeric route
    supports vector callbacks, callback sequences, and evaluation adapters.

    Parameters
    ----------
    objective : BatchedFunction
        Scalar objective callback.
    inequality_constraints : BatchedFunction | Sequence[BatchedFunction] | None
        Callback, callback sequence, or None for affine residuals ``g(x) <= 0``.
    equality_constraints : BatchedFunction | Sequence[BatchedFunction] | None
        Callback, callback sequence, or None for affine residuals ``h(x) == 0``.
    n_dimension : int
        Number of design variables, at least 1.
    programming : str
        ``"linear"`` for an affine objective or ``"quadratic"`` for a quadratic objective. The
        constraints are affine in both modes.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter for every callback without its own adapter below.
    objective_evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter for the objective probes and validation.
    constraint_evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter for the constraint probes and validation.
    validate : bool
        True compares the model with the callbacks at the probe center and three other designs
        inside the probe domain.
    tolerance : float
        Relative and absolute validation tolerance, finite and positive. It applies to the values
        and, separately, to their changes between the designs, so a large constant cannot hide a
        wrong design dependence. Zero is rejected: it would demand bit-exact agreement and reject a
        valid model for the rounding of its coefficients. The value is checked also when
        ``validate`` is False.
    probe_options : CoefficientProbeOptions | None
        Probe controls for the recovery and the validation alike. ``max_evaluations`` caps each
        recovery and each validation. None uses ``CoefficientProbeOptions()``.

    Returns
    -------
    ProgramCoefficients
        The recovered coefficients. Each constraint bound is the negative constant term of its
        residual.

    Raises
    ------
    ValueError
        An input or the probe geometry is invalid, a coefficient is not representable, the
        objective is not one scalar, or validation finds a callback that disagrees with the model.
        Also, a recovery needs more rows than ``max_evaluations``, or ``validate`` is True and
        ``max_evaluations`` is below 4. These two checks run before any callback: the validation
        check first, then the objective recovery, which needs at least as many rows as each
        constraint recovery.

    Warns
    -----
    RuntimeWarning
        As for :func:`extract_affine_coefficients`.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    probe_options = probe_options or CoefficientProbeOptions()
    mode = parse_choice(programming, ("linear", "quadratic"), name="programming")
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive.")
    if validate:
        # Check the rows of the later validation operation before any recovery callback runs.
        _require_row_budget(_VALIDATION_ROWS, probe_options, "validation")
    objective_adapter = (
        evaluation_adapter if objective_evaluation_adapter is None else objective_evaluation_adapter
    )
    constraint_adapter = (
        evaluation_adapter
        if constraint_evaluation_adapter is None
        else constraint_evaluation_adapter
    )
    if mode == "linear":
        objective_coefficients = extract_affine_coefficients(
            objective,
            n_dimension,
            evaluation_adapter=objective_adapter,
            probe_options=probe_options,
        )
        if isinstance(objective_coefficients, tuple):
            raise ValueError("objective must provide exactly one output group")
        if objective_coefficients.constant.size != 1:
            raise ValueError("objective must contain exactly one scalar column")
        quadratic: FloatArray | None = None
        linear = objective_coefficients.linear[0]
        constant = float(objective_coefficients.constant[0])
        objective_evaluation = objective_coefficients.evaluation
    else:
        objective_quadratic = extract_quadratic_coefficients(
            objective,
            n_dimension,
            evaluation_adapter=objective_adapter,
            probe_options=probe_options,
        )
        if isinstance(objective_quadratic, tuple):
            raise ValueError("objective must provide exactly one output group")
        if objective_quadratic.constant.size != 1:
            raise ValueError("objective must contain exactly one scalar column")
        quadratic = 2.0 * objective_quadratic.quadratic[0]
        linear = objective_quadratic.linear[0]
        constant = float(objective_quadratic.constant[0])
        objective_evaluation = objective_quadratic.evaluation
    inequality, inequality_constant, inequality_evaluation = _constraint_coefficients(
        inequality_constraints,
        n_dimension,
        constraint_adapter,
        probe_options,
    )
    equality, equality_constant, equality_evaluation = _constraint_coefficients(
        equality_constraints,
        n_dimension,
        constraint_adapter,
        probe_options,
    )
    result = ProgramCoefficients(
        quadratic,
        np.asarray(linear, dtype=np.float64),
        constant,
        equality,
        -equality_constant,
        inequality,
        -inequality_constant,
        objective_evaluation=objective_evaluation,
        inequality_evaluation=inequality_evaluation,
        equality_evaluation=equality_evaluation,
    )
    if validate:
        _validate_program_model(
            result,
            objective,
            inequality_constraints,
            equality_constraints,
            objective_adapter,
            constraint_adapter,
            tolerance,
            probe_options,
        )
    return result


def _constraint_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    adapter: FunctionEvaluationAdapter | None,
    probe_options: CoefficientProbeOptions,
) -> tuple[FloatArray, FloatArray, CoefficientEvaluation | None]:
    """Recover and stack the affine rows of one constraint callback group.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Constraint callback, callback sequence, or None for no constraint of this kind.
    n_dimension : int
        Number of design coordinates.
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter for the probe batches.
    probe_options : CoefficientProbeOptions
        Probe controls.

    Returns
    -------
    linear : FloatArray
        Constraint rows, shape (n_constraints, n_dimension). Zero rows when absent.
    constant : FloatArray
        Residual constants, shape (n_constraints,). A residual is ``linear @ x + constant``.
    evaluation : CoefficientEvaluation | None
        Probe evidence, or None.
    """
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return np.empty((0, n_dimension)), np.empty(0), None
    coefficients = extract_affine_coefficients(
        function,
        n_dimension,
        evaluation_adapter=adapter,
        probe_options=probe_options,
    )
    if isinstance(coefficients, tuple):
        linear = np.vstack([entry.linear for entry in coefficients])
        constant = np.concatenate([entry.constant for entry in coefficients])
        return linear, constant, coefficients[0].evaluation
    return coefficients.linear, coefficients.constant, coefficients.evaluation


def extract_program_coefficients_symbolic(
    objective: SymbolicFunction,
    inequality_constraints: SymbolicFunction | Sequence[SymbolicFunction] | None,
    equality_constraints: SymbolicFunction | Sequence[SymbolicFunction] | None,
    n_dimension: int,
    *,
    programming: str = "linear",
) -> ProgramCoefficients:
    """Recover standard-form program coefficients exactly by symbolic differentiation.

    The function calls each callback once with a ``(1, n_dimension)`` object array of real SymPy
    symbols in place of a numeric design batch, and it expands the returned expressions. A
    polynomial has degree at most one exactly when its gradient is constant, and degree at most two
    exactly when its Hessian is constant. The function tests this identity for every design: it
    requires a constant objective gradient (linear) or Hessian (quadratic), and a constant
    Jacobian for every constraint. It evaluates the derivatives and values at the origin and
    converts them to float64. It returns the record of :func:`extract_program_coefficients`, without
    probe evidence and without callback samples.

    A callback must use operations that accept SymPy symbols: arithmetic (``+``, ``-``, ``*``,
    ``/``, ``**``, ``@``), indexing, sums, and SymPy functions. NumPy functions such as
    ``np.sin``, value comparisons, branches on values, and float conversion do not work. Float
    coefficients become SymPy floats, and their conversion back to float64 keeps representable
    values. SymPy is an optional dependency: install ``designoptpy-point[symbolic]``.

    Parameters
    ----------
    objective : SymbolicFunction
        Callback that receives the symbolic design array, shape (1, n_dimension), and returns one
        scalar expression, as a scalar or a one-element row.
    inequality_constraints : SymbolicFunction | Sequence[SymbolicFunction] | None
        Callback, callback sequence, or None for affine residuals ``g(x) <= 0``. A callback returns
        one expression or one row of expressions. A tuple of rows gives several groups, stacked in
        order.
    equality_constraints : SymbolicFunction | Sequence[SymbolicFunction] | None
        Callback, callback sequence, or None for affine residuals ``h(x) == 0``, with the output
        rules of the inequality callbacks.
    n_dimension : int
        Number of design variables, at least 1.
    programming : str
        ``"linear"`` for an affine objective or ``"quadratic"`` for a quadratic objective. The
        constraints are affine in both modes. The name follows the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Returns
    -------
    ProgramCoefficients
        Finite float64 coefficients. ``quadratic`` has shape (n_dimension, n_dimension), or is None
        for a linear program. Constraint rows keep the callback and expression order. An absent
        constraint group gives zero rows.

    Raises
    ------
    ImportError
        SymPy is not installed. The message names the designoptpy-point[symbolic] extra.
    TypeError
        A callback uses an operation that does not accept SymPy symbols.
    ValueError
        ``programming`` or ``n_dimension`` is invalid, the objective is not one scalar, an output
        has more than one row, a derivative that must be constant depends on a symbol, or a
        coefficient is not a finite real number.

    Notes
    -----
    The numeric routes cannot prove the degree. The polynomial
    ``x (x - 1) (x + 0.73) (x - 0.4893) (x + 0.7191)`` vanishes at every default probe and
    validation design of a one-variable problem, so numeric extraction accepts the zero affine
    model. Its symbolic gradient depends on x, so this function rejects it.
    """
    sympy = _import_sympy()
    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    mode = parse_choice(programming, ("linear", "quadratic"), name="programming")
    symbols = [sympy.Symbol(f"x{index}", real=True) for index in range(n_dimension)]
    design = np.empty((1, n_dimension), dtype=object)
    for index, symbol in enumerate(symbols):
        design[0, index] = symbol
    origin = dict.fromkeys(symbols, 0)
    expressions = _symbolic_expressions(sympy, objective, design, "objective")
    if len(expressions) != 1:
        raise ValueError("objective must return one scalar expression")
    expression = expressions[0]
    gradient = [sympy.diff(expression, symbol) for symbol in symbols]
    quadratic: FloatArray | None = None
    if mode == "quadratic":
        hessian = [[sympy.diff(entry, symbol) for symbol in symbols] for entry in gradient]
        if any(entry.free_symbols for row in hessian for entry in row):
            raise ValueError("objective is not quadratic: its Hessian is not constant")
        quadratic = np.array(
            [
                [_symbolic_number(entry, "objective Hessian entry") for entry in row]
                for row in hessian
            ],
            dtype=np.float64,
        )
    elif any(entry.free_symbols for entry in gradient):
        raise ValueError("objective is not affine: its gradient is not constant")
    linear = np.array(
        [_symbolic_number(entry.subs(origin), "objective gradient entry") for entry in gradient]
    )
    constant = _symbolic_number(expression.subs(origin), "objective constant")
    inequality, inequality_constant = _symbolic_affine_rows(
        sympy, inequality_constraints, design, symbols, "inequality constraint"
    )
    equality, equality_constant = _symbolic_affine_rows(
        sympy, equality_constraints, design, symbols, "equality constraint"
    )
    return ProgramCoefficients(
        quadratic,
        linear,
        constant,
        equality,
        -equality_constant,
        inequality,
        -inequality_constant,
    )


def _import_sympy() -> ModuleType:
    """Import SymPy, the optional symbolic dependency, only when the symbolic route runs.

    Returns
    -------
    ModuleType
        The ``sympy`` module.

    Raises
    ------
    ImportError
        SymPy is not installed. The message names the designoptpy-point[symbolic] extra.
    """
    # import_module returns ModuleType; a plain import of the untyped package would be Any.
    try:
        sympy = importlib.import_module("sympy")
    except ImportError as error:
        raise ImportError(
            "extract_program_coefficients_symbolic requires sympy; install the optional extra "
            "designoptpy-point[symbolic]."
        ) from error
    return sympy


def _symbolic_expressions(
    sympy: ModuleType,
    function: SymbolicFunction,
    design: NDArray[np.object_],
    name: str,
) -> list[Expr]:
    """Call one callback with the symbolic design row and return its expanded expressions.

    The callback can return a scalar expression, one row, or a tuple of such outputs (separate
    groups, concatenated in order). A one-dimensional vector is one row. The function expands each
    expression, so equal polynomials have one canonical form before differentiation.

    Parameters
    ----------
    sympy : ModuleType
        The SymPy module.
    function : SymbolicFunction
        Callback evaluated at the symbolic design.
    design : NDArray[np.object_]
        Symbolic design array, shape (1, n_variables).
    name : str
        Output name for error messages.

    Returns
    -------
    list[Expr]
        Expanded SymPy expressions in output order.

    Raises
    ------
    TypeError
        The callback uses an operation that does not accept SymPy symbols.
    ValueError
        An output has more than one row.
    """
    try:
        value = function(design)
    except (TypeError, AttributeError) as error:
        raise TypeError(
            f"the {name} callback must use operations that accept SymPy symbols"
        ) from error
    groups = value if isinstance(value, tuple) else (value,)
    expressions: list[Expr] = []
    for group in groups:
        array = np.asarray(group, dtype=object)
        if array.ndim > 2 or (array.ndim == 2 and array.shape[0] != 1):
            raise ValueError(f"the {name} callback must return one output row per design row")
        expressions.extend(sympy.expand(sympy.sympify(item)) for item in array.reshape(-1))
    return expressions


def _symbolic_affine_rows(
    sympy: ModuleType,
    function: SymbolicFunction | Sequence[SymbolicFunction] | None,
    design: NDArray[np.object_],
    symbols: list[Expr],
    name: str,
) -> tuple[FloatArray, FloatArray]:
    """Return the exact affine rows and constants of symbolic constraint callbacks.

    Each expression must have a constant Jacobian, which is the defining property of an affine
    expression. The Jacobian gives the row, and the value at the origin gives the constant.

    Parameters
    ----------
    sympy : ModuleType
        The SymPy module.
    function : SymbolicFunction | Sequence[SymbolicFunction] | None
        Constraint callback, callback sequence, or None.
    design : NDArray[np.object_]
        Symbolic design array, shape (1, n_variables).
    symbols : list[Expr]
        Design symbols in coordinate order.
    name : str
        Constraint kind for error messages.

    Returns
    -------
    rows : FloatArray
        Constraint rows, shape (n_constraints, n_variables). Zero rows when absent.
    constants : FloatArray
        Constant terms, shape (n_constraints,). A residual is ``rows @ x + constants``.

    Raises
    ------
    ValueError
        An expression is not affine, or a coefficient is not a finite real number.
    """
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return np.empty((0, len(symbols))), np.empty(0)
    callbacks = list(function) if isinstance(function, Sequence) else [function]
    expressions = [
        expression
        for callback in callbacks
        for expression in _symbolic_expressions(sympy, callback, design, name)
    ]
    origin = dict.fromkeys(symbols, 0)
    rows = np.zeros((len(expressions), len(symbols)))
    constants = np.zeros(len(expressions))
    for row, expression in enumerate(expressions):
        jacobian = [sympy.diff(expression, symbol) for symbol in symbols]
        if any(entry.free_symbols for entry in jacobian):
            raise ValueError(f"{name} {row} is not affine: its Jacobian is not constant")
        rows[row] = [_symbolic_number(entry, f"{name} coefficient") for entry in jacobian]
        constants[row] = _symbolic_number(expression.subs(origin), f"{name} constant")
    return rows, constants


def _symbolic_number(value: Expr, name: str) -> float:
    """Convert a constant SymPy expression to a finite float.

    Parameters
    ----------
    value : Expr
        Expression without free symbols.
    name : str
        Coefficient name for error messages.

    Returns
    -------
    float
        Finite real value of the expression.

    Raises
    ------
    ValueError
        The expression is complex, symbolic, or not finite.
    """
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not a real number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} is not finite")
    return number


def _validate_program_model(
    coefficients: ProgramCoefficients,
    objective: BatchedFunction,
    inequality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    equality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    objective_adapter: FunctionEvaluationAdapter | None,
    constraint_adapter: FunctionEvaluationAdapter | None,
    tolerance: float,
    probe_options: CoefficientProbeOptions,
) -> None:
    """Check recovered program coefficients against the callbacks at the validation designs.

    The function evaluates the objective and the constraints at the four designs of
    :func:`_validation_designs` and compares each output column with the model through
    :func:`_model_values_match`. The center repeats a recovery probe. The off-center designs use
    fractional half-steps, so they usually test the model on designs that did not define it; fixed
    coordinates can make one repeat a probe.

    Parameters
    ----------
    coefficients : ProgramCoefficients
        Recovered standard-form model.
    objective : BatchedFunction
        Scalar objective callback.
    inequality_constraints, equality_constraints : BatchedFunction | Sequence | None
        Constraint callbacks, or None when absent.
    objective_adapter, constraint_adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapters.
    tolerance : float
        Positive finite relative and absolute comparison tolerance.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch size.

    Raises
    ------
    ValueError
        The objective has more than one output, or the objective or a constraint disagrees with
        the model beyond ``tolerance``.
    """
    n_dimension = coefficients.linear.size
    points = _validation_designs(n_dimension, probe_options)
    objective_values = _evaluate_outputs(objective, points, objective_adapter, probe_options)
    if len(objective_values) != 1 or objective_values[0].shape[1] != 1:
        raise ValueError("objective must contain one scalar output")
    actual = objective_values[0][:, 0]
    if not _model_values_match(
        points,
        actual,
        coefficients.linear,
        coefficients.constant,
        coefficients.quadratic,
        tolerance,
    ):
        raise ValueError("objective is not of the requested polynomial degree")
    for function, matrix, bound, name in (
        (
            inequality_constraints,
            coefficients.inequality,
            coefficients.inequality_bound,
            "inequality constraint",
        ),
        (
            equality_constraints,
            coefficients.equality,
            coefficients.equality_bound,
            "equality constraint",
        ),
    ):
        if function is None or (isinstance(function, Sequence) and len(function) == 0):
            continue
        actual = np.column_stack(
            _evaluate_outputs(function, points, constraint_adapter, probe_options)
        )
        # A residual is matrix @ x - bound, so its constant term is -bound.
        if actual.shape != (points.shape[0], matrix.shape[0]) or not all(
            _model_values_match(
                points, actual[:, column], matrix[column], -float(bound[column]), None, tolerance
            )
            for column in range(matrix.shape[0])
        ):
            raise ValueError(f"{name} is not affine")


def _validation_designs(n_dimension: int, probe_options: CoefficientProbeOptions) -> FloatArray:
    """Return the four model-validation designs inside the probe domain.

    Row 0 is the probe center. With ``base = linspace(-0.73, 0.91, n)``, the other rows are the
    patterns ``base``, ``-0.41 * base + 0.19``, and ``0.67 * base - 0.23``, scaled by the probe
    half-steps of :func:`_probe_geometry` and added to the center. With bounds, the rows are clipped
    to them.

    The center is the reference design, so the three other rows give three independent changes for
    the change comparison of :func:`_model_values_match`. Each pattern entry has magnitude below
    one, and the probe domain ``center +/- scale`` lies inside the bounds, so the designs stay where
    the callback is defined; clipping only removes rounding. The fractional patterns differ from the
    unit recovery probes, so they test the model on new designs.

    Parameters
    ----------
    n_dimension : int
        Number of design coordinates.
    probe_options : CoefficientProbeOptions
        Probe bounds, center, and scale.

    Returns
    -------
    FloatArray
        Validation designs, shape (4, n_dimension).

    Raises
    ------
    ValueError
        The probe geometry is invalid; see :func:`_probe_geometry`.
    """
    geometry = _probe_geometry(n_dimension, probe_options)
    center, scale = geometry.center, geometry.scale
    base = np.linspace(-0.73, 0.91, n_dimension)
    patterns = np.vstack((np.zeros(n_dimension), base, -0.41 * base + 0.19, 0.67 * base - 0.23))
    designs = center + patterns * scale
    if probe_options.bounds is not None:
        designs = probe_options.bounds.clip(designs)
    return designs


def _model_values_match(
    points: FloatArray,
    actual: FloatArray,
    linear: FloatArray,
    constant: float,
    hessian: FloatArray | None,
    tolerance: float,
) -> bool:
    """Compare one output with its model, both in level and in change between designs.

    The model is ``constant + x @ linear + 0.5 * x @ hessian @ x``. The level check is
    ``|actual - predicted| <= tolerance * max(1, |actual|, |predicted|)``: relative, with an
    absolute floor near zero. The change check compares ``actual - actual[0]`` with the predicted
    change, within ``tolerance * max(1, max|changes|) + 2 * eps * max(|actual|, |actual[0]|)``. Its
    first term is relative to the observed variation; its second term allows the rounding of the two
    values that form each change.

    The change check exists because a large constant widens the level tolerance. For example, with
    ``tolerance=1e-8`` the level tolerance of ``1e10 + x**2`` is about 100, which can hide the
    interpolation error of an affine model (at most 0.25 on [-1, 1]). The change tolerance is about
    5e-6, mostly the rounding allowance, and cannot hide it.

    Parameters
    ----------
    points : FloatArray
        Validation designs, shape (n_samples, n_variables).
    actual : FloatArray
        Observed values of one output, shape (n_samples,).
    linear : FloatArray
        Linear coefficients, shape (n_variables,).
    constant : float
        Model constant.
    hessian : FloatArray | None
        Quadratic Hessian, or None for an affine model.
    tolerance : float
        Positive finite relative and absolute comparison tolerance.

    Returns
    -------
    bool
        True when both the levels and the changes agree. False when a prediction is not finite.
    """
    predicted = points @ linear + constant
    expected_differences = (points - points[0]) @ linear
    if hessian is not None:
        predicted += 0.5 * np.einsum("ni,ij,nj->n", points, hessian, points)
        expected_differences += 0.5 * np.einsum(
            "ni,ij,nj->n", points - points[0], hessian, points + points[0]
        )
    if not (np.all(np.isfinite(predicted)) and np.all(np.isfinite(expected_differences))):
        return False
    level_tolerance = tolerance * np.maximum(1.0, np.maximum(np.abs(actual), np.abs(predicted)))
    differences = actual - actual[0]
    change_tolerance = tolerance * max(1.0, float(np.max(np.abs(differences)))) + (
        2.0 * np.finfo(np.float64).eps * np.maximum(np.abs(actual), abs(float(actual[0])))
    )
    return bool(
        np.all(np.abs(actual - predicted) <= level_tolerance)
        and np.all(np.abs(differences - expected_differences) <= change_tolerance)
    )


def _evaluate_outputs(
    function: BatchedFunction | Sequence[BatchedFunction],
    points: FloatArray,
    adapter: FunctionEvaluationAdapter | None,
    options: CoefficientProbeOptions,
) -> tuple[FloatArray, ...]:
    """Evaluate validation callbacks in batches of at most ``batch_size`` rows.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction]
        Callback, or nonempty callback sequence.
    points : FloatArray
        Nonempty design rows.
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter.
    options : CoefficientProbeOptions
        Batch size.

    Returns
    -------
    tuple[FloatArray, ...]
        One finite matrix per output group, in the row order of ``points``.

    Raises
    ------
    ValueError
        An output has another row count or is not finite, or the output groups or widths change
        between batches.
    """
    parts: list[list[FloatArray]] | None = None
    for start in range(0, points.shape[0], options.batch_size):
        outputs, _ = _evaluate_outputs_with_metadata(
            function, points[start : start + options.batch_size], adapter
        )
        if parts is None:
            parts = [[] for _ in outputs]
        if len(parts) != len(outputs):
            raise ValueError("function output groups must remain stable between validation batches")
        for values, part in zip(outputs, parts, strict=True):
            if part and part[0].shape[1] != values.shape[1]:
                raise ValueError(
                    "function output widths must remain stable between validation batches"
                )
            part.append(values)
    assert parts is not None
    return tuple(np.vstack(part) for part in parts)


def _evaluate_outputs_with_metadata(
    function: BatchedFunction | Sequence[BatchedFunction],
    points: FloatArray,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[tuple[FloatArray, ...], object]:
    """Evaluate callbacks once and return their output groups with the adapter metadata.

    The outputs of a callback sequence become the columns of one group. A tuple returned by one
    callback gives separate groups.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction]
        Callback, or nonempty callback sequence.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter. It can return a ``FunctionEvaluation`` with metadata.

    Returns
    -------
    outputs : tuple[FloatArray, ...]
        One finite matrix per output group, shape (n_samples, n_columns).
    metadata : object
        Adapter metadata: one value (None without metadata) for one callback, or a tuple with one
        entry per callback of a sequence.

    Raises
    ------
    ValueError
        The callback sequence is empty, or an output is not finite or has another row count.
    """

    if isinstance(function, Sequence):
        if not function:
            raise ValueError("function sequence must be nonempty")
        values: list[FloatArray] = []
        metadata: list[object | None] = []
        for item in function:
            raw_item = item(points) if adapter is None else adapter(item, points)
            if isinstance(raw_item, FunctionEvaluation):
                metadata.append(raw_item.metadata)
                raw_item = raw_item.values
            else:
                metadata.append(None)
            values.append(_normalize_output(raw_item, points.shape[0]))
        outputs = (np.asarray(np.column_stack(values), dtype=np.float64),)
        return outputs, tuple(metadata)
    raw = function(points) if adapter is None else adapter(function, points)
    metadata_value: object | None = None
    if isinstance(raw, FunctionEvaluation):
        metadata_value = raw.metadata
        raw = raw.values
    raw_outputs = raw if isinstance(raw, tuple) else (raw,)
    results = tuple(_normalize_output(value, points.shape[0]) for value in raw_outputs)
    return results, metadata_value


def _normalize_output(value: object, number_points: int) -> FloatArray:
    """Normalize one callback output group to a finite matrix with one row per design.

    The function applies :func:`designoptpy.core.arrays.as_output_group`. A vector with one
    entry per design becomes one column. For one design, a vector becomes one row and a scalar
    one value. The empty vector is a group without columns.

    Parameters
    ----------
    value : object
        Raw callback output group.
    number_points : int
        Number of design rows in the request.

    Returns
    -------
    FloatArray
        Finite real matrix, shape (number_points, n_columns).

    Raises
    ------
    ValueError
        The output is not finite or cannot align with ``number_points`` rows.
    """
    return as_output_group(value, number_points, name="output", finite=True)
