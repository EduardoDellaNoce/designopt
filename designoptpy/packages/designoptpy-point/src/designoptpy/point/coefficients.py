# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Recover affine (linear terms plus a constant) and quadratic models from callback values.

The extractors use probes in the declared physical design domain and retain optional probe
evidence. Each recovered model reports its probe geometry (:class:`ProbeGeometry`).
An optional row cap, ``CoefficientProbeOptions.max_evaluations``, rejects an operation whose
design rows exceed it before any callback runs.
Finite probe comparisons check model consistency; they cannot prove a callback polynomial degree.
The optional symbolic route, :func:`extract_program_coefficients_symbolic`, differentiates
callbacks that accept SymPy symbols. It proves the degree exactly for such callbacks.
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_output_group,
    snapshot_value,
)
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
    """Physical probe domain, batch size, row cap, and retained evidence for coefficient recovery.

    The record sets the physical probe domain, the callback batch size, the optional cap on the
    design rows of one operation, and the retained probe evidence.
    Centered and scaled probes keep finite intervals and fixed coordinates within the declared
    design domain.

    Parameters
    ----------
    bounds : Bounds | None
        Callback domain. Finite intervals use midpoint and half-width probes;
        fixed variables remain fixed with zero recovered coefficients.
    center, scale : FloatArray | None
        Optional original-coordinate center and per-variable nonnegative probe
        scale. Every probe ``center +/- scale`` must lie inside the bounds, up to rounding.
        Without bounds, omission keeps the origin and unit probes. With bounds and a center
        but no scale, the scale is the largest symmetric step inside the bounds. A center on a
        bound of a movable coordinate then raises ValueError, so supply the scale.
    batch_size : int
        Maximum callback rows per probe batch.
    retain_probes : bool
        True retains physical probe coordinates and outputs in coefficient evidence.
        Each retained probe row stores ``n_variables + n_outputs`` float64 values.
        Let ``n_free`` count the movable variables. An affine model uses ``n_free + 1`` rows.
        A quadratic model uses ``(n_free + 1) * (n_free + 2) / 2`` rows.
    max_evaluations : int | None
        Largest number of design rows that one operation may evaluate: the probe rows of one
        recovery, or the four validation designs of one program validation. The operation
        compares its planned rows with this cap before any callback runs and raises
        ``ValueError`` when they exceed it. ``None`` (default) sets no cap. Zero rejects every
        operation with a callback. Rows count once per operation: batching, output columns, and
        the callbacks of a sequence do not change the count. Fixed coordinates add no probe rows.
        A partial probe set cannot determine the interpolation equations, so the extractor
        refuses before it evaluates any row instead of returning an incomplete model. To recover
        a model with fewer rows, fix coordinates with a zero scale or use the affine model.
    """

    bounds: Bounds | None = None
    center: FloatArray | None = None
    scale: FloatArray | None = None
    batch_size: int = 256
    retain_probes: bool = True
    max_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Validate probe controls and protect optional center and scale vectors.

        The method requires a positive batch size, a nonnegative integer row cap or None, and
        finite vector data before allocating probes. It stores the batch size and the row cap
        as built-in integers, so a NumPy integer such as ``np.int8(100)`` cannot overflow in
        the probe slice arithmetic or in the row comparison.
        A zero scale keeps a fixed coordinate unchanged during coefficient recovery.

        No explicit inputs. The initialized fields are documented on
        :class:`CoefficientProbeOptions`.

        Returns
        -------
        None
            The method validates and initializes this CoefficientProbeOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            ``batch_size`` or ``max_evaluations`` is not an integer (a Boolean or a float such
            as ``2.0`` is not a count), ``retain_probes`` is not Boolean, or ``bounds`` is not
            Bounds or None.
        ValueError
            ``batch_size`` is below one, ``max_evaluations`` is negative, ``center`` or
            ``scale`` is not a finite real vector, or ``scale`` has a negative entry.
        """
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
    """The resolved center, steps, and declared domain of one coefficient recovery.

    A probe row is ``center + z * scale``, clipped to ``bounds``, where ``z`` holds the
    normalized offsets 0, +1, -1, and pairs of +1. Affine recovery uses the offsets 0 and +1.
    Quadratic recovery also uses -1 and the pairs. A coordinate with zero scale is fixed: it
    keeps its center value in every probe row and adds no probe rows.

    The record describes the affine map ``x = center + z * scale`` between the normalized probe
    coordinates ``z`` and the physical design coordinates ``x``. The extractor recovers the model
    in ``z`` and transforms it back to ``x`` with this map. In a record that an extractor returns,
    every probe ``center +/- scale`` lies inside ``bounds`` up to rounding, so the callback is
    never evaluated outside the declared domain. A caller can therefore place independent
    validation designs in the same domain. A hand-built record is checked only for finite
    vectors of the bound dimension and a nonnegative scale, not for containment.

    The record reproduces its probes: ``CoefficientProbeOptions(bounds=g.bounds,
    center=g.center, scale=g.scale)`` gives the same probe rows, because an explicit center and
    scale take precedence over the defaults derived from the bounds, and infinite bounds clip
    nothing.

    Attributes
    ----------
    center : FloatArray
        Probe center in physical coordinates, shape ``(n_variables,)``, finite.
    scale : FloatArray
        Probe half-steps, shape ``(n_variables,)``, finite and nonnegative. Zero marks a fixed
        coordinate.
    bounds : Bounds
        Declared probe domain with ``bounds.dimension == n_variables``. ``-inf`` and ``+inf``
        mark an absent bound; without probe bounds, every entry is infinite.

    Notes
    -----
    The record holds at most ``4 * n_variables`` floats: ``center``, ``scale``, and the two bound
    vectors. A geometry built from supplied probe bounds shares that :class:`Bounds` record, so
    it adds only ``2 * n_variables`` floats.
    """

    center: FloatArray
    scale: FloatArray
    bounds: Bounds

    def __post_init__(self) -> None:
        """Validate the geometry vectors against the domain and store read-only copies.

        No explicit inputs. The initialized fields are documented on :class:`ProbeGeometry`.

        Returns
        -------
        None
            The method validates and initializes this ProbeGeometry instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            ``bounds`` is not a Bounds record.
        ValueError
            ``center`` or ``scale`` is not a finite real vector of length ``bounds.dimension``,
            or ``scale`` has a negative entry.
        """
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
        """Indices of the coordinates that the probes move.

        The property has no explicit inputs. It reads ``scale`` from this ProbeGeometry instance.
        A property, not a stored field, cannot disagree with ``scale``.

        Returns
        -------
        IntArray
            Zero-based ``numpy.int64`` indices of the coordinates with positive scale, in
            ascending order. The array is empty when every coordinate is fixed.
        """
        return np.flatnonzero(self.scale > 0.0).astype(np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class FunctionEvaluation(ImmutableArrayRecord):
    """Own adapter values and retain evaluator-specific metadata.

    The record copies numerical callback values into read-only storage and retains optional
    application-specific metadata. Tuple values preserve separate output groups for coefficient
    recovery.

    The numerical values use independent read-only copies. Metadata remains the supplied object,
    so this record does not copy or freeze its application-specific contents. These numerical
    values cannot be changed through array assignment; they are immutable snapshots. Metadata that
    records input sources and probe settings supplies provenance, the record of how values were
    produced.

    Parameters
    ----------
    values : array_like or tuple of array_like
        Numerical output arrays copied into read-only storage. Each array uses
        one sample per row; a tuple retains separate output groups.
    metadata : object | None
        Application-specific evaluator evidence retained as the same object when supplied.
    """

    values: ArrayLike | tuple[ArrayLike, ...]
    metadata: object | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Own numeric values while preserving tuple output-group semantics.

        No explicit inputs. The initialized fields are documented on :class:`FunctionEvaluation`.

        Returns
        -------
        None
            The method validates and initializes this FunctionEvaluation instance in place. It
            returns no value.
        """
        values = (
            tuple(as_float_array(value, name="values") for value in self.values)
            if isinstance(self.values, tuple)
            else as_float_array(self.values, name="values")
        )
        object.__setattr__(self, "values", values)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class CoefficientEvaluation(ImmutableArrayRecord):
    """Structured probe points, normalized callback outputs, and metadata.

    The record retains physical probe coordinates, normalized output groups, and optional adapter
    metadata.
    points has shape ``(n_samples, n_variables)``. Each outputs entry has shape
    ``(n_samples, n_outputs_in_group)``. The tuple preserves separate output groups.
    These records explain which callback samples produced a recovered coefficient model.
    """

    points: FloatArray
    outputs: tuple[FloatArray, ...]
    metadata: object | None = None

    def __post_init__(self) -> None:
        """Retain real probe coordinates and normalized real callback columns.

        No explicit inputs. The initialized fields are documented on :class:`CoefficientEvaluation`.

        Returns
        -------
        None
            The method validates and initializes this CoefficientEvaluation instance in place. It
            returns no value.
        """
        object.__setattr__(self, "points", as_float_array(self.points, name="points"))
        object.__setattr__(
            self, "outputs", tuple(as_float_array(value, name="outputs") for value in self.outputs)
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class AffineCoefficients(ImmutableArrayRecord):
    """Coefficients for ``f(x) = linear @ x + constant``.

    The record stores one linear coefficient row and constant per output column.
    The affine (linear terms plus a constant) model evaluates design dependence through
    first-order terms only.

    Attributes
    ----------
    linear : FloatArray
        Output-major coefficient matrix with shape ``(n_outputs, n_variables)``.
        Row j contains the linear coefficients for output j.
    constant : FloatArray
        Constant offsets with shape ``(n_outputs,)``, one for each output.
    evaluation : CoefficientEvaluation | None
        Retained probe rows, callback outputs, and adapter metadata of the recovery that
        produced the model. ``None`` when ``retain_probes`` is False, for an absent callback, or
        for a hand-built record. Keyword-only, default None, excluded from comparison.
    geometry : ProbeGeometry | None
        The probe geometry of the recovery that produced the model; ``None`` for an absent
        callback or a hand-built record. It does not depend on ``retain_probes``. All models of
        one recovery share one record. Keyword-only, default None, excluded from comparison.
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
        """Require real coefficient data; keep its shape and its NaN and infinity markers.

        No explicit inputs. The initialized fields are documented on :class:`AffineCoefficients`.

        Returns
        -------
        None
            The method validates and initializes this AffineCoefficients instance in place. It
            returns no value.
        """
        object.__setattr__(self, "linear", as_float_array(self.linear, name="linear"))
        object.__setattr__(self, "constant", as_float_array(self.constant, name="constant"))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class QuadraticCoefficients(AffineCoefficients):
    """Output-major quadratic, linear, and constant coefficients.

    For output j, the model value is ``x.T @ quadratic[j] @ x + linear[j] @ x + constant[j]``.
    The record stores one symmetric quadratic matrix for each output, with inherited linear rows
    and constants.
    The model does not use the one-half factor of standard quadratic programs.
    Symmetric off-diagonal terms together give the coefficient of a coordinate cross product.

    Attributes
    ----------
    quadratic : FloatArray
        Tensor with shape ``(n_outputs, n_variables, n_variables)``.
        Each ``quadratic[j]`` is a symmetric matrix for one output.
    """

    quadratic: FloatArray

    def __post_init__(self) -> None:
        """Require real quadratic data and real affine (linear terms plus a constant) terms.

        No explicit inputs. The initialized fields are documented on :class:`QuadraticCoefficients`.

        Returns
        -------
        None
            The method validates and initializes this QuadraticCoefficients instance in place. It
            returns no value.
        """
        object.__setattr__(self, "quadratic", as_float_array(self.quadratic, name="quadratic"))
        AffineCoefficients.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class ProgramCoefficients(ImmutableArrayRecord):
    """Standard-form linear and quadratic program coefficients.

    The record stores standard linear program (LP) or quadratic program (QP) coefficients and
    affine (linear terms plus a constant) constraints. The standard objective uses half the
    quadratic form, so its quadratic matrix is the objective Hessian.

    The objective is ``0.5 * x.T @ quadratic @ x + linear @ x + constant``.
    The constraints are ``equality @ x == equality_bound`` and
    ``inequality @ x <= inequality_bound``.

    Attributes
    ----------
    quadratic : FloatArray | None
        Symmetric quadratic coefficient matrix.
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model.
    equality : FloatArray
        Affine equality coefficient rows.
    equality_bound : FloatArray
        Right-hand side vector for equality @ x == equality_bound.
    inequality : FloatArray
        Affine inequality coefficient rows.
    inequality_bound : FloatArray
        Right-hand side vector for inequality @ x <= inequality_bound.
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
        """Normalize real program coefficients and protect independent numerical copies.

        The method keeps absent quadratic data as None and preserves coefficient array shapes.
        Solver-specific model constructors perform the later dimension and finite-value checks.

        No explicit inputs. The initialized fields are documented on :class:`ProgramCoefficients`.

        Returns
        -------
        None
            The method validates and initializes this ProgramCoefficients instance in place. It
            returns no value.
        """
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
    """Recover affine (linear terms plus a constant) coefficients from centered, scaled probes.

    The function returns models for each callback output group, expressed in the original design
    coordinates. It computes linear coefficients from differences between the center and one
    scaled probe per free coordinate. Exact recovery assumes affine dependence on the free
    coordinates. For other callbacks, the samples define an interpolating affine model rather than a
    global identity. An absent callback or empty callback sequence returns empty coefficients.

    A callback takes rows with shape ``(n_samples, n_variables)`` and returns one output row per
    sample. Each result follows the output-group shape rule of
    :func:`designoptpy.core.arrays.as_output_group`. A vector with one entry per sample is one
    output column. The empty vector is a group without columns.
    A sequence of callbacks contributes columns to one output group.
    A tuple returned by one callback instead defines separate output groups and coefficient models.
    Output groups and column counts must remain stable between probe batches.
    An evaluation adapter controls callback evaluation and optional evidence.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Batched callback returning real values with shape ``(n_samples, n_outputs)``
        or scalar-per-row shape ``(n_samples,)``. A callback may return a tuple
        of these arrays for separate output groups. Each callback in a sequence
        returns one such array; their columns are combined into one model.
    n_dimension : int
        Positive number of design variables.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Optional ``(callback, points) -> values`` adapter for each probe batch.
        The adapter returns the callback output layout, or a FunctionEvaluation containing that
        layout and metadata. ``points`` uses one design per row. If omitted, the function calls
        each callback directly.
    probe_options : CoefficientProbeOptions | None
        Domain, center/scale, chunk size, row cap, and evidence retention.
        Coefficients are returned in original coordinates. Fixed coordinates
        remain fixed and receive zero coefficients because their independent
        coefficients cannot be identified within the restricted domain.
        The recovery needs ``n_free + 1`` probe rows, where ``n_free`` counts the coordinates
        with positive scale. ``max_evaluations`` caps these rows.

    Returns
    -------
    AffineCoefficients | tuple[AffineCoefficients, ...]
        One model for a single output group, or a tuple for multiple groups.
        Each model stores linear shape ``(n_outputs, n_variables)`` and constant
        shape ``(n_outputs,)`` for that group's output columns. Every coefficient is finite.
        Every model of one call carries the same :class:`ProbeGeometry` in ``geometry``.
        An absent callback gives ``geometry=None``.

    Raises
    ------
    ValueError
        The probe geometry is invalid, rounding materially changes a probe offset, the output
        schema changes between batches, or a recovered coefficient is not finite.
        The required probe rows exceed ``max_evaluations``; this check runs after the geometry
        checks and before any callback runs.

    Warns
    -----
    RuntimeWarning
        Every recovered coefficient of an output is zero while the floating-point spacing of its
        center value exceeds the largest probe scale. The output is then a constant, or it depends
        on the design below the response resolution. The model is still returned.

    Notes
    -----
    A probe step changes a callback value only when the change exceeds the spacing of the value,
    ``spacing(|f|)``. A coefficient smaller than ``spacing(|f|) / scale`` therefore cannot change
    any probe value, and recovery returns zero for it. Increase the probe scale, or subtract a
    known offset from the callback, to resolve such a dependence.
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
    """Recover symmetric quadratic, linear, and constant coefficients.

    The function returns quadratic models for callbacks assumed to be quadratic in the design
    coordinates. It uses positive and negative coordinate probes for linear and diagonal terms,
    then paired probes for cross terms. It transforms the recovered centered model back to
    original coordinates. Exactness
    depends on the polynomial assumption and floating-point arithmetic.

    A callback takes rows with shape ``(n_samples, n_variables)`` and returns one output row per
    sample. Each result follows the output-group shape rule of
    :func:`designoptpy.core.arrays.as_output_group`. A vector with one entry per sample is one
    output column. The empty vector is a group without columns.
    A sequence of callbacks contributes columns to one output group.
    A tuple returned by one callback instead defines separate output groups and coefficient models.
    Output groups and column counts must remain stable between probe batches.
    An evaluation adapter controls callback evaluation and optional evidence.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Batched callback returning real values with shape ``(n_samples, n_outputs)``
        or scalar-per-row shape ``(n_samples,)``. A callback may return a tuple
        of these arrays for separate output groups. Each callback in a sequence
        returns one such array; their columns are combined into one model.
    n_dimension : int
        Positive number of design variables.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Optional ``(callback, points) -> values`` adapter for each probe batch.
        The adapter returns the callback output layout, or a FunctionEvaluation containing that
        layout and metadata. ``points`` uses one design per row. If omitted, the function calls
        each callback directly.
    probe_options : CoefficientProbeOptions | None
        Domain, center/scale, chunk size, row cap, and evidence retention.
        Coefficients are returned in original coordinates. Fixed coordinates
        remain fixed and receive zero coefficients because their independent
        coefficients cannot be identified within the restricted domain.
        The recovery needs ``(n_free + 1) * (n_free + 2) / 2`` probe rows, where ``n_free``
        counts the coordinates with positive scale. ``max_evaluations`` caps these rows.

    Returns
    -------
    QuadraticCoefficients | tuple[QuadraticCoefficients, ...]
        One model for a single output group, or a tuple for multiple groups.
        Each model stores quadratic shape ``(n_outputs, n_variables, n_variables)``,
        linear shape ``(n_outputs, n_variables)``, and constant shape ``(n_outputs,)``.
        Every coefficient is finite and each quadratic matrix is symmetric.
        Every model of one call carries the same :class:`ProbeGeometry` in ``geometry``.
        An absent callback gives ``geometry=None``.

    Raises
    ------
    ValueError
        The probe geometry is invalid, rounding materially changes a probe offset, or the output
        schema changes between batches. A quadratic coefficient underflows below the normal
        float64 range during the coordinate transform, or a coefficient is not finite.
        The required probe rows exceed ``max_evaluations``; this check runs after the geometry
        checks and before any callback runs.

    Warns
    -----
    RuntimeWarning
        Every recovered coefficient of an output is zero while the floating-point spacing of its
        center value exceeds the largest probe scale. The model is still returned; see the Notes
        of :func:`extract_affine_coefficients`.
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
    """Reject an operation whose planned design rows exceed ``max_evaluations``.

    The function returns normally when ``options.max_evaluations`` is None or at least
    ``required``. Otherwise it raises ``ValueError`` with one of two fixed messages, one per
    operation. The callers check before they build or evaluate any row, so a rejected operation
    calls no callback.

    The required rows are fixed by the inputs before any work. A partial probe set cannot define
    any model, because every interpolation equation needs every probe row. A cap below the
    required rows is therefore an input conflict, not a budget stop with a partial result.

    Parameters
    ----------
    required : int
        Nonnegative number of design rows that the operation evaluates once.
    options : CoefficientProbeOptions
        Probe controls whose ``max_evaluations`` sets the cap.
    operation : {"recovery", "validation"}
        ``"recovery"`` for the probe rows of one coefficient recovery, ``"validation"`` for the
        four designs of one program validation.

    Returns
    -------
    None
        The function returns no value when the rows fit within the cap.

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
    """Recover a symmetric quadratic model from structured probe values.

    The function returns the center value, odd coordinate differences, diagonal second
    differences, and symmetric mixed coefficients. A paired probe isolates a cross term after
    subtracting both single-coordinate contributions.

    The probes use scaled coordinates ``u`` and the model ``c + b @ u + u.T @ Q @ u``. With the
    probe values f(+e_i) and f(-e_i), ``b_i = (f(+e_i) - f(-e_i)) / 2`` and
    ``Q_ii = ((f(+e_i) - c) + (f(-e_i) - c)) / 2``. With f(e_i + e_j),
    ``Q_ij = Q_ji = (f(e_i + e_j) - f(e_i) - f(e_j) + c) / 2``. These differences are exact for
    a quadratic callback, apart from floating-point roundoff.

    The diagonal formula is the centered form of ``(f(+e_i) + f(-e_i)) / 2 - c``. It subtracts the
    center value before the sum, so ``f(+e_i) + f(-e_i)`` cannot overflow for large values, and a
    large constant cancels before the two changes are added.

    Parameters
    ----------
    values : FloatArray
        Probe outputs, shape (n_probes, n_outputs). Row 0 is the center. Then each coordinate
        gives the rows ``+e_i`` and ``-e_i``, and each pair ``i < j`` gives one row
        ``e_i + e_j``, in the row-major order of the upper triangle (``np.triu_indices``).
    n_dimension : int
        Number of probed (free) coordinates.
    evaluation : CoefficientEvaluation | None
        Retained probe evidence to attach to the model, or None.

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
    """Resolve the probe center, the probe steps, and the declared probe domain.

    The function returns finite center and scale vectors with the declared bounds. Its
    ``free_coordinates`` are the coordinates that can move. It uses midpoint and half-width
    values for finite intervals and zero scale for fixed coordinates. It rejects probes outside
    bounds or probe offsets that rounding changes materially.

    Defaults without an explicit center or scale:

    - A finite interval uses its midpoint and half width.
    - A single finite bound uses a center one unit inside it and unit scale.
    - No bound uses center 0 and scale 1.

    An explicit scale always takes precedence. An explicit center with bounds and no explicit
    scale uses ``min(center - lower, upper - center)``, the largest symmetric scale that stays
    inside the bounds. That minimum is finite when one bound is finite. Only a coordinate with
    both bounds infinite gets unit scale. A derived zero scale on a coordinate with positive
    bound width raises ``ValueError``. The center then lies on a bound, and a zero scale would
    report a zero coefficient for a coordinate that can move.

    Every probe ``center +/- scale`` must lie inside the bounds, up to the rounding allowance
    ``4 * spacing(|center| + scale)``. Midpoint arithmetic can put a probe a few rounding units
    outside a bound, for example on ``[0.1, 0.7]``. :func:`_probe_outputs` clips the probe rows to
    the bounds, and the offset check below uses the clipped probes.

    Recovery divides each probe difference by the nominal offset ``factor * scale``. The stored
    probe coordinate ``center + factor * scale`` is rounded, so its realized offset can differ.
    The normalized realized offset is ``((center + factor * scale) - center) / scale``. For each
    free coordinate and each probe factor, it must be within ``max(1e-6 * |factor|, 32 * eps)``
    of ``factor``. Here eps is the float64 machine epsilon. A larger difference would
    give wrong coefficients without a signal, for example a slope of 4/3 instead of 1 at center
    1e16 and scale 3. This is the representability rule of the derivative stencils. Realized
    offsets near the nonzero factors also make every probe row distinct.

    Parameters
    ----------
    dimension : int
        Number of design coordinates.
    options : CoefficientProbeOptions
        Probe bounds, optional center and scale, batch size, and retention setting.
    factors : tuple[float, ...]
        Probe offsets in units of the scale. The value is ``(1.0,)`` for affine recovery and
        validation. It is ``(1.0, -1.0)`` for quadratic recovery, whose paired probes reuse the
        ``+1`` offsets.

    Returns
    -------
    ProbeGeometry
        Finite probe center and finite nonnegative half-steps, shape (dimension,), where zero
        marks a fixed coordinate. Its bounds are ``options.bounds`` (the same record) or, without
        probe bounds, infinite bounds.

    Raises
    ------
    ValueError
        The geometry has another width, is not finite, or leaves the bounds. The geometry puts
        the center on a bound of a movable coordinate without an explicit scale, or rounding
        materially changes a probe offset. All checks run before any callback evaluation.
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
    """Evaluate sparse probe descriptions in bounded chunks with one sample per row.

    The function builds physical probe batches from sparse coordinate changes and collects each
    stable output group. When bounds exist, it clips the probe rows to the probe bounds. This
    removes only the rounding that :func:`_probe_geometry` allows. The function requires output
    groups and widths to remain fixed across batches. Chunking limits the number of callback rows
    submitted at once.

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
        Batch size and probe retention setting.
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter that receives each probe batch.

    Returns
    -------
    outputs : tuple[FloatArray, ...]
        One finite matrix per output group, shape (n_probes, n_columns), in descriptor order.
    evaluation : CoefficientEvaluation | None
        Retained probe rows, outputs, and adapter metadata, or None when probes are not retained.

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

    The function issues one RuntimeWarning that lists each output whose recovered coefficients
    are all exactly zero while ``spacing(|center value|)`` exceeds the largest free probe scale.
    It returns without a warning when no coordinate is free or no output meets this condition.

    A probe step changes a callback value only when the change exceeds the spacing of the value.
    A coefficient smaller than ``spacing(|f|) / scale`` therefore cannot change a probe value. Zero
    coefficients then mean a constant output or an unresolved dependence; the probes cannot tell
    which. A warning with the returned model states exactly what is known: raising would reject a
    valid constant, and silence would hide an unresolved slope. The condition compares the value
    spacing with the coordinate scale, so it implicitly assumes coefficients of unit size.

    Parameters
    ----------
    free : list[int]
        Indices of the probed coordinates.
    scale : FloatArray
        Probe half-steps, shape (n_variables,).
    center_values : FloatArray
        Callback value of each output at the probe center, shape (n_outputs,).
    all_zero : NDArray[np.bool_]
        True for each output whose recovered coefficients are all zero, shape (n_outputs,).
    stacklevel : int
        Warning stack level that points at the caller of the public extractor.

    Returns
    -------
    None
        The function optionally issues a RuntimeWarning. It leaves all coefficient arrays
        unchanged.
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
    """Convert affine (linear plus constant) probe differences to original coordinates.

    The function divides probe output differences by physical coordinate scales and subtracts the
    center offset from the constant. Fixed coordinates receive zero independent coefficients because
    the restricted domain cannot identify their separate effects.

    Parameters
    ----------
    values : FloatArray
        Probe outputs, shape (1 + n_free, n_outputs): the center, then one ``+e_i`` probe per
        free coordinate, in the ascending order of ``geometry.free_coordinates``.
    geometry : ProbeGeometry
        Probe center and half-steps, shape (n_variables,), with the declared domain. The model
        carries this record.
    evaluation : CoefficientEvaluation | None
        Retained probe evidence to attach, or None.

    Returns
    -------
    AffineCoefficients
        Finite linear rows, shape (n_outputs, n_variables), and finite constants, shape
        (n_outputs,), in original coordinates, with ``geometry`` attached.

    Raises
    ------
    ValueError
        A transformed coefficient is not finite, for example because a tiny scale makes a
        quotient overflow.

    Warns
    -----
    RuntimeWarning
        For an output, every difference is zero while the probe step is below the floating-point
        spacing of the center value. The callback resolution then cannot tell a constant from a
        design dependence. The warning points at the caller of the public extractor.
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
    """Transform a centered/scaled polynomial back to original coordinates.

    The function rescales the free-coordinate quadratic matrix and adjusts linear and constant
    terms for the original center. The polynomial remains equivalent after reversing its centered
    coordinate transformation.

    Let ``u = (x - center) / scale`` and let the scaled model be ``c + b @ u + u.T @ Q @ u``.
    The original model then has three parts. The quadratic matrix is
    ``R = Q / outer(scale, scale)``. The linear row is ``b / scale - 2 * R @ center``. The
    constant is ``c - (b / scale) @ center + center.T @ R @ center``. Fixed coordinates get zero
    rows and columns.

    The function forms ``R`` in two divisions: rows by ``scale_i``, then columns by ``scale_j``.
    A nonzero entry
    whose intermediate quotient falls below the smallest normal float64 value has lost
    precision or vanished. The two halves of a symmetric pair can then round differently, for
    example ``Q_12 = 5e-251`` but ``Q_21 = 0`` for scales 1e-100 and 1e100. The function rejects
    this case and every coefficient that is not finite, instead of returning an asymmetric or
    nonfinite model.

    Parameters
    ----------
    model : QuadraticCoefficients
        Model in scaled free coordinates, in the ascending order of
        ``geometry.free_coordinates``.
    geometry : ProbeGeometry
        Probe center and half-steps, shape (n_variables,), with the declared domain. The
        returned model carries this record.
    evaluation : CoefficientEvaluation | None
        Retained probe evidence to attach, or None.

    Returns
    -------
    QuadraticCoefficients
        Equivalent finite model in original coordinates, without the one-half factor, with
        ``geometry`` attached.

    Raises
    ------
    ValueError
        A nonzero quadratic entry underflows below the normal float64 range in the row
        division, or a transformed coefficient is not finite.

    Warns
    -----
    RuntimeWarning
        For an output, every recovered term is zero while the probe step is below the
        floating-point spacing of the center value. The warning points at the caller of the
        public extractor.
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
    """Recover and validate standard-form linear or quadratic program data.

    The function recovers one scalar objective and affine (linear terms plus a constant)
    inequality and equality coefficient rows. When validation is enabled, it compares the model
    with independent callback samples: values and changes between samples, for the objective and
    for every constraint. Finite sample agreement supports the requested model assumption without
    proving polynomial degree.

    This portable numeric route checks model consistency at finite samples; it
    does not certify polynomial degree or replace exact symbolic proof. For example, a degree-5
    polynomial that vanishes at every probe and validation point passes as the zero model. Use
    :func:`extract_program_coefficients_symbolic` for an exact degree check of callbacks written
    with arithmetic operations. This route supports vector functions, function sequences, and
    caller-supplied evaluation adapters while rejecting expressions that do not match the
    requested affine/quadratic model at independent validation points.

    Parameters
    ----------
    objective : BatchedFunction
        Objective callback evaluated at points with one sample per row.
    inequality_constraints : BatchedFunction | Sequence[BatchedFunction] | None
        Optional affine residual callback, sequence of callbacks, or vector-valued
        callback for inequalities of the form ``g(x) <= 0``. Each result row
        corresponds to one sample.
    equality_constraints : BatchedFunction | Sequence[BatchedFunction] | None
        Optional affine residual callback, sequence of callbacks, or vector-valued
        callback for equalities of the form ``h(x) == 0``. Each result row
        corresponds to one sample.
    n_dimension : int
        Positive number of design variables.
    programming : str
        ``"linear"`` to extract an affine objective or ``"quadratic"`` to
        recover a quadratic objective; constraints remain affine in both modes.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Shared adapter for every callback unless an objective or constraint adapter is supplied.
    objective_evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter used only for objective probes and validation.
    constraint_evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter used only for inequality/equality probes and validation.
    validate : bool
        When true, the function compares the recovered model with callback values at the center
        and three additional bounded validation points. These sampled checks cannot prove
        polynomial degree.
    tolerance : float
        Positive finite relative and absolute tolerance used by the validation
        comparisons, default 1e-8. Objective and constraint changes are checked separately from
        offsets. Zero is not accepted: it would demand bit-exact agreement and reject a valid
        model for the rounding of its recovered coefficients. The value is checked also when
        ``validate`` is False.
    probe_options : CoefficientProbeOptions | None
        Domain, centered/scaled probes, chunking, row cap, and evidence retention,
        applied to extraction and independent validation alike.
        Its ``max_evaluations`` caps each recovery and each validation operation. With
        ``validate`` true, a cap below the four validation rows raises before any callback runs.

    Returns
    -------
    ProgramCoefficients
        Recovered coefficient model or models matching the callback outputs.

    Raises
    ------
    ValueError
        The inputs or probe geometry are invalid, a coefficient is not representable, or
        validation finds a callback that disagrees with the requested model.
        A recovery needs more probe rows than ``max_evaluations``, or ``validate`` is true and
        ``max_evaluations`` is below the four validation rows. Each rejection happens before any
        callback runs: the validation check comes first, and the objective recovery comes next
        and needs at least as many rows as each affine constraint recovery.

    Warns
    -----
    RuntimeWarning
        Recovery cannot resolve the design dependence of an output at the callback's
        floating-point resolution; see :func:`extract_affine_coefficients`.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    probe_options = probe_options or CoefficientProbeOptions()
    mode = programming.casefold()
    if mode not in {"linear", "quadratic"}:
        raise ValueError("programming must be 'linear' or 'quadratic'")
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
    """Extract and vertically stack coefficients from constraint callbacks.

    The function stacks recovered affine (linear terms plus a constant) rows and constants from
    the constraint callback groups. An absent callback returns empty rows while retaining the
    declared design width.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Constraint callback, callback sequence, or None for no constraint of this kind.
    n_dimension : int
        Number of design coordinates.
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter for the probe batches.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch controls.

    Returns
    -------
    linear : FloatArray
        Constraint rows in original coordinates, shape (n_constraints, n_dimension).
    constant : FloatArray
        Residual constants, shape (n_constraints,). A residual is ``linear @ x + constant``.
    evaluation : CoefficientEvaluation | None
        Retained probe evidence of the first output group, or None.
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
    symbols in place of a numeric design batch. It expands the returned expressions. For
    ``programming="linear"``, it requires a constant objective gradient. For
    ``programming="quadratic"``, it requires a constant objective Hessian, the matrix of second
    derivatives. It requires a constant Jacobian, the matrix of first derivatives, for every
    constraint. Then it evaluates the derivatives and values at the origin and converts them to
    float64. It returns the same record as :func:`extract_program_coefficients`, without probe
    evidence and without callback samples.

    The objective is ``0.5 * x.T @ quadratic @ x + linear @ x + constant``, so ``quadratic`` is
    the Hessian; ``quadratic`` is None for linear programming. Inequality callbacks describe
    ``g(x) <= 0`` and equality callbacks describe ``h(x) == 0``. The record stores them as
    ``inequality @ x <= inequality_bound`` and ``equality @ x == equality_bound``; each bound is
    the negative constant term.

    A polynomial has degree at most one exactly when its gradient is constant, and degree at most
    two exactly when its Hessian is constant. Symbolic differentiation tests this identity for
    every design, not at finitely many samples. The numeric routes cannot prove the degree. The
    polynomial ``x (x - 1) (x + 0.73) (x - 0.4893) (x + 0.7191)`` vanishes at every numeric
    recovery and validation point, so numeric extraction accepts the zero affine model. Its
    symbolic gradient depends on x, so this function rejects it.

    Assumptions and limits: a callback must use operations that accept SymPy symbols. Arithmetic
    (``+``, ``-``, ``*``, ``/``, ``**``, ``@``), indexing, sums, and SymPy functions work. NumPy
    functions such as ``np.sin`` and ``np.exp``, value comparisons, branches on values, and float
    conversion do not. Float coefficients become SymPy floats, and their conversion back to
    float64 keeps representable values. SymPy is an optional dependency: install
    ``designoptpy-point[symbolic]``.

    Parameters
    ----------
    objective : SymbolicFunction
        Callback that receives the symbolic design array, shape (1, n_dimension), and returns
        one scalar expression, as a scalar or a one-element row.
    inequality_constraints : SymbolicFunction | Sequence[SymbolicFunction] | None
        Callback, callback sequence, or None for affine residuals ``g(x) <= 0``. A callback
        returns one expression or one row of expressions; a tuple of rows gives several groups,
        which are stacked in order.
    equality_constraints : SymbolicFunction | Sequence[SymbolicFunction] | None
        Callback, callback sequence, or None for affine residuals ``h(x) == 0``, with the same
        output rules as the inequality callbacks.
    n_dimension : int
        Positive number of design variables.
    programming : str
        ``"linear"`` for an affine objective or ``"quadratic"`` for a quadratic objective;
        constraints are affine in both modes. Matching ignores letter case.

    Returns
    -------
    ProgramCoefficients
        Finite float64 coefficients. ``quadratic`` has shape (n_dimension, n_dimension) or is
        None. ``linear`` has shape (n_dimension,). ``constant`` is a scalar. Constraint rows have
        shape (n_constraints, n_dimension), and bounds have shape (n_constraints,). An absent
        constraint group gives zero rows. Rows keep the callback and expression order.

    Raises
    ------
    ImportError
        SymPy is not installed. The message names sympy and the designoptpy-point[symbolic] extra.
    TypeError
        A callback uses an operation that does not accept SymPy symbols.
    ValueError
        ``programming`` or ``n_dimension`` is invalid, or the objective is not one scalar. An
        output has more than one row. A derivative that must be constant depends on a symbol, or
        a coefficient is not a finite real number.
    """
    sympy = _import_sympy()
    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    mode = programming.casefold()
    if mode not in {"linear", "quadratic"}:
        raise ValueError("programming must be 'linear' or 'quadratic'")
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
    """Import SymPy, the optional symbolic dependency, or raise an error that names it.

    The function imports the module only when the symbolic route runs, so the base installation
    of designoptpy-point does not need SymPy.

    No inputs.

    Returns
    -------
    ModuleType
        The imported ``sympy`` module.

    Raises
    ------
    ImportError
        SymPy is not installed. The message names sympy and the designoptpy-point[symbolic] extra.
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

    The function accepts a scalar expression, a one-row array, or a tuple of such outputs
    (separate groups, which are concatenated in order). A one-dimensional vector is one row with
    one expression per entry, as in the output-group rule for one sample. The function expands
    each expression, so equal polynomials have one canonical form before differentiation.

    Parameters
    ----------
    sympy : ModuleType
        The imported SymPy module.
    function : SymbolicFunction
        Callback evaluated at the symbolic design.
    design : NDArray[np.object_]
        Symbolic design array, shape (1, n_variables).
    name : str
        Output name used in error messages.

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
    """Return exact affine rows and constants of symbolic constraint callbacks.

    The function combines the expressions of every callback in order. It requires each expression
    to have a constant Jacobian; an affine expression, a weighted sum of variables plus a
    constant, has exactly this property. Its Jacobian gives the row, and its value at the origin
    gives the constant term.

    Parameters
    ----------
    sympy : ModuleType
        The imported SymPy module.
    function : SymbolicFunction | Sequence[SymbolicFunction] | None
        Constraint callback, callback sequence, or None.
    design : NDArray[np.object_]
        Symbolic design array, shape (1, n_variables).
    symbols : list[Expr]
        Design symbols in coordinate order.
    name : str
        Constraint kind used in error messages.

    Returns
    -------
    rows : FloatArray
        Constraint rows, shape (n_constraints, n_variables); zero rows when absent.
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
    """Convert a constant SymPy expression to a finite float64 value.

    Parameters
    ----------
    value : Expr
        Expression without free symbols.
    name : str
        Coefficient name used in error messages.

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
    """Check extracted coefficients against callback values at validation points.

    The function compares the coefficient objective and residual predictions with callback values
    at bounded validation points. For the objective and for every constraint column, check changes
    from the first point separately from offsets, so a large constant cannot hide a wrong design
    dependence.

    The four validation points come from :func:`_validation_designs`: the probe center and three
    fixed off-center patterns, scaled by the probe half-steps. Recovery also evaluates the center,
    so the center repeats a probe. The off-center points use fractional half-steps, unlike the
    recovery probes, so they usually test the model on designs that did not define it. Fixed
    (zero-scale) coordinates can make an off-center point repeat a probe. Agreement at these
    points is evidence for the polynomial assumption; it is not a proof.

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
        Probe geometry and batch controls.

    Returns
    -------
    None
        The function returns normally when all sampled comparisons agree. It raises on
        inconsistent callback outputs or model predictions.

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

    The function returns the probe center followed by three fixed off-center patterns, each scaled
    by the probe half-steps of :func:`_probe_geometry` and clipped to the probe bounds when bounds
    exist. With ``base = linspace(-0.73, 0.91, n)``, the patterns are ``base``, ``-0.41 * base +
    0.19``, and ``0.67 * base - 0.23``. Both numeric validation routes use this one rule:
    :func:`extract_program_coefficients` and the callback program wrappers.

    The center is the reference design, so the three other rows give three independent changes
    for the change comparison of :func:`_model_values_match`. Each pattern entry has magnitude
    below one, and the probe domain ``center +/- scale`` lies inside the bounds. The designs
    therefore stay where the callback is defined; clipping only removes rounding. The fractional
    patterns differ from the unit recovery probes, so they test the model on new designs.

    Parameters
    ----------
    n_dimension : int
        Number of design coordinates.
    probe_options : CoefficientProbeOptions
        Probe bounds, center, and scale.

    Returns
    -------
    FloatArray
        Validation designs, shape (4, n_dimension). Row 0 is the probe center.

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
    """Compare one output's levels and changes without hiding variation behind a constant.

    The function requires agreement with ``constant + x @ linear + 0.5 * x @ hessian @ x`` for one
    objective or constraint column. It compares changes from the first validation point
    separately from complete values. A large constant then cannot enlarge the requested
    variation tolerance. The function allows floating-point rounding of the two callback values
    used in each difference. Finite sampled agreement cannot prove a global polynomial identity.

    The level check is ``|actual - predicted| <= tolerance * max(1, |actual|, |predicted|)``,
    which scales with the larger value and keeps an absolute floor near zero. The change check
    compares ``actual - actual[0]`` with the predicted change, within ``tolerance * max(1,
    max|changes|) + 2 * eps * max(|actual|, |actual[0]|)``. The first term is relative to the
    observed variation; the second term allows the rounding of the two values that form each
    change.
    For example, with ``tolerance=1e-8`` the level tolerance of ``1e10 + x**2`` is about 100.
    This can hide the interpolation error of an affine model (at most 0.25 on [-1, 1]). The
    change tolerance is about 5e-6, mostly the rounding allowance, and cannot hide it.

    Parameters
    ----------
    points : FloatArray
        Validation designs with shape (n_samples, n_variables).
    actual : FloatArray
        Observed values of one output with shape (n_samples,).
    linear : FloatArray
        Linear coefficient vector with shape (n_variables,).
    constant : float
        Model constant.
    hessian : FloatArray | None
        Quadratic Hessian, or None for an affine model.
    tolerance : float
        Positive finite relative and absolute comparison tolerance.

    Returns
    -------
    bool
        True when both levels and design-dependent changes agree.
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
    """Evaluate validation callbacks in bounded batches with stable output groups.

    The function returns complete output groups in the supplied design-row order.
    It submits at most ``batch_size`` rows to each callback or adapter.
    It rejects changing group counts or column widths before combining batches.
    These checks preserve the sample and output meanings across chunk boundaries.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction]
        Callback or nonempty callback sequence to evaluate.
    points : FloatArray
        Nonempty validation matrix with one design per row.
    adapter : FunctionEvaluationAdapter | None
        Optional callback evaluator with adapter-specific evidence.
    options : CoefficientProbeOptions
        Callback batch size.

    Returns
    -------
    tuple[FloatArray, ...]
        Output matrices with the original row order and stable group widths.

    Raises
    ------
    ValueError
        Callback row counts, output groups, or column widths are inconsistent.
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
    """Evaluate callbacks and return their outputs with the adapter metadata.

    The function evaluates callbacks directly or through the supplied adapter. It combines
    callback sequences as output columns and preserves tuple outputs as separate groups. It
    builds no probe record; a caller that retains probes builds one record for all batches.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction]
        Callback, or nonempty callback sequence whose outputs form the columns of one group.
    points : FloatArray
        Design rows, shape (n_samples, n_variables).
    adapter : FunctionEvaluationAdapter | None
        Optional evaluation adapter. It can return a ``FunctionEvaluation`` with metadata.

    Returns
    -------
    outputs : tuple[FloatArray, ...]
        One finite matrix per output group, shape (n_samples, n_columns).
    metadata : object
        Adapter metadata: one value (None without metadata) for one callback, or a tuple with
        one entry per callback of a sequence.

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
    """Normalize one callback output to an aligned finite matrix with one sample per row.

    The function applies the output-group shape rule of
    :func:`designoptpy.core.arrays.as_output_group`.
    A vector with one entry per point becomes one column. For one point, a vector becomes one
    row and a scalar one value. The empty vector is a group without columns.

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
