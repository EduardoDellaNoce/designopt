"""Recover affine (linear terms plus a constant) and quadratic models from callback values.

Use probes in the declared physical design domain and retain optional probe evidence.
Finite probe comparisons check model consistency; they cannot prove a callback polynomial degree.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array, as_output_group
from designopt.core.validation import validate_integer
from designopt.point.problem import Bounds, _as_real_scalar

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]


@dataclass(frozen=True, slots=True, eq=False)
class CoefficientProbeOptions(ImmutableArrayRecord):
    """Physical probe domain, batch size, and retained evidence for coefficient recovery.

    Set the physical probe domain, the callback batch size, and the retained probe evidence.
    Centered and scaled probes keep finite intervals and fixed coordinates within the declared
    design domain.

    Parameters
    ----------
    bounds : Bounds | None
        Callback domain. Finite intervals use midpoint and half-width probes;
        fixed variables remain fixed with zero recovered coefficients.
    center, scale : FloatArray | None
        Optional original-coordinate center and per-variable nonnegative probe
        scale. Both must fit bounds. Omission retains origin/unit low-level probes.
    batch_size : int
        Maximum callback rows per probe batch.
    retain_probes : bool
        Retain physical probe coordinates and outputs in coefficient evidence.
        Each retained probe row stores ``n_variables + n_outputs`` float64 values.
        Let ``n_free`` count the movable variables. An affine model uses ``n_free + 1`` rows.
        A quadratic model uses ``(n_free + 1) * (n_free + 2) / 2`` rows.
    """

    bounds: Bounds | None = None
    center: FloatArray | None = None
    scale: FloatArray | None = None
    batch_size: int = 256
    retain_probes: bool = True

    def __post_init__(self) -> None:
        """Validate probe controls and protect optional center and scale vectors.

        Require a positive batch size and finite vector data before allocating probes.
        Store the batch size as a built-in integer, so a NumPy integer such as ``np.int8(100)``
        cannot overflow in the probe slice arithmetic.
        A zero scale keeps a fixed coordinate unchanged during coefficient recovery.
        """
        object.__setattr__(
            self, "batch_size", validate_integer(self.batch_size, "batch_size", minimum=1)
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


@dataclass(frozen=True, slots=True, eq=False)
class FunctionEvaluation(ImmutableArrayRecord):
    """Own adapter values and retain evaluator-specific metadata.

    Copy numerical callback values into read-only storage and retain optional application-specific
    metadata. Tuple values preserve separate output groups for coefficient recovery.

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
        """Own numeric values while preserving tuple output-group semantics."""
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

    Retain physical probe coordinates, normalized output groups, and optional adapter metadata.
    points has shape ``(n_samples, n_variables)``. Each outputs entry has shape
    ``(n_samples, n_outputs_in_group)``. The tuple preserves separate output groups.
    These records explain which callback samples produced a recovered coefficient model.
    """

    points: FloatArray
    outputs: tuple[FloatArray, ...]
    metadata: object | None = None

    def __post_init__(self) -> None:
        """Retain real probe coordinates and normalized real callback columns."""
        object.__setattr__(self, "points", as_float_array(self.points, name="points"))
        object.__setattr__(
            self, "outputs", tuple(as_float_array(value, name="outputs") for value in self.outputs)
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class AffineCoefficients(ImmutableArrayRecord):
    """Coefficients for ``f(x) = linear @ x + constant``.

    Store one linear coefficient row and constant per output column.
    The affine (linear terms plus a constant) model evaluates design dependence through
    first-order terms only.

    Attributes
    ----------
    linear : FloatArray
        Output-major coefficient matrix with shape ``(n_outputs, n_variables)``.
        Row j contains the linear coefficients for output j.
    constant : FloatArray
        Constant offsets with shape ``(n_outputs,)``, one for each output.
    """

    linear: FloatArray
    constant: FloatArray
    evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Require real coefficient data; keep its shape and its NaN and infinity markers."""
        object.__setattr__(self, "linear", as_float_array(self.linear, name="linear"))
        object.__setattr__(self, "constant", as_float_array(self.constant, name="constant"))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class QuadraticCoefficients(AffineCoefficients):
    """Output-major quadratic, linear, and constant coefficients.

    For output j, evaluate ``x.T @ quadratic[j] @ x + linear[j] @ x + constant[j]``.
    Store one symmetric quadratic matrix for each output, with inherited linear rows and constants.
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
        """Require real quadratic data and real affine (linear terms plus a constant) terms."""
        object.__setattr__(self, "quadratic", as_float_array(self.quadratic, name="quadratic"))
        AffineCoefficients.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class ProgramCoefficients(ImmutableArrayRecord):
    """Standard-form linear and quadratic program coefficients.

    Store standard linear program (LP) or quadratic program (QP) coefficients and affine (linear
    terms plus a constant) constraints. The standard objective uses half the quadratic form, so its
    quadratic matrix is the objective Hessian.

    The objective is ``0.5 * x.T @ quadratic @ x + linear @ x + constant``;
    constraints are ``equality @ x == equality_bound`` and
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

        Keep absent quadratic data as None and preserve coefficient array shapes.
        Solver-specific model constructors perform the later dimension and finite-value checks.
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

    Return models for each callback output group, expressed in the original design coordinates.
    Compute linear coefficients from differences between the center and one scaled probe per free
    coordinate. Exact recovery assumes affine dependence on the free coordinates. For other
    callbacks, the samples define an interpolating affine model rather than a global identity. An
    absent callback or empty callback sequence returns empty coefficients.

    A callback takes rows with shape ``(n_samples, n_variables)``.
    Return one output row per sample. Each result follows the output-group shape rule of
    :func:`designopt.core.arrays.as_output_group`: a vector with one entry per sample is one
    output column, and the empty vector is a group without columns.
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
        Return the callback output layout, or FunctionEvaluation containing that
        layout and metadata. points uses one design per row. If omitted, call
        each callback directly.
    probe_options : CoefficientProbeOptions | None
        Domain, center/scale, chunk size, and evidence retention.
        Coefficients are returned in original coordinates. Fixed coordinates
        remain fixed and receive zero coefficients because their independent
        coefficients cannot be identified within the restricted domain.

    Returns
    -------
    AffineCoefficients | tuple[AffineCoefficients, ...]
        One model for a single output group, or a tuple for multiple groups.
        Each model stores linear shape ``(n_outputs, n_variables)`` and constant
        shape ``(n_outputs,)`` for that group's output columns.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return AffineCoefficients(np.empty((0, n_dimension)), np.empty(0))
    controls = probe_options or CoefficientProbeOptions()
    center, scale, free = _probe_geometry(n_dimension, controls)
    descriptors: list[tuple[tuple[int, float], ...]] = [()] + [((index, 1.0),) for index in free]
    outputs, evaluation = _probe_outputs(
        function, descriptors, center, scale, controls, evaluation_adapter
    )
    result = tuple(
        _affine_from_values(values, center, scale, free, evaluation) for values in outputs
    )
    return result[0] if len(result) == 1 else result


def extract_quadratic_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    probe_options: CoefficientProbeOptions | None = None,
) -> QuadraticCoefficients | tuple[QuadraticCoefficients, ...]:
    """Recover symmetric quadratic, linear, and constant coefficients.

    Return quadratic models for callbacks assumed to be quadratic in the design coordinates. Use
    positive and negative coordinate probes for linear and diagonal terms, then paired probes for
    cross terms. Transform the recovered centered model back to original coordinates. Exactness
    depends on the polynomial assumption and floating-point arithmetic.

    A callback takes rows with shape ``(n_samples, n_variables)``.
    Return one output row per sample. Each result follows the output-group shape rule of
    :func:`designopt.core.arrays.as_output_group`: a vector with one entry per sample is one
    output column, and the empty vector is a group without columns.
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
        Return the callback output layout, or FunctionEvaluation containing that
        layout and metadata. points uses one design per row. If omitted, call
        each callback directly.
    probe_options : CoefficientProbeOptions | None
        Domain, center/scale, chunk size, and evidence retention.
        Coefficients are returned in original coordinates. Fixed coordinates
        remain fixed and receive zero coefficients because their independent
        coefficients cannot be identified within the restricted domain.

    Returns
    -------
    QuadraticCoefficients | tuple[QuadraticCoefficients, ...]
        One model for a single output group, or a tuple for multiple groups.
        Each model stores quadratic shape ``(n_outputs, n_variables, n_variables)``,
        linear shape ``(n_outputs, n_variables)``, and constant shape ``(n_outputs,)``.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return QuadraticCoefficients(
            np.empty((0, n_dimension)),
            np.empty(0),
            np.empty((0, n_dimension, n_dimension)),
        )
    controls = probe_options or CoefficientProbeOptions()
    center, scale, free = _probe_geometry(n_dimension, controls)
    descriptors: list[tuple[tuple[int, float], ...]] = [()]
    for dimension in free:
        descriptors.extend((((dimension, 1.0),), ((dimension, -1.0),)))
    pairs: list[tuple[int, int]] = []
    for first in range(len(free) - 1):
        for second in range(first + 1, len(free)):
            descriptors.append(((free[first], 1.0), (free[second], 1.0)))
            pairs.append((first, second))
    outputs, evaluation = _probe_outputs(
        function, descriptors, center, scale, controls, evaluation_adapter
    )
    result = tuple(
        _transform_quadratic(
            _quadratic_coefficients_from_values(values, len(free), pairs),
            center,
            scale,
            free,
            evaluation,
        )
        for values in outputs
    )
    return result[0] if len(result) == 1 else result


def _quadratic_coefficients_from_values(
    values: FloatArray,
    n_dimension: int,
    pairs: Sequence[tuple[int, int]],
    evaluation: CoefficientEvaluation | None = None,
) -> QuadraticCoefficients:
    """Recover a symmetric quadratic model from structured probe values.

    Return the center value, odd coordinate differences, diagonal second differences, and symmetric
    mixed coefficients. A paired probe isolates a cross term after subtracting both
    single-coordinate contributions.

    The probes use scaled coordinates ``u`` and the model ``c + b @ u + u.T @ Q @ u``. With the
    probe values f(+e_i) and f(-e_i), ``b_i = (f(+e_i) - f(-e_i)) / 2`` and
    ``Q_ii = (f(+e_i) + f(-e_i)) / 2 - c``. With f(e_i + e_j),
    ``Q_ij = Q_ji = (f(e_i + e_j) - f(e_i) - f(e_j) + c) / 2``. These differences are exact for
    a quadratic callback, apart from floating-point roundoff.

    Parameters
    ----------
    values : FloatArray
        Probe outputs, shape (n_probes, n_outputs). Row 0 is the center. Then each coordinate
        gives the rows ``+e_i`` and ``-e_i``, and each pair in ``pairs`` gives one row
        ``e_i + e_j``.
    n_dimension : int
        Number of probed (free) coordinates.
    pairs : Sequence[tuple[int, int]]
        Coordinate pairs ``(i, j)`` with ``i < j``, in probe order.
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
    linear = np.empty((n_output, n_dimension), dtype=np.float64)
    quadratic = np.zeros((n_output, n_dimension, n_dimension), dtype=np.float64)
    cursor = 1
    positive_values = np.empty((n_dimension, n_output), dtype=np.float64)
    for dimension in range(n_dimension):
        positive, negative = values[cursor], values[cursor + 1]
        cursor += 2
        positive_values[dimension] = positive
        linear[:, dimension] = (positive - negative) / 2.0
        quadratic[:, dimension, dimension] = (positive + negative) / 2.0 - constant
    for first, second in pairs:
        cross_total = values[cursor] - positive_values[first] - positive_values[second] + constant
        cursor += 1
        quadratic[:, first, second] = cross_total / 2.0
        quadratic[:, second, first] = cross_total / 2.0
    return QuadraticCoefficients(linear, constant, quadratic, evaluation=evaluation)


def _probe_geometry(
    dimension: int, options: CoefficientProbeOptions
) -> tuple[FloatArray, FloatArray, list[int]]:
    """Resolve bounded original coordinates and movable variable indices.

    Return finite center and scale vectors with indices of coordinates that can move.
    Use midpoint and half-width values for finite intervals and zero scale for fixed coordinates.
    Reject probes outside bounds or movements that floating-point arithmetic cannot represent.

    Defaults without an explicit center or scale: a finite interval uses its midpoint and half
    width; a single finite bound uses a center one unit inside it and unit scale; no bound uses
    center 0 and scale 1. An explicit scale always takes precedence. An explicit center with
    bounds and no explicit scale uses ``min(center - lower, upper - center)``, the largest
    symmetric scale that stays inside the bounds. That minimum is finite when one bound is
    finite. Only a coordinate with both bounds infinite gets unit scale.

    Parameters
    ----------
    dimension : int
        Number of design coordinates.
    options : CoefficientProbeOptions
        Probe bounds, optional center and scale, batch size, and retention setting.

    Returns
    -------
    center : FloatArray
        Finite probe center, shape (dimension,).
    scale : FloatArray
        Finite nonnegative probe half-steps, shape (dimension,). Zero marks a fixed coordinate.
    free : list[int]
        Indices of the coordinates with positive scale.

    Raises
    ------
    ValueError
        The geometry has another width, is not finite, leaves the bounds, or uses a step that
        does not change a coordinate in floating-point arithmetic.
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
        scale = np.minimum(center - bounds.lower, bounds.upper - center)
        scale[~np.isfinite(scale)] = 1.0
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
        raise ValueError("coefficient probe geometry must be finite")
    if bounds is not None and (
        not np.all(bounds.contains(center - scale)) or not np.all(bounds.contains(center + scale))
    ):
        raise ValueError("center and scale probes must remain inside bounds")
    free = np.flatnonzero(scale > 0.0).tolist()
    if any(center[index] + scale[index] == center[index] for index in free):
        raise ValueError("scale cannot produce representable coefficient probes")
    return center, scale, free


def _probe_outputs(
    function: BatchedFunction | Sequence[BatchedFunction],
    descriptors: Sequence[tuple[tuple[int, float], ...]],
    center: FloatArray,
    scale: FloatArray,
    options: CoefficientProbeOptions,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[tuple[FloatArray, ...], CoefficientEvaluation | None]:
    """Evaluate sparse probe descriptions in bounded chunks with one sample per row.

    Build physical probe batches from sparse coordinate changes and collect each stable output
    group. Require output groups and widths to remain fixed across batches. Chunking limits the
    number of callback rows submitted at once.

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
    parts: list[list[FloatArray]] | None = None
    traces: list[CoefficientEvaluation] = []
    for start in range(0, count, options.batch_size):
        chunk = descriptors[start : start + options.batch_size]
        points = np.tile(center, (len(chunk), 1))
        for row, descriptor in enumerate(chunk):
            for coordinate, factor in descriptor:
                points[row, coordinate] += factor * scale[coordinate]
        outputs, trace = _evaluate_outputs_with_trace(function, points, adapter)
        if parts is None:
            parts = [[] for _ in outputs]
        if len(parts) != len(outputs):
            raise ValueError("function output groups must remain stable between probe batches")
        for values, part in zip(outputs, parts, strict=True):
            if part and part[0].shape[1] != values.shape[1]:
                raise ValueError("function output widths must remain stable between probe batches")
            part.append(values)
        if options.retain_probes:
            traces.append(trace)
    assert parts is not None
    combined = tuple(np.vstack(part) for part in parts)
    evaluation = None
    if traces:
        evaluation = CoefficientEvaluation(
            np.vstack([trace.points for trace in traces]),
            combined,
            traces[0].metadata if len(traces) == 1 else tuple(trace.metadata for trace in traces),
        )
    return combined, evaluation


def _affine_from_values(
    values: FloatArray,
    center: FloatArray,
    scale: FloatArray,
    free: list[int],
    evaluation: CoefficientEvaluation | None,
) -> AffineCoefficients:
    """Convert affine (linear plus constant) probe differences to original coordinates.

    Divide probe output differences by physical coordinate scales and subtract the center offset
    from the constant. Fixed coordinates receive zero independent coefficients because the
    restricted domain cannot identify their separate effects.

    Parameters
    ----------
    values : FloatArray
        Probe outputs, shape (1 + n_free, n_outputs): the center, then one ``+e_i`` probe per
        free coordinate.
    center, scale : FloatArray
        Probe center and half-steps, shape (n_variables,).
    free : list[int]
        Indices of the probed coordinates, in probe order.
    evaluation : CoefficientEvaluation | None
        Retained probe evidence to attach, or None.

    Returns
    -------
    AffineCoefficients
        Linear rows, shape (n_outputs, n_variables), and constants, shape (n_outputs,), in
        original coordinates.

    Raises
    ------
    ValueError
        Every difference is zero while the probe step is below the floating-point spacing of
        the center value, so the callback resolution cannot show the design dependence.
    """
    linear = np.zeros((values.shape[1], center.size))
    linear[:, free] = (values[1:] - values[0]).T / scale[free]
    if (
        free
        and np.any(np.spacing(np.abs(values[0])) > float(np.max(scale[free])))
        and not np.any(linear)
    ):
        raise ValueError(
            "coefficient recovery is unresolved at the callback's floating-point resolution"
        )
    return AffineCoefficients(linear, values[0] - linear @ center, evaluation=evaluation)


def _transform_quadratic(
    model: QuadraticCoefficients,
    center: FloatArray,
    scale: FloatArray,
    free: list[int],
    evaluation: CoefficientEvaluation | None,
) -> QuadraticCoefficients:
    """Transform a centered/scaled polynomial back to original coordinates.

    Rescale the free-coordinate quadratic matrix and adjust linear and constant terms for the
    original center. The polynomial remains equivalent after reversing its centered coordinate
    transformation.

    Let ``u = (x - center) / scale`` and let the scaled model be ``c + b @ u + u.T @ Q @ u``.
    The original model then has the quadratic matrix ``R = Q / outer(scale, scale)``, the linear
    row ``b / scale - 2 * R @ center``, and the constant
    ``c - (b / scale) @ center + center.T @ R @ center``. Fixed coordinates get zero rows and
    columns.

    Parameters
    ----------
    model : QuadraticCoefficients
        Model in scaled free coordinates.
    center, scale : FloatArray
        Probe center and half-steps, shape (n_variables,).
    free : list[int]
        Indices of the free coordinates that the model describes.
    evaluation : CoefficientEvaluation | None
        Retained probe evidence to attach, or None.

    Returns
    -------
    QuadraticCoefficients
        Equivalent model in original coordinates, without the one-half factor.

    Raises
    ------
    ValueError
        Every recovered term is zero while the probe step is below the floating-point spacing
        of the center value.
    """
    if (
        free
        and np.any(np.spacing(np.abs(model.constant)) > float(np.max(scale[free])))
        and not np.any(model.linear)
        and not np.any(model.quadratic)
    ):
        raise ValueError(
            "coefficient recovery is unresolved at the callback's floating-point resolution"
        )
    quadratic = np.zeros((model.constant.size, center.size, center.size))
    linear = np.zeros((model.constant.size, center.size))
    if free:
        indices = np.asarray(free)
        quadratic[:, indices[:, None], indices] = (
            model.quadratic / scale[indices, None] / scale[indices]
        )
        linear[:, indices] = model.linear / scale[indices]
    original_linear = linear - 2.0 * np.einsum("oij,j->oi", quadratic, center)
    constant = model.constant - linear @ center + np.einsum("i,oij,j->o", center, quadratic, center)
    return QuadraticCoefficients(original_linear, constant, quadratic, evaluation=evaluation)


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

    Recover one scalar objective and affine (linear terms plus a constant) inequality and equality
    coefficient rows. When validation is enabled, compare the model with independent callback
    samples and objective differences. Finite sample agreement supports the requested model
    assumption without proving polynomial degree.

    This portable numeric route checks model consistency at finite samples; it
    does not certify polynomial degree or replace exact symbolic proof. It
    supports vector functions, function sequences, and caller-supplied evaluation
    adapters while rejecting expressions that do not match the requested
    affine/quadratic model at independent validation points.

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
        Compare the recovered model with callback values at the center and three
        additional bounded validation points. These sampled checks cannot prove polynomial degree.
    tolerance : float
        Nonnegative relative and absolute tolerance used by the validation
        comparisons. Objective differences are checked separately from offsets.
    probe_options : CoefficientProbeOptions | None
        Domain, centered/scaled probes, chunking, and evidence retention,
        applied to extraction and independent validation alike.

    Returns
    -------
    ProgramCoefficients
        Recovered coefficient model or models matching the callback outputs.
    """

    n_dimension = validate_integer(n_dimension, "n_dimension", minimum=1)
    probe_options = probe_options or CoefficientProbeOptions()
    mode = programming.casefold()
    if mode not in {"linear", "quadratic"}:
        raise ValueError("programming must be 'linear' or 'quadratic'")
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be nonnegative and finite")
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

    Stack recovered affine (linear terms plus a constant) rows and constants from the constraint
    callback groups. An absent callback returns empty rows while retaining the declared design
    width.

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

    Compare the coefficient objective and residual predictions with callback values at bounded
    validation points. Check objective differences separately from offsets so a large constant
    cannot hide a wrong design dependence.

    The four validation points are the probe center and three fixed off-center patterns, scaled
    by the probe half-steps. Recovery also evaluates the center, so the center repeats a probe.
    The off-center points use fractional half-steps, unlike the recovery probes, so they
    usually test the model on designs that did not define it. Fixed (zero-scale) coordinates
    can make an off-center point repeat a probe. Agreement at these points is evidence for the
    polynomial assumption; it is not a proof.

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
        Nonnegative relative and absolute comparison tolerance.
    probe_options : CoefficientProbeOptions
        Probe geometry and batch controls.

    Raises
    ------
    ValueError
        The objective has more than one output, or the objective or a constraint disagrees with
        the model beyond ``tolerance``.
    """
    n_dimension = coefficients.linear.size
    base = np.linspace(-0.73, 0.91, n_dimension)
    center, scale, _ = _probe_geometry(n_dimension, probe_options)
    points = (
        center
        + np.vstack((np.zeros(n_dimension), base, -0.41 * base + 0.19, 0.67 * base - 0.23)) * scale
    )
    objective_values = _evaluate_outputs(objective, points, objective_adapter, probe_options)
    if len(objective_values) != 1 or objective_values[0].shape[1] != 1:
        raise ValueError("objective must contain one scalar output")
    actual = objective_values[0][:, 0]
    if not _objective_model_matches(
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
        expected = points @ matrix.T - bound
        if actual.shape != expected.shape or not np.allclose(
            actual,
            expected,
            rtol=tolerance,
            atol=tolerance,
        ):
            raise ValueError(f"{name} is not affine")


def _objective_model_matches(
    points: FloatArray,
    actual: FloatArray,
    linear: FloatArray,
    constant: float,
    hessian: FloatArray | None,
    tolerance: float,
) -> bool:
    """Compare objective levels and changes without hiding variation behind a constant.

    Require agreement with ``constant + x @ linear + 0.5 * x @ hessian @ x``.
    Compare changes from the first validation point separately from complete objective values.
    A large constant then cannot enlarge the requested variation tolerance.
    Allow floating-point rounding of the two callback values used in each difference.
    Finite sampled agreement cannot prove a global polynomial identity.

    Parameters
    ----------
    points : FloatArray
        Validation designs with shape (n_samples, n_variables).
    actual : FloatArray
        Observed scalar objectives with shape (n_samples,).
    linear : FloatArray
        Linear coefficient vector with shape (n_variables,).
    constant : float
        Objective constant.
    hessian : FloatArray | None
        Quadratic Hessian, or None for an affine model.
    tolerance : float
        Relative and absolute comparison tolerance.

    Returns
    -------
    bool
        True when both objective levels and design-dependent changes agree.
    """
    predicted = points @ linear + constant
    expected_differences = (points - points[0]) @ linear
    if hessian is not None:
        predicted += 0.5 * np.einsum("ni,ij,nj->n", points, hessian, points)
        expected_differences += 0.5 * np.einsum(
            "ni,ij,nj->n", points - points[0], hessian, points + points[0]
        )
    differences = actual - actual[0]
    variation_tolerance = tolerance * max(1.0, float(np.max(np.abs(differences))))
    rounding_tolerance = (
        2.0 * np.finfo(np.float64).eps * np.maximum(np.abs(actual), abs(float(actual[0])))
    )
    return bool(
        np.allclose(actual, predicted, rtol=tolerance, atol=tolerance)
        and np.allclose(
            differences,
            expected_differences,
            rtol=tolerance,
            atol=variation_tolerance + rounding_tolerance,
        )
    )


def _evaluate_outputs(
    function: BatchedFunction | Sequence[BatchedFunction],
    points: FloatArray,
    adapter: FunctionEvaluationAdapter | None,
    options: CoefficientProbeOptions,
) -> tuple[FloatArray, ...]:
    """Evaluate validation callbacks in bounded batches with stable output groups.

    Return complete output groups in the supplied design-row order.
    Submit at most batch_size rows to each callback or adapter.
    Reject changing group counts or column widths before combining batches.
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
        outputs, _ = _evaluate_outputs_with_trace(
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


def _evaluate_outputs_with_trace(
    function: BatchedFunction | Sequence[BatchedFunction],
    points: FloatArray,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[tuple[FloatArray, ...], CoefficientEvaluation]:
    """Evaluate callbacks while retaining structured probes and adapter metadata.

    Evaluate callbacks directly or through the supplied adapter and retain physical probe evidence.
    Combine callback sequences as output columns; preserve tuple outputs as separate groups.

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
    evaluation : CoefficientEvaluation
        The design rows, the outputs, and the adapter metadata.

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
        evaluation = CoefficientEvaluation(points, outputs, tuple(metadata))
        return outputs, evaluation
    raw = function(points) if adapter is None else adapter(function, points)
    metadata_value: object | None = None
    if isinstance(raw, FunctionEvaluation):
        metadata_value = raw.metadata
        raw = raw.values
    raw_outputs = raw if isinstance(raw, tuple) else (raw,)
    results = tuple(_normalize_output(value, points.shape[0]) for value in raw_outputs)
    return results, CoefficientEvaluation(points, results, metadata_value)


def _normalize_output(value: object, number_points: int) -> FloatArray:
    """Normalize one callback output to an aligned finite matrix with one sample per row.

    Apply the output-group shape rule of :func:`designopt.core.arrays.as_output_group`.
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
