# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Differentiate sampled signals and batched functions with finite differences.

The functions return derivatives and, when requested, the evaluations used to calculate them.
A stencil is the set of offsets where the function is evaluated. Its weights reproduce
polynomial derivatives. Step selection balances truncation error with floating-point error.
Optional domain bounds keep every evaluation point inside a box. Each function validates the
stencil nodes and weights before it evaluates the supplied function.

Supported numeric domain: ordinary engineering magnitudes in double precision (float64).
Each derivative is a weighted sum of responses. The sum is divided by the step h once per
derivative order:

- by h for a first derivative;
- by h twice for a diagonal second derivative;
- by the smaller and then the larger step for a mixed second derivative;
- k times by h for a k-th signal derivative.

This sequential division never forms a step product such as h*h. A step whose square leaves the
float64 range stays usable. The formulas do not rescale responses, weights, or steps that leave
the float64 range.

Generated derivative weights sum to zero. Each derivative therefore first subtracts one response
of its stencil. This response is the first stencil response of a gradient or Hessian (the base
response when the stencil uses offset zero). For a signal, it is the value at the derivative
sample. The subtraction keeps a large constant response offset out of the weighted sum.

Outside the domain, a local check raises ValueError that names the quantity:

- Stencil nodes that are not finite and distinct raise before the function is called. So do
  nodes whose rounding changes a relative offset by more than 1e-6 of its size. That error
  names step_size.
- The weights of a fitted stencil that miss their polynomial moment equations raise before
  the call. That error names relative_points. A fixed coordinate fits no stencil, so no
  weights are checked for it.
- A derivative that is not finite raises and names its sample, output, and dimensions.

Three evaluation controls of :func:`gradient` and :func:`hessian` decide which rows reach the
supplied function and in which calls. ``max_evaluations`` is a hard row budget, checked before
the first call; an excess raises :class:`DerivativeBudgetExceededError`.
``evaluation_batch_size`` caps the rows of one call. ``base_value`` is a known function value at
the single design sample; it replaces the evaluation of the base row when the stencil uses it.
Every result reports the rows that the call sent to the function (``evaluations``) and, with
the retained trace, the metadata that each call returned (``batch_metadata``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
    as_vector,
    expand_row,
    snapshot_value,
)
from designoptpy.core.validation import validate_integer

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]


@dataclass(frozen=True, slots=True, eq=False)
class FunctionEvaluation(ImmutableArrayRecord):
    """Own the values of one callback call and retain evaluator-specific metadata.

    A supplied function or evaluation adapter can return this record instead of bare arrays.
    The finite-difference functions :func:`gradient` and :func:`hessian` and the coefficient
    recovery of ``designoptpy.point`` accept it. They use ``values`` as the outputs of the call
    and keep ``metadata`` as the evidence of that call. Tuple values preserve separate output
    groups.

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


class DerivativeBudgetExceededError(ValueError):
    """Report a stencil whose rows exceed ``max_evaluations``, raised before any callback call.

    The caller can compute the rows of a stencil before any work starts, so an excess is an
    input contract violation, a ``ValueError``. The function was not called.

    Parameters
    ----------
    requested_rows : int
        Rows that the derivative call would send to the function, a nonnegative integer. A
        known base value that replaces the base row is not counted.
    max_evaluations : int
        The supplied row limit, a nonnegative integer smaller than ``requested_rows``.

    Attributes
    ----------
    requested_rows : int
        The stored ``requested_rows``.
    max_evaluations : int
        The stored ``max_evaluations``.
    """

    def __init__(self, requested_rows: int, max_evaluations: int) -> None:
        """Store the planned rows and the limit, and build the error message.

        Parameters
        ----------
        requested_rows : int
            Rows that the derivative call would send to the function.
        max_evaluations : int
            The supplied row limit.

        Returns
        -------
        None
            The constructor initializes the exception in place.
        """
        super().__init__(
            f"finite-difference stencil needs {requested_rows} evaluation rows, more than "
            f"max_evaluations={max_evaluations}"
        )
        self.requested_rows = requested_rows
        self.max_evaluations = max_evaluations


@dataclass(frozen=True, slots=True, eq=False)
class DerivativeResult(ImmutableArrayRecord):
    """Store an array of derivatives and optional records of its evaluation points and values.

    A multidimensional derivative array is a tensor. Its axes separate samples, outputs, and
    derivative directions, so each entry identifies one partial derivative for one output and
    sample.

    Parameters
    ----------
    values : numpy.ndarray
        Gradient values with shape ``(n_samples, n_outputs, n_dimensions)`` or Hessian
        values with two trailing dimension axes.
    evaluation_points : numpy.ndarray
        Stencil evaluation points stored with one sample per row and passed to the function,
        in call order. A known base value that replaced the base row adds no row.
    function_values : numpy.ndarray
        Function values corresponding row-for-row to ``evaluation_points``.
    relative_points : numpy.ndarray
        Dimensionless stencil offsets requested by the caller.
    step_sizes : numpy.ndarray
        Requested absolute perturbation sizes of shape ``(n_samples, n_dimensions)``.
    gradient_values : numpy.ndarray, optional
        Gradients computed alongside a Hessian, otherwise ``None``.
    evaluations : int
        Keyword-only and required. Number of rows sent to the function or adapter over all
        calls of the derivative call, a nonnegative integer. It excludes a base row that a
        known ``base_value`` replaced. It does not depend on the retained trace: with the trace,
        ``evaluations == evaluation_points.shape[0]``; without it, the count is still exact.
    batch_metadata : tuple of object, default=()
        Keyword-only. One entry per callback call, in call order, including a call with zero
        rows. Each entry is a read-only snapshot of the ``metadata`` of a returned
        :class:`FunctionEvaluation`, taken right after its call, or None for a call without
        metadata. It is ``()`` when the trace is not retained.

    Notes
    -----
    ``relative_points`` and ``step_sizes`` describe the requested stencil. With domain bounds,
    the fitted stencil of one coordinate can be shifted to the open side or use a smaller step,
    and a fixed coordinate has no probes. ``evaluation_points`` then records the nodes that were
    actually evaluated.
    """

    values: FloatArray
    evaluation_points: FloatArray
    function_values: FloatArray
    relative_points: FloatArray
    step_sizes: FloatArray
    gradient_values: FloatArray | None = None
    evaluations: int = field(kw_only=True)
    batch_metadata: tuple[object, ...] = field(default=(), kw_only=True)


def finite_difference_coefficients(
    sampled_points: ArrayLike,
    derivative_order: int,
    conditioning_threshold: float = 1e-12,
) -> FloatArray:
    """Calculate finite-difference weights for a set of integer evaluation offsets.

    The set of offsets is a finite-difference stencil. The function solves polynomial moment
    equations, so the weights reproduce derivatives up to the stencil's polynomial degree.

    A condition number measures how strongly small input changes can affect the solution. A
    small reciprocal condition number means high sensitivity, called ill-conditioning. This
    warning identifies stencil weights that can amplify floating-point rounding errors.

    Parameters
    ----------
    sampled_points : array_like
        Distinct integer offsets relative to the differentiation point.
    derivative_order : int
        Positive derivative order smaller than the number of stencil points.
    conditioning_threshold : float, default=1e-12
        Minimum acceptable reciprocal condition number in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Coefficients in the same order as ``sampled_points``. Divide their weighted sum by
        the step once per derivative order, which equals a division by
        ``step**derivative_order``.

    Raises
    ------
    ValueError
        If offsets, derivative order, or threshold are invalid.

    Warns
    -----
    RuntimeWarning
        When the stencil Vandermonde matrix (powers of the evaluation offsets) has a
        reciprocal condition number below ``conditioning_threshold``. The weights are still
        returned.

    Notes
    -----
    For ``n`` offsets ``p_j`` and derivative order ``m``, the weights ``w_j`` solve
    ``sum_j w_j * p_j**k = m!`` for ``k = m`` and ``0`` for every other ``k`` in
    ``0, ..., n - 1``. The weighted sum ``sum_j w_j * f(x + p_j * h) / h**m`` then equals
    the m-th derivative for every polynomial of degree below ``n``.
    """

    points = as_vector(sampled_points, name="sampled_points")
    if points.size == 0 or np.any(points != np.floor(points)):
        raise ValueError("sampled_points must be a nonempty vector of integers")
    if np.unique(points).size != points.size:
        raise ValueError("sampled_points must not contain duplicates")
    if not isinstance(derivative_order, int) or not 1 <= derivative_order < points.size:
        raise ValueError("derivative_order must be positive and smaller than the stencil")
    if not np.isfinite(conditioning_threshold) or not 0.0 <= conditioning_threshold <= 1.0:
        raise ValueError("conditioning_threshold must lie in [0, 1]")
    matrix = np.vstack([points**power for power in range(points.size)])
    reciprocal_condition = 1.0 / np.linalg.cond(matrix)
    if reciprocal_condition < conditioning_threshold:
        warnings.warn(
            "finite-difference Vandermonde system is ill-conditioned",
            RuntimeWarning,
            stacklevel=2,
        )
    target = np.zeros(points.size, dtype=np.float64)
    target[derivative_order] = math.factorial(derivative_order)
    return np.asarray(np.linalg.solve(matrix, target), dtype=np.float64)


def signal_derivative(
    signal_values: ArrayLike,
    signal_step: ArrayLike = 1.0,
    derivative_order: int = 1,
    n_point: int = 7,
) -> FloatArray:
    """Calculate derivatives of a uniformly sampled, one-dimensional signal.

    A stencil selects nearby points for a weighted derivative sum. The function centers it
    inside the signal and shifts it near the endpoints.

    Parameters
    ----------
    signal_values : array_like
        Finite real one-dimensional samples. Complex values raise ValueError, as in the other
        derivative functions.
    signal_step : float or array_like, default=1.0
        Positive uniform spacing, or a finite, strictly increasing coordinate vector ``t`` with
        one entry per sample. Each interval must match the first interval within
        ``min(10 * spacing(max(max(abs(t)), 1)), 1e-6 * (t[1] - t[0]))``. For timestamps
        stored more coarsely, for example rounded to milliseconds, pass the nominal scalar
        step instead.
    derivative_order : int, default=1
        Positive derivative order.
    n_point : int, default=7
        Odd stencil size, at least three, no larger than the signal, and larger than
        ``derivative_order``.

    Returns
    -------
    numpy.ndarray
        Derivative estimate at every signal sample. Centered stencils are used in the
        interior and shifted one-sided stencils at the boundaries.

    Raises
    ------
    ValueError
        If the coordinates are materially nonuniform or another signal input is invalid.
        Also raised outside the supported numeric domain, if a derivative is not finite. The
        module docstring states the domain.

    Notes
    -----
    Uniform-spacing weights are exact only on a uniform grid. A coordinate error ``d`` at one
    stencil point changes the result by about ``abs(f') * d * sum(abs(w)) / h**k``. Float64
    rounding of a uniform grid changes each interval by only a few floating-point spacings of
    the largest coordinate, so the coordinate tolerance accepts ten such spacings. A larger
    deviation is real irregularity, not rounding, and raises. The ``1e-6`` cap keeps the
    tolerance relative to the step at a large coordinate origin.

    Each derivative subtracts the value at its own sample, the stencil offset zero, from the
    stencil values before the weighted sum. Derivative weights of order one or more sum to zero
    exactly, so this subtraction does not change the exact result. It removes a large constant
    response offset before the summation, which prevents the cancellation of large terms.
    The weighted sum is then divided by the step once per derivative order. A product such as
    ``step**2`` is never formed, so it cannot underflow or overflow by itself.

    All interior samples use the same centered stencil. Their weighted sums are computed
    together, as one stacked matrix product with one dot product per sample. Each dot product
    is the one that a single sample uses, so the floating-point summation order and every
    value stay those of the sample-by-sample computation. Only the ``n_point - 1`` samples
    near the two ends need their own shifted stencils, one sample at a time.
    """

    signal = as_vector(signal_values, name="signal_values")
    if not isinstance(derivative_order, int) or derivative_order < 1:
        raise ValueError("derivative_order must be a positive integer")
    if (
        not isinstance(n_point, int)
        or n_point < 3
        or n_point % 2 == 0
        or n_point > signal.size
        or derivative_order >= n_point
    ):
        raise ValueError("n_point must be odd, valid for the signal, and exceed derivative_order")
    step_array = as_float_array(signal_step, name="signal_step")
    if step_array.ndim == 0 or step_array.size == 1:
        step = float(step_array.reshape(-1)[0])
    else:
        coordinates = step_array.reshape(-1)
        if coordinates.size != signal.size or not np.all(np.isfinite(coordinates)):
            raise ValueError("coordinate vector must have one finite value per signal sample")
        differences = np.diff(coordinates)
        coordinate_tolerance = 10.0 * np.spacing(max(float(np.max(np.abs(coordinates))), 1.0))
        tolerance = min(coordinate_tolerance, 1e-6 * abs(float(differences[0])))
        if np.any(differences <= 0.0) or np.any(np.abs(differences - differences[0]) > tolerance):
            raise ValueError("coordinate vector must be strictly increasing and equally spaced")
        step = float(differences[0])
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("signal_step must be positive and finite")
    # Divide by the step once per derivative order instead of by step**derivative_order.
    steps = (step,) * derivative_order
    result = np.empty_like(signal)
    half = n_point // 2
    coefficient_cache: dict[tuple[int, ...], FloatArray] = {}

    def stencil_weights(relative: IntArray) -> FloatArray:
        """Return the weights of one stencil, solved at its first use in this call.

        Parameters
        ----------
        relative : numpy.ndarray
            Integer offsets of the stencil samples from the derivative sample.

        Returns
        -------
        numpy.ndarray
            Weights from :func:`finite_difference_coefficients`. It warns once for each
            ill-conditioned stencil.
        """
        stencil = tuple(int(item) for item in relative)
        if stencil not in coefficient_cache:
            coefficient_cache[stencil] = finite_difference_coefficients(relative, derivative_order)
        return coefficient_cache[stencil]

    # Interior samples: the centered stencil, offsets -half to half. Each weighted sum
    # subtracts the value at its own sample, the stencil offset zero.
    centered = stencil_weights(np.arange(-half, half + 1))
    n_interior = signal.size - n_point + 1
    # Out-of-range sums give infinity or NaN; the check below raises ValueError for them.
    with np.errstate(over="ignore", invalid="ignore"):
        # One row per interior sample: its n_point stencil values minus its own value.
        windows = sliding_window_view(signal, n_point)
        differences = windows - signal[half : half + n_interior, None]
        # The stacked product forms one weights-times-column dot product per row. It is the
        # same product, with the same summation order, as the per-sample
        # `coefficients @ column` of _weighted_derivative.
        interior = np.matmul(centered, differences[:, :, None])[:, 0]
        for step_value in steps:
            interior = interior / step_value
    result[half : half + n_interior] = interior
    # Samples within half a stencil of an end: shifted one-sided stencils.
    for index in (*range(half), *range(signal.size - half, signal.size)):
        start = min(max(index - half, 0), signal.size - n_point)
        sample_indices = np.arange(start, start + n_point)
        result[index] = _weighted_derivative(
            signal[sample_indices, None],
            stencil_weights(sample_indices - index),
            steps,
            reference_row=index - start,
        )[0]
    nonfinite = np.flatnonzero(~np.isfinite(result))
    if nonfinite.size:
        raise ValueError(
            f"signal derivative at sample {int(nonfinite[0])} is not finite; its difference "
            "quotient leaves the float64 range, outside the supported domain"
        )
    return result


def gradient(
    function: BatchedFunction,
    design_sample: ArrayLike,
    *,
    step_size: ArrayLike | None = None,
    use_relative_step_size: bool = True,
    typical_x: ArrayLike = 1.0,
    relative_points: ArrayLike = (-1, 0, 1),
    lower_bound: ArrayLike | None = None,
    upper_bound: ArrayLike | None = None,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    retain_evaluation_trace: bool = True,
    max_evaluations: int | None = None,
    evaluation_batch_size: int | None = None,
    base_value: ArrayLike | tuple[ArrayLike, ...] | None = None,
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Calculate gradients for batched scalar or vector outputs, with the sample axis first.

    The function evaluates points displaced along one coordinate at a time, then weights the
    results to approximate each partial derivative. It validates the stencil nodes and weights
    before it evaluates the supplied function. Optional bounds keep every evaluation point
    inside a box.

    The evaluation offsets form a finite-difference stencil. A scalar output's partial
    derivatives form its gradient; stacking those gradients for multiple outputs gives a
    Jacobian matrix. The sample axis stores one such matrix per design. A supplied wrapper that
    changes function evaluation conventions is an adapter.

    Parameters
    ----------
    function : callable
        Function or callable object that receives the generated points as rows, with shape
        ``(n_rows, n_dimensions)``. It is called once per batch of at most
        ``evaluation_batch_size`` rows, or once with all rows when ``evaluation_batch_size`` is
        None. Each output must have one row per evaluation; tuple outputs are differentiated
        independently. It can return a :class:`FunctionEvaluation`, whose ``values`` are the
        outputs and whose ``metadata`` the result keeps in ``batch_metadata``.
    design_sample : array_like
        Base points with shape ``(n_samples, n_dimensions)``.
    step_size : array_like, optional
        Positive scalar or one positive value per dimension: the base step ``h``. If omitted,
        a base step is inferred from the stencil to balance approximation error and
        floating-point rounding error.
    use_relative_step_size : bool, default=True
        True uses the physical step ``h * max(abs(x), typical_x)`` for each coordinate ``x``.
        False uses the absolute step ``h`` at every sample.
    typical_x : float or array_like, default=1.0
        Positive finite scalar or one positive finite value per dimension. It sets the step
        scale where ``abs(x)`` is smaller than ``typical_x``. Only relative steps use it.
    relative_points : array_like, default=(-1, 0, 1)
        Distinct integer stencil offsets.
    lower_bound, upper_bound : float or array_like, optional
        Domain bounds of the supplied function: a scalar for every dimension or one value per
        dimension. ``None`` is unbounded, and infinite entries are allowed. Bounds must be
        ordered, contain no NaN, and contain every design sample. Near a bound, the stencil of
        a coordinate shifts to the open side and its step shrinks to fit. Equal bounds fix a
        coordinate.
    evaluation_adapter : callable, optional
        Supplied wrapper function called as ``adapter(function, rows)`` for each batch of
        rows instead of invoking ``function`` directly. It can return a
        :class:`FunctionEvaluation` with call metadata.
    retain_evaluation_trace : bool, default=True
        Retain the evaluation trace: stencil points, their function values, and the metadata
        of each call. False keeps derivative, step, and count evidence but returns empty trace
        matrices with known column counts and an empty ``batch_metadata``.
    max_evaluations : int, optional
        Hard limit on the rows sent to the function by this call, a nonnegative integer. It
        counts rows, not calls, and it excludes a base row that ``base_value`` replaces. The
        check compares the planned rows of the whole call with the limit before the first
        call. None (default) sets no limit.
    evaluation_batch_size : int, optional
        Largest number of rows in one call of the function, a positive integer. The planned
        rows are cut in plan order into consecutive calls of at most this size, so rows of
        different samples can share one call. None (default) sends all rows in one call.
    base_value : array_like or tuple of array_like, optional
        Known function value at the single design sample. It requires exactly one design
        sample. For a function with one output it is one row: a real scalar (width one), a
        one-dimensional array, or a ``(1, width)`` array. For a tuple-valued function it is a
        tuple with one such row per output group; an empty one-dimensional array declares a
        group of width zero. The value saves one row only for a stencil with a nonzero weight
        at offset zero, for example ``relative_points=(0, 1)``. The default central stencil
        ``(-1, 0, 1)`` has a zero first-derivative weight at offset zero, so it lists no base
        row and the value is only checked. The value must come from the same function at the
        same sample; the function cannot verify this. None (default) evaluates the base row
        when the stencil uses it.

    Returns
    -------
    DerivativeResult or tuple of DerivativeResult
        Gradients with shape ``(n_samples, n_outputs, n_dimensions)`` and the flattened
        evaluation data. Tuple-valued functions produce one result per tuple element. A fixed
        coordinate has zero derivatives. All results of a tuple-valued function share the
        same rows, so they report the same ``evaluations`` and ``batch_metadata``.

    Raises
    ------
    TypeError
        If ``use_relative_step_size`` or ``retain_evaluation_trace`` is not Boolean, or if
        ``max_evaluations`` or ``evaluation_batch_size`` is a Boolean, a float, or another
        non-integer.
    DerivativeBudgetExceededError
        If the planned rows exceed ``max_evaluations``. It is raised before any call of the
        function and is a ``ValueError``.
    ValueError
        If an input is invalid, for example ``typical_x``, the bounds, or a sample outside the
        bounds. Also if ``max_evaluations`` is negative, ``evaluation_batch_size`` is below one,
        or ``base_value`` is malformed: more or fewer than one design sample, a nonfinite or
        complex entry, a shape other than a row, a tuple whose length differs from the output
        groups, or a width that differs from its output. Also if the output groups or their
        widths change between batches. Also if the run leaves the supported numeric domain.
        This happens for stencil nodes that are not finite and distinct or that round
        materially (the message names ``step_size``). It also happens for the weights of a
        fitted stencil that miss their moment equations (the message names
        ``relative_points``), and for a derivative that is not finite. A fixed coordinate fits
        no stencil, so a call whose coordinates are all fixed checks no weights. The module
        docstring states the domain.

    Warns
    -----
    RuntimeWarning
        When the weights of a fitted stencil are ill-conditioned, once per distinct stencil
        and call; see :func:`finite_difference_coefficients`.

    Notes
    -----
    When ``step_size`` is omitted, the base step is ``epsilon**(1/m)``. Here ``epsilon`` is
    float64 machine precision. The degree ``m`` identifies the first uncancelled stencil moment
    beyond the reproduced polynomial degrees. A stencil moment is the sum of each weight times
    its offset raised to that degree. For a smooth function, this moment produces leading
    first-derivative approximation error proportional to ``h**(m-1)``. Response rounding error
    grows roughly as ``epsilon/h``. Balancing these terms gives ``h`` proportional to
    ``epsilon**(1/m)``. The three-point centered stencil ``(-1, 0, 1)`` has ``m=3`` and a cube-root
    scale. The two-point forward stencil ``(0, 1)`` has ``m=2`` and a square-root scale.
    This heuristic omits unknown derivative magnitudes, response scale, and function noise;
    it does not guarantee an accurate derivative or an optimal step. The inference uses the
    weights of the requested stencil and checks no moment equations. Step 2 below checks the
    weights that the call applies.

    The default relative step ``h * max(abs(x), typical_x)`` keeps the perturbation
    proportional to the coordinate, so it stays representable at large coordinates. This is
    the rule of Dennis and Schnabel. Below ``typical_x`` the step stays ``h * typical_x``,
    which can be a large relative change. For a small variable, set ``typical_x`` to its
    characteristic size. Tradeoff: for a function whose curvature does not grow with ``x``,
    the relative step increases the truncation error at large ``abs(x)``.
    For example, the derivative of ``sin`` at ``x = 1e3`` has the error ``3.4e-6`` with the
    relative step and ``3.6e-9`` with the absolute step. For such coordinates, set
    ``typical_x`` or ``use_relative_step_size=False``.

    The algorithm has three steps:

    1. The function fits one stencil per sample coordinate.

       - Without bounds, the fitted stencil is the requested stencil.
       - When an end of the stencil crosses a bound, the offsets shift to the side with more
         room. Near one bound of a wide interval, this is the open side.
       - The step then shrinks until every node fits inside the bounds.
       - A shifted stencil gets new weights from :func:`finite_difference_coefficients`.
       - Equal bounds fix the coordinate. It gets no stencil, no probes, and a zero
         derivative, because the box allows no motion along it.
    2. The function validates the nodes ``x + h * offsets`` of each fitted stencil before any
       evaluation.

       - The nodes must be finite and distinct, and each nonzero offset must change ``x``.
       - Rounding may change each relative offset ``(node - x) / h`` by at most
         ``max(1e-6 * abs(offset), 32 * spacing(max abs offset))``. Nominal weights are exact
         only for nominal spacing, so a larger distortion gives a derivative error of the
         same order without a signal.
       - The weights of each fitted stencil must satisfy their moment equations within
         ``1e-6`` of the summed term magnitudes. A failed solve raises instead of giving
         wrong weights.
       - A fixed coordinate applies no weights, so it needs no check. Its zero derivative is
         exact.
    3. The function evaluates every node with a nonzero weight, for all samples in one batched
       call, or in calls of at most ``evaluation_batch_size`` rows. Only exactly zero weights
       are skipped, because dropping a small weight at a far offset breaks polynomial
       exactness. A known ``base_value`` replaces the base row, and ``max_evaluations`` is
       checked against the remaining rows before the first call.

    The evaluation order is sample-first: an optional base point, then perturbations grouped by
    dimension. The base point is evaluated only when a stencil has a nonzero weight at offset
    zero. A central gradient therefore evaluates ``2 * n_dimensions`` rows per sample. Without
    bounds, every sample block has the same size. Each derivative subtracts the first response
    of its stencil, the base response when the stencil uses offset zero, because the weights
    sum to zero. It then divides the weighted sum by ``h``. Finite callback values alone cannot
    guarantee a finite derivative. A derivative that is not finite raises ``ValueError``.

    For example, the forward stencil ``(0, 1)`` of a function of three coordinates evaluates
    four rows, the base row and one probe per coordinate. With ``base_value`` it evaluates three
    rows and gives the same gradient.

    Batches do not change the derivative for a function that treats its rows independently,
    because the weights, rows, and sums stay the same. A function whose batch arithmetic differs
    at rounding level gives other last bits. A plan without rows, for example when every
    coordinate is fixed, still makes exactly one call with a ``(0, n_dimensions)`` matrix, so
    the function declares its output widths. Such a call counts zero ``evaluations``.

    Often every coordinate keeps the requested stencil: no stencil crosses a bound and no
    coordinate is fixed, which always holds without bounds. All sample blocks then have one
    layout, so steps 1 to 3 run as array statements over the sample axis, with the same nodes,
    rows, and weighted sums. Otherwise each coordinate is fitted on its own, and the first
    failing coordinate raises its error.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace)
    known = _evaluation_controls(samples, max_evaluations, evaluation_batch_size, base_value)
    stencil = as_vector(relative_points, name="relative_points")
    weight_cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]] = {}
    steps = _step_sizes(samples, step_size, use_relative_step_size, typical_x, stencil)
    lower, upper = _resolve_bounds(samples, lower_bound, upper_bound)
    n_sample, n_dimension = samples.shape
    shared = _shared_stencil_nodes(samples, lower, upper, stencil, steps)
    fitted: list[list[_CoordinateStencil | None]] = []
    block_sizes: list[int] = []
    if shared is None:
        # Step 1 and step 2: fit and validate one stencil per sample and coordinate. Only these
        # fitted stencils are checked, because only their weights enter a derivative.
        fitted = [
            [
                _fit_stencil(
                    float(sample[dimension]),
                    float(lower[dimension]),
                    float(upper[dimension]),
                    stencil,
                    float(steps[sample_index, dimension]),
                    1,
                    weight_cache,
                    f"sample {sample_index}, dimension {dimension}",
                )
                for dimension in range(n_dimension)
            ]
            for sample_index, sample in enumerate(samples)
        ]
        # Step 3: evaluate every node with a nonzero weight in one batched call.
        blocks = [
            _stencil_rows(sample, sample_stencils, include_mixed=False)
            for sample, sample_stencils in zip(samples, fitted, strict=True)
        ]
        block_sizes = [block.shape[0] for block in blocks]
        evaluation_points = np.vstack(blocks) if blocks else np.empty((0, n_dimension))
        blocks.clear()
        lists_base = bool(fitted) and _uses_base(fitted[0])
    else:
        # Steps 1 and 2 passed for every coordinate with the requested stencil. Keep the nodes
        # with a nonzero weight, base first, as _fit_stencil does.
        fitted_steps, nodes = shared
        weights, _ = _stencil_weights(stencil, 1, weight_cache)
        used = weights != 0.0
        has_base = bool(np.any(used & (stencil == 0.0)))
        order = np.concatenate(
            (np.flatnonzero(used & (stencil == 0.0)), np.flatnonzero(used & (stencil != 0.0)))
        )
        weights = weights[order]
        perturbed = nodes[:, :, order[int(has_base) :]]
        n_perturbed = perturbed.shape[2]
        # Step 3: each sample block holds the base row when used, then the perturbed rows of
        # each dimension in turn, the row order of _stencil_rows.
        block_size = int(has_base) + n_dimension * n_perturbed
        block = np.repeat(samples[:, None, :], block_size, axis=1)
        for dimension in range(n_dimension):
            start = int(has_base) + dimension * n_perturbed
            block[:, start : start + n_perturbed, dimension] = perturbed[:, dimension, :]
        evaluation_points = block.reshape(-1, n_dimension)
        lists_base = has_base
    # A known base value replaces planned row 0, the base row of the single sample.
    evaluated_points, groups = _evaluate_plan(
        function,
        evaluation_adapter,
        evaluation_points,
        known,
        replace_base=lists_base,
        retain_metadata=retain_evaluation_trace,
    )
    results: list[DerivativeResult] = []
    for function_values, evaluated_values in zip(groups.assembly, groups.evaluated, strict=True):
        values = np.zeros((n_sample, function_values.shape[1], n_dimension), dtype=np.float64)
        if shared is None:
            cursor = 0
            for sample_index, sample_stencils in enumerate(fitted):
                response_block = function_values[cursor : cursor + block_sizes[sample_index]]
                cursor += block_sizes[sample_index]
                subsets, _ = _axial_responses(response_block, sample_stencils)
                for dimension, (coordinate, subset) in enumerate(
                    zip(sample_stencils, subsets, strict=True)
                ):
                    if coordinate is None or subset is None:
                        continue  # A fixed coordinate keeps its zero derivative.
                    values[sample_index, :, dimension] = _weighted_derivative(
                        subset, coordinate.first, (coordinate.step,), reference_row=0
                    )
        else:
            responses = function_values.reshape(n_sample, block_size, function_values.shape[1])
            base = responses[:, :1, :] if has_base else responses[:, :0, :]
            for dimension in range(n_dimension):
                start = int(has_base) + dimension * n_perturbed
                subset = np.concatenate(
                    (base, responses[:, start : start + n_perturbed, :]), axis=1
                )
                # The weighted sum of each sample subtracts its first stencil response, as
                # _weighted_derivative does, and divides by the step of its coordinate.
                with np.errstate(over="ignore", invalid="ignore"):
                    derivative = weights @ (subset - subset[:, :1, :])
                    values[:, :, dimension] = derivative / fitted_steps[:, dimension, None]
        _require_finite_derivatives(values)
        results.append(
            DerivativeResult(
                values,
                evaluated_points if retain_evaluation_trace else np.empty((0, samples.shape[1])),
                evaluated_values
                if retain_evaluation_trace
                else np.empty((0, evaluated_values.shape[1])),
                stencil,
                steps,
                evaluations=evaluated_points.shape[0],
                batch_metadata=groups.metadata,
            )
        )
    return results[0] if len(results) == 1 else tuple(results)


def hessian(
    function: BatchedFunction,
    design_sample: ArrayLike,
    *,
    step_size: ArrayLike = 1e-4,
    use_relative_step_size: bool = True,
    typical_x: ArrayLike = 1.0,
    relative_points: ArrayLike = (-1, 0, 1),
    lower_bound: ArrayLike | None = None,
    upper_bound: ArrayLike | None = None,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    retain_evaluation_trace: bool = True,
    max_evaluations: int | None = None,
    evaluation_batch_size: int | None = None,
    base_value: ArrayLike | tuple[ArrayLike, ...] | None = None,
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Calculate Hessians for batched outputs, with the sample axis first.

    A Hessian contains all second partial derivatives. A stencil specifies the offsets used to
    estimate them. The diagonal uses second-derivative weights. Mixed derivatives use products
    of first-derivative weights along two different coordinates. Combining every selected offset
    on one axis with every selected offset on another forms a tensor-product stencil. Optional
    bounds keep every evaluation point inside a box.

    Parameters
    ----------
    function : callable
        Function or callable object that receives the generated points, one point per row. It
        is called once per batch of at most ``evaluation_batch_size`` rows, or once with all
        rows when ``evaluation_batch_size`` is None. Tuple outputs are differentiated
        independently. It can return a :class:`FunctionEvaluation`, whose ``metadata`` the
        result keeps in ``batch_metadata``.
    design_sample : array_like
        Base points with shape ``(n_samples, n_dimensions)``.
    step_size : array_like, default=1e-4
        Positive scalar or one positive value per dimension: the base step ``h``.
    use_relative_step_size : bool, default=True
        True uses the physical step ``h * max(abs(x), typical_x)`` for each coordinate ``x``.
        False uses the absolute step ``h`` at every sample.
    typical_x : float or array_like, default=1.0
        Positive finite scalar or one positive finite value per dimension. It sets the step
        scale where ``abs(x)`` is smaller than ``typical_x``. Only relative steps use it.
    relative_points : array_like, default=(-1, 0, 1)
        Distinct integer stencil offsets supporting both first- and second-derivative
        coefficients.
    lower_bound, upper_bound : float or array_like, optional
        Domain bounds of the supplied function: a scalar for every dimension or one value per
        dimension. ``None`` is unbounded, and infinite entries are allowed. Bounds must be
        ordered, contain no NaN, and contain every design sample. Near a bound, the stencil of
        a coordinate shifts to the open side and its step shrinks to fit. Equal bounds fix a
        coordinate.
    evaluation_adapter : callable, optional
        Supplied wrapper function called as ``adapter(function, rows)`` for each batch of
        rows instead of invoking ``function`` directly. It can return a
        :class:`FunctionEvaluation` with call metadata.
    retain_evaluation_trace : bool, default=True
        Retain the evaluation trace: stencil points, their function values, and the metadata
        of each call. False returns empty trace matrices and an empty ``batch_metadata`` while
        retaining derivatives, steps, stencil metadata, and ``evaluations``.
    max_evaluations : int, optional
        Hard limit on the rows sent to the function, a nonnegative integer, checked before the
        first call; see :func:`gradient`. None (default) sets no limit.
    evaluation_batch_size : int, optional
        Largest number of rows in one call, a positive integer; see :func:`gradient`. None
        (default) sends all rows in one call.
    base_value : array_like or tuple of array_like, optional
        Known function value at the single design sample, one row per output group, as in
        :func:`gradient`. The default stencil ``(-1, 0, 1)`` has the second-derivative weight
        ``-2`` at offset zero, so it lists the base row and the value saves one row. None
        (default) evaluates the base row.

    Returns
    -------
    DerivativeResult or tuple of DerivativeResult
        Symmetric Hessians with shape ``(n_samples, n_outputs, n_dimensions,
        n_dimensions)``. ``gradient_values`` contains first derivatives from the same axial
        stencil. All results of a tuple-valued function report the same ``evaluations`` and
        ``batch_metadata``.

    Raises
    ------
    TypeError
        If ``use_relative_step_size`` or ``retain_evaluation_trace`` is not Boolean, or if
        ``max_evaluations`` or ``evaluation_batch_size`` is not an integer.
    DerivativeBudgetExceededError
        If the planned rows exceed ``max_evaluations``, before any call of the function.
    ValueError
        If an input is invalid, for example ``typical_x``, the bounds, or a sample outside the
        bounds. Also for an invalid ``max_evaluations``, ``evaluation_batch_size``, or
        ``base_value`` (see :func:`gradient`), and when the output groups or their widths change
        between batches. Also if the run leaves the supported numeric domain. This happens for
        stencil nodes that are not finite and distinct or that round materially (the message
        names ``step_size``). It also happens for the weights of a fitted stencil that miss
        their moment equations, and for a fitted stencil too short for a second derivative (the
        messages name ``relative_points`` and ``derivative_order``). A derivative that is not
        finite raises as well. A fixed coordinate fits no stencil, so a call whose coordinates
        are all fixed checks no weights. The module docstring states the domain.

    Warns
    -----
    RuntimeWarning
        When the weights of a fitted stencil are ill-conditioned, once per distinct stencil
        and call; see :func:`finite_difference_coefficients`.

    Notes
    -----
    The default relative step ``h * max(abs(x), typical_x)`` keeps the perturbation
    proportional to the coordinate, as in :func:`gradient`; the same truncation-error tradeoff
    applies at large ``abs(x)``. Each coordinate gets one fitted and validated stencil, with
    the same bound, node, and moment rules as :func:`gradient`. A fixed coordinate gets no
    stencil, no probes, and a zero Hessian row and column. Its weights are never applied, so
    they are not checked.

    The weights of derivative order ``m`` solve moment equations. For every degree ``k`` below
    the stencil size, the weighted sum of ``offset**k`` equals the m-th derivative of ``x**k``
    at zero. This derivative is ``m!`` for ``k = m`` and zero otherwise. The property is
    polynomial exactness. A small weight at a far offset can still matter, because a moment
    multiplies it by ``offset**k``. Therefore the function evaluates every node with a nonzero
    first- or second-derivative weight, and it skips only exactly zero weights.

    Diagonal entries apply the second-derivative weights and divide the sum by ``h`` twice.
    Mixed entries apply the products of the first-derivative weights of two coordinates to the
    grid of their nodes with nonzero first-derivative weights, a tensor-product stencil. They
    divide the sum by the smaller step first and then by the larger step. A quotient by the
    larger step first could underflow to zero before the smaller step restores the scale. No
    step product is formed, so a step whose square is subnormal or overflows stays usable.
    Tuple-valued functions produce independent result objects while sharing the same
    evaluation points.

    As in :func:`gradient`, a call in which every coordinate keeps the requested stencil uses
    one block layout for all samples. Each diagonal, gradient, and mixed entry is then
    computed for all samples with one array statement per coordinate or coordinate pair, with
    the same nodes, rows, weighted sums, and division order.

    The evaluation controls work as in :func:`gradient`. For example, the default Hessian of a
    function of three coordinates evaluates nineteen rows: the base row, six axial rows, and
    four corner rows for each of the three coordinate pairs. With ``base_value`` it evaluates
    eighteen rows and gives the same Hessian and gradient.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace)
    known = _evaluation_controls(samples, max_evaluations, evaluation_batch_size, base_value)
    stencil = as_vector(relative_points, name="relative_points")
    weight_cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]] = {}
    steps = _step_sizes(samples, step_size, use_relative_step_size, typical_x, stencil)
    lower, upper = _resolve_bounds(samples, lower_bound, upper_bound)
    n_sample, dimension = samples.shape
    shared = _shared_stencil_nodes(samples, lower, upper, stencil, steps)
    fitted: list[list[_CoordinateStencil | None]] = []
    block_sizes: list[int] = []
    if shared is None:
        # Step 1 and step 2: fit and validate one stencil per sample and coordinate. Only these
        # fitted stencils are checked, because only their weights enter a derivative.
        fitted = [
            [
                _fit_stencil(
                    float(sample[index]),
                    float(lower[index]),
                    float(upper[index]),
                    stencil,
                    float(steps[sample_index, index]),
                    2,
                    weight_cache,
                    f"sample {sample_index}, dimension {index}",
                )
                for index in range(dimension)
            ]
            for sample_index, sample in enumerate(samples)
        ]
        # Step 3: evaluate the axial and mixed nodes with nonzero weights in one batched call.
        blocks = [
            _stencil_rows(sample, sample_stencils, include_mixed=True)
            for sample, sample_stencils in zip(samples, fitted, strict=True)
        ]
        block_sizes = [block.shape[0] for block in blocks]
        evaluation_points = np.vstack(blocks) if blocks else np.empty((0, dimension))
        blocks.clear()
        lists_base = bool(fitted) and _uses_base(fitted[0])
    else:
        # Steps 1 and 2 passed for every coordinate with the requested stencil. Keep the nodes
        # with a nonzero first- or second-derivative weight, base first, as _fit_stencil does.
        fitted_steps, all_nodes = shared
        all_first, all_second = _stencil_weights(stencil, 2, weight_cache)
        if all_second is None:
            raise RuntimeError("second-derivative weights were not computed")
        used = (all_first != 0.0) | (all_second != 0.0)
        has_base = bool(np.any(used & (stencil == 0.0)))
        order = np.concatenate(
            (np.flatnonzero(used & (stencil == 0.0)), np.flatnonzero(used & (stencil != 0.0)))
        )
        first_weights, second_weights = all_first[order], all_second[order]
        nodes = all_nodes[:, :, order]
        n_perturbed = nodes.shape[2] - int(has_base)
        # Mixed entries use the nodes with a nonzero first-derivative weight, the
        # mixed_indices of _CoordinateStencil.
        mixed_indices = np.flatnonzero(first_weights != 0.0)
        mixed_base = int(has_base and bool(first_weights[0] != 0.0))
        mixed_nodes = nodes[:, :, mixed_indices[mixed_base:]]
        n_mixed = mixed_nodes.shape[2]
        mixed_weights = np.multiply.outer(
            first_weights[mixed_indices], first_weights[mixed_indices]
        ).reshape(-1)
        n_pairs = dimension * (dimension - 1) // 2
        axial_end = int(has_base) + dimension * n_perturbed
        block_size = axial_end + n_pairs * n_mixed * n_mixed
        # Step 3: the row order of _stencil_rows: base, axial nodes of each dimension, then
        # the node grid of each pair i < j with the node of i varying slowest.
        block = np.repeat(samples[:, None, :], block_size, axis=1)
        for index in range(dimension):
            start = int(has_base) + index * n_perturbed
            block[:, start : start + n_perturbed, index] = nodes[:, index, int(has_base) :]
        start = axial_end
        for first_index in range(dimension):
            for second_index in range(first_index + 1, dimension):
                rows = slice(start, start + n_mixed * n_mixed)
                block[:, rows, first_index] = np.repeat(mixed_nodes[:, first_index], n_mixed, 1)
                block[:, rows, second_index] = np.tile(mixed_nodes[:, second_index], (1, n_mixed))
                start += n_mixed * n_mixed
        evaluation_points = block.reshape(-1, dimension)
        lists_base = has_base
    # A known base value replaces planned row 0, the base row of the single sample.
    evaluated_points, groups = _evaluate_plan(
        function,
        evaluation_adapter,
        evaluation_points,
        known,
        replace_base=lists_base,
        retain_metadata=retain_evaluation_trace,
    )
    results: list[DerivativeResult] = []
    for function_values, evaluated_values in zip(groups.assembly, groups.evaluated, strict=True):
        n_output = function_values.shape[1]
        values = np.zeros((n_sample, n_output, dimension, dimension), dtype=np.float64)
        gradient_values = np.zeros((n_sample, n_output, dimension), dtype=np.float64)
        if shared is not None:
            _shared_hessian_entries(
                function_values.reshape(n_sample, block_size, n_output),
                has_base,
                n_perturbed,
                first_weights,
                second_weights,
                mixed_indices,
                mixed_base,
                mixed_weights,
                fitted_steps,
                values,
                gradient_values,
            )
        cursor = 0
        for sample_index, sample_stencils in enumerate(fitted):
            block = function_values[cursor : cursor + block_sizes[sample_index]]
            cursor += block_sizes[sample_index]
            subsets, mixed_cursor = _axial_responses(block, sample_stencils)
            # Diagonal entries and gradients: H_ii = ((v_i @ (f - f_first)) / h_i) / h_i.
            for index, (coordinate, subset) in enumerate(
                zip(sample_stencils, subsets, strict=True)
            ):
                if coordinate is None or subset is None or coordinate.second is None:
                    continue  # A fixed coordinate keeps its zero row and column.
                values[sample_index, :, index, index] = _weighted_derivative(
                    subset, coordinate.second, (coordinate.step, coordinate.step), reference_row=0
                )
                gradient_values[sample_index, :, index] = _weighted_derivative(
                    subset, coordinate.first, (coordinate.step,), reference_row=0
                )
            # Mixed entries: H_ij = ((kron(w_i, w_j) @ (f - f_first)) / min(h)) / max(h).
            for first_index in range(dimension):
                for second_index in range(first_index + 1, dimension):
                    row_stencil = sample_stencils[first_index]
                    column_stencil = sample_stencils[second_index]
                    row_subset = subsets[first_index]
                    column_subset = subsets[second_index]
                    if (
                        row_stencil is None
                        or column_stencil is None
                        or row_subset is None
                        or column_subset is None
                    ):
                        continue
                    row_indices = row_stencil.mixed_indices
                    column_indices = column_stencil.mixed_indices
                    row_base = int(row_stencil.mixed_uses_base)
                    column_base = int(column_stencil.mixed_uses_base)
                    n_rows = row_indices.size - row_base
                    n_columns = column_indices.size - column_base
                    # The grid of node values; a zero offset on one axis reuses the axial
                    # responses of the other axis.
                    grid = np.empty((row_indices.size, column_indices.size, n_output))
                    grid[row_base:, column_base:] = block[
                        mixed_cursor : mixed_cursor + n_rows * n_columns
                    ].reshape(n_rows, n_columns, n_output)
                    mixed_cursor += n_rows * n_columns
                    if row_base:
                        grid[0] = column_subset[column_indices]
                    if column_base:
                        grid[:, 0] = row_subset[row_indices]
                    weights = np.multiply.outer(
                        row_stencil.first[row_indices], column_stencil.first[column_indices]
                    ).reshape(-1)
                    smaller, larger = sorted((row_stencil.step, column_stencil.step))
                    # One row per grid node. The explicit row count keeps a zero output width
                    # valid, because NumPy cannot infer a -1 axis from an empty array.
                    mixed = _weighted_derivative(
                        grid.reshape(weights.size, n_output),
                        weights,
                        (smaller, larger),
                        reference_row=0,
                    )
                    values[sample_index, :, first_index, second_index] = mixed
                    values[sample_index, :, second_index, first_index] = mixed
        _require_finite_derivatives(values)
        _require_finite_derivatives(gradient_values)
        results.append(
            DerivativeResult(
                values,
                evaluated_points if retain_evaluation_trace else np.empty((0, dimension)),
                evaluated_values if retain_evaluation_trace else np.empty((0, n_output)),
                stencil,
                steps,
                gradient_values,
                evaluations=evaluated_points.shape[0],
                batch_metadata=groups.metadata,
            )
        )
    return results[0] if len(results) == 1 else tuple(results)


def gradient_from_function_values(
    function_values: ArrayLike,
    is_base_point_included: bool,
    active_coefficients: ArrayLike,
    step_sizes: ArrayLike,
) -> FloatArray:
    """Calculate gradients from supplied finite-difference evaluation blocks.

    The function applies the supplied stencil weights and step sizes. It does not evaluate the
    original function again.

    A stencil is the set of coordinate offsets used for the stored evaluations. Its weights
    approximate partial derivatives. One output's derivatives form its gradient; arranging all
    output gradients by row forms a Jacobian matrix for each sample.

    Parameters
    ----------
    function_values : array_like
        Finite rows produced at flattened stencil points.
    is_base_point_included : bool
        Whether each sample block starts with its unperturbed function value.
    active_coefficients : array_like
        Finite coefficients ordered with the base coefficient first when included, followed
        by perturbation coefficients.
    step_sizes : array_like
        Positive matrix of shape ``(n_samples, n_dimensions)``.

    Returns
    -------
    numpy.ndarray
        Gradient array of shape ``(n_samples, n_outputs, n_dimensions)``. Empty batches
        preserve the output width declared by a two-dimensional ``function_values`` matrix
        and the dimensions declared by ``step_sizes``.

    Raises
    ------
    TypeError
        If ``is_base_point_included`` is not Boolean.
    ValueError
        If an input is invalid. Also if the run leaves the supported numeric domain, which
        happens when a derivative is not finite. The module docstring states the domain.

    Notes
    -----
    Blocks must use the same ordering returned in :class:`DerivativeResult`: optional base point
    first, followed by perturbations grouped by dimension. This public reuse path applies to
    unbounded :func:`gradient` results, whose sample blocks share one stencil layout. Bounded
    fitting can shift a coordinate's stencil, change its weights, or remove its probes, so a
    bounded result has no single coefficient vector. The function retains the literal
    contribution of every supplied weight, including a small nonzero sum. Extended-precision
    products reduce cancellation error. The function divides each weighted sum by its step.
    """

    values = as_float_array(function_values, name="function_values")
    if values.ndim == 1:
        values = values[:, None]
    values = as_samples(values, name="function_values")
    coefficients = as_vector(active_coefficients, name="active_coefficients")
    steps = as_samples(step_sizes, name="step_sizes")
    if not isinstance(is_base_point_included, bool):
        raise TypeError("is_base_point_included must be bool")
    if coefficients.size == 0 or np.any(~np.isfinite(coefficients)):
        raise ValueError("active_coefficients must contain finite values")
    if np.any(steps <= 0.0):
        raise ValueError("step_sizes must be positive")
    n_perturbation = coefficients.size - int(is_base_point_included)
    if n_perturbation < 1:
        raise ValueError("at least one perturbation coefficient is required")
    block_size = int(is_base_point_included) + n_perturbation * steps.shape[1]
    if values.shape[0] != block_size * steps.shape[0]:
        raise ValueError("function_values length does not match the stencil block layout")
    result = _accumulate_gradient(values, is_base_point_included, coefficients, steps)
    _require_finite_derivatives(result)
    return result


def _accumulate_gradient(
    values: FloatArray,
    is_base_point_included: bool,
    coefficients: FloatArray,
    steps: FloatArray,
) -> FloatArray:
    """Apply supplied weights to validated gradient blocks with literal weighted sums.

    Parameters
    ----------
    values : numpy.ndarray
        Finite response rows in sample-first blocks, with one column per output.
    is_base_point_included : bool
        Whether each sample block starts with one shared base response.
    coefficients : numpy.ndarray
        Weights ordered with an optional base weight first, followed by axial perturbations.
    steps : numpy.ndarray
        Positive divisors with shape ``(n_samples, n_dimensions)``.

    Returns
    -------
    numpy.ndarray
        Derivatives with shape ``(n_samples, n_outputs, n_dimensions)``. An entry is not
        finite when its difference quotient leaves the float64 range; the caller reports it.

    Notes
    -----
    Supplied general coefficients can have a small nonzero sum. Their literal constant
    contribution is retained, so no response is subtracted. Each block starts with its
    optional base response and then one axis's perturbations.
    """
    n_perturbation = coefficients.size - int(is_base_point_included)
    result = np.empty(
        (steps.shape[0], values.shape[1], steps.shape[1]),
        dtype=np.float64,
    )
    cursor = 0
    for sample_index in range(steps.shape[0]):
        base_value: FloatArray | None = None
        if is_base_point_included:
            base_value = values[cursor]
            cursor += 1
        for dimension in range(steps.shape[1]):
            perturbation_values = values[cursor : cursor + n_perturbation]
            cursor += n_perturbation
            subset = (
                np.vstack((base_value, perturbation_values))
                if base_value is not None
                else perturbation_values
            )
            result[sample_index, :, dimension] = _weighted_derivative(
                subset,
                coefficients,
                (float(steps[sample_index, dimension]),),
                reference_row=None,
            )
    return result


def _weighted_derivative(
    values: FloatArray,
    coefficients: FloatArray,
    steps: tuple[float, ...],
    *,
    reference_row: int | None,
) -> FloatArray:
    """Weight the responses of one stencil and divide the sum by each step in turn.

    Parameters
    ----------
    values : numpy.ndarray
        Finite response matrix with one row per coefficient and one column per output.
    coefficients : numpy.ndarray
        Finite one-dimensional stencil weights.
    steps : tuple of float
        Positive steps, one per derivative order. The tuple is ``(h,)`` for a first derivative
        and ``(h, h)`` for a diagonal second derivative. It is
        ``(min(h_i, h_j), max(h_i, h_j))`` for a mixed second derivative and ``k`` copies of
        ``h`` for a k-th signal derivative.
    reference_row : int or None
        Row whose response is subtracted before the weighted sum of generated derivative
        weights. None keeps the literal weighted sum of supplied general weights.

    Returns
    -------
    numpy.ndarray
        One derivative per output. An entry is infinite or NaN when the weighted sum or a
        division leaves the float64 range. The public caller reports that entry.

    Notes
    -----
    Generated derivative weights give zero for a constant response, so their exact sum is
    zero. Subtracting one response then keeps the derivative's mathematical value. It removes
    a large constant offset before the weighted sum, which prevents the cancellation of large
    terms. The subtraction is unconditional: a computed weight sum that differs from zero by
    rounding would otherwise multiply the full constant offset.

    Sequential division by each step never forms a product such as ``h*h``. Such a product can
    underflow or overflow by itself even when the derivative is representable. An intermediate
    quotient is subnormal only when the weighted sum or the final derivative is subnormal, so
    the divisions lose no precision that the inputs still had. A mixed derivative divides by
    the smaller step first. A quotient by the larger step first could underflow to zero
    without a signal. An intermediate overflow becomes infinity and raises.

    Supplied general weights can have a small nonzero sum that contributes to the result.
    That path keeps the literal sum. ``math.sumprod`` calculates it with extended-precision
    products, which reduces cancellation error.
    """
    # Out-of-range sums give infinity or NaN; the public caller raises ValueError for them.
    with np.errstate(over="ignore", invalid="ignore"):
        if reference_row is None:
            weights = coefficients.tolist()
            sums = [math.sumprod(weights, column.tolist()) for column in values.T]
            derivative = np.asarray(sums, dtype=np.float64)
        else:
            derivative = np.asarray(
                coefficients @ (values - values[reference_row]), dtype=np.float64
            )
        for step in steps:
            derivative = derivative / step
    return derivative


@dataclass(frozen=True, slots=True, eq=False)
class _CoordinateStencil:
    """Store the fitted stencil of one sample coordinate in base-first order.

    Parameters
    ----------
    nodes : numpy.ndarray
        Physical coordinates of the nodes with a nonzero weight. The base node ``x`` comes
        first when it has a nonzero weight; the other nodes keep the stencil order.
    first : numpy.ndarray
        First-derivative weights for a unit step, one per node.
    second : numpy.ndarray or None
        Second-derivative weights for a unit step, one per node, or None for a gradient.
    step : float
        Fitted positive step ``h``. The caller divides the weighted sums by it.
    has_base : bool
        Whether ``nodes[0]`` is the base node.
    """

    nodes: FloatArray
    first: FloatArray
    second: FloatArray | None
    step: float
    has_base: bool

    @property
    def perturbed_nodes(self) -> FloatArray:
        """Select stencil nodes other than the base coordinate.

        No input arguments. The method reads stored ``nodes`` and ``has_base``.

        Returns
        -------
        numpy.ndarray
            One-dimensional node vector in stencil order. It can be empty and shares storage
            with ``nodes``. The method skips the base only when it occupies the first position.
        """
        return self.nodes[int(self.has_base) :]

    @property
    def mixed_indices(self) -> NDArray[np.intp]:
        """Select nodes with a nonzero first-derivative weight.

        No input arguments. The method reads the stored first-derivative weights.

        Returns
        -------
        numpy.ndarray
            Integer vector of selected node indices in increasing order, including the base
            index when its weight is nonzero.

        Notes
        -----
        Only these nodes enter a mixed Hessian product, because a zero factor makes the product
        weight zero. Exact comparison uses the computed weights without a numerical threshold.
        """
        return np.flatnonzero(self.first != 0.0)

    @property
    def mixed_uses_base(self) -> bool:
        """Check whether the base node contributes to mixed derivatives.

        No input arguments. The method reads stored ``has_base`` and ``first``.

        Returns
        -------
        bool
            True only when the base is present and its first-derivative weight is nonzero.
            A zero factor cannot contribute to a mixed Hessian product.
        """
        return self.has_base and bool(self.first[0] != 0.0)

    @property
    def mixed_perturbed_nodes(self) -> FloatArray:
        """Select nonbase nodes with a nonzero first-derivative weight.

        No input arguments. The method reads stored nodes and the selected mixed-derivative
        indices.

        Returns
        -------
        numpy.ndarray
            Copied one-dimensional node vector in stencil order. It can be empty. Excluding
            the base avoids scheduling it again among perturbed function evaluations.
        """
        return self.nodes[self.mixed_indices[int(self.mixed_uses_base) :]]


def _stencil_weights(
    offsets: FloatArray,
    degree: int,
    cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]],
) -> tuple[FloatArray, FloatArray | None]:
    """Return verified first- and optional second-derivative weights of one stencil.

    Parameters
    ----------
    offsets : numpy.ndarray
        Distinct integer stencil offsets.
    degree : int
        Highest derivative order: 1 for a gradient, 2 for a Hessian.
    cache : dict
        Weights of the stencils already solved in this call, keyed by their offsets.

    Returns
    -------
    first, second : numpy.ndarray and numpy.ndarray or None
        Unit-step weights in the order of ``offsets``. ``second`` is None when ``degree`` is
        1.

    Raises
    ------
    ValueError
        If the offsets are invalid, or if a weight vector is not finite or misses its moment
        equations. The moment message names ``relative_points``.

    Warns
    -----
    RuntimeWarning
        When the stencil Vandermonde matrix is ill-conditioned; see
        :func:`finite_difference_coefficients`.

    Notes
    -----
    Bounds can shift the stencils of many samples in the same way, so the cache solves each
    distinct stencil once per call.
    """
    key = tuple(offsets.tolist())
    weights = cache.get(key)
    if weights is None:
        first = finite_difference_coefficients(offsets, 1)
        usable = _reproduces_moments(offsets, first, 1)
        second: FloatArray | None = None
        if degree == 2:
            second = finite_difference_coefficients(offsets, 2)
            usable = usable and _reproduces_moments(offsets, second, 2)
        if not usable:
            raise ValueError(
                "relative_points weights miss their moment equations; choose fewer or closer "
                "relative_points"
            )
        weights = (first, second)
        cache[key] = weights
    return weights


def _reproduces_moments(offsets: FloatArray, weights: FloatArray, order: int) -> bool:
    """Check that stencil weights satisfy their polynomial moment equations.

    Parameters
    ----------
    offsets : numpy.ndarray
        Stencil offsets with shape ``(n,)``.
    weights : numpy.ndarray
        Unit-step weights of derivative order ``order``, with shape ``(n,)``.
    order : int
        Derivative order of the weights.

    Returns
    -------
    bool
        True when every weight is finite and each moment ``sum_j weights[j] * offsets[j]**k``,
        ``k = 0, ..., n - 1``, meets its target. The target is ``order!`` for ``k = order``
        and zero otherwise. The allowed residual is ``1e-6`` times the summed term magnitudes
        plus the target.

    Notes
    -----
    Matching these moments reproduces the derivatives of every polynomial of degree below
    ``n``, called polynomial exactness. A backward-stable solve leaves a residual near
    ``n * epsilon`` relative to the term magnitudes. The ``1e-6`` tolerance equals the offset
    tolerance of :func:`_validate_nodes`. It accepts ill-conditioned but solved stencils and
    rejects the weights of a failed solve, for example when an offset power exceeds the
    float64 range. NaN or infinite moments return False.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        terms = offsets[None, :] ** np.arange(offsets.size)[:, None] * weights[None, :]
        target = np.zeros(offsets.size, dtype=np.float64)
        target[order] = math.factorial(order)
        residual = np.sum(terms, axis=1) - target
        tolerance = 1e-6 * (np.sum(np.abs(terms), axis=1) + np.abs(target))
        return bool(np.all(np.isfinite(weights)) and np.all(np.abs(residual) <= tolerance))


def _fit_stencil(
    point: float,
    lower: float,
    upper: float,
    offsets: FloatArray,
    step: float,
    degree: int,
    cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]],
    location: str,
) -> _CoordinateStencil | None:
    """Fit a representable stencil of one coordinate inside its bound interval.

    Parameters
    ----------
    point : float
        Base coordinate ``x`` inside ``[lower, upper]``.
    lower, upper : float
        Ordered bounds of the coordinate; infinite values are unbounded.
    offsets : numpy.ndarray
        Requested integer stencil offsets.
    step : float
        Requested positive physical step.
    degree : int
        Highest derivative order: 1 for a gradient, 2 for a Hessian.
    cache : dict
        Verified weights of the stencils already solved in this call.
    location : str
        Sample and dimension text used in error messages.

    Returns
    -------
    _CoordinateStencil or None
        The nodes with a nonzero weight, their unit-step weights, and the fitted step. None
        for a fixed coordinate, ``lower == upper``.

    Raises
    ------
    ValueError
        If the nodes are not finite and distinct, round materially, or leave the bounds (the
        message names ``step_size``). Also if the weights miss their moment equations (the
        message names ``relative_points``).

    Notes
    -----
    When an end of the stencil crosses a bound, the whole stencil shifts to the side with more
    room; ties use the upper side. Toward the upper side every offset shifts by the lowest
    offset, so the stencil starts at ``x``. Toward the lower side every offset shifts by the
    highest offset, so it ends at ``x``. Near one bound of a wide interval this is the open
    side. In an interval narrower than the stencil both ends can cross. A shift toward the
    upper side at the upper bound would then leave no room, and the step would collapse to
    zero.
    The step then shrinks until the remaining interval holds every node. A shifted stencil
    gets new polynomial weights. A fixed coordinate gets no nodes, because the box allows no
    motion along it; its derivatives are zero. Without bounds, the requested stencil and step
    stay unchanged.
    """
    if lower == upper:
        return None
    lowest = float(np.min(offsets))
    highest = float(np.max(offsets))
    if point + step * lowest < lower or point + step * highest > upper:
        # Shift the whole stencil to the side with more room; ties use the upper side.
        shift = lowest if upper - point >= point - lower else highest
        offsets = offsets - shift
    negative = offsets < 0.0
    positive = offsets > 0.0
    if np.any(negative):
        step = min(step, (point - lower) / float(np.max(-offsets[negative])))
    if np.any(positive):
        step = min(step, (upper - point) / float(np.max(offsets[positive])))
    with np.errstate(over="ignore", invalid="ignore"):
        nodes = point + step * offsets
    _validate_nodes(nodes, point, offsets, step, location)
    if not 0.0 < step < math.inf or np.any((nodes < lower) | (nodes > upper)):
        raise ValueError(
            f"step_size gives no distinct finite stencil inside the bounds at {location}"
        )
    first, second = _stencil_weights(offsets, degree, cache)
    used = first != 0.0
    if second is not None:
        used = used | (second != 0.0)
    # Skip only exactly zero weights. Order the used nodes base first, then in stencil order.
    order = np.concatenate(
        (np.flatnonzero(used & (offsets == 0.0)), np.flatnonzero(used & (offsets != 0.0)))
    )
    return _CoordinateStencil(
        nodes[order],
        first[order],
        None if second is None else second[order],
        step,
        bool(np.any(used & (offsets == 0.0))),
    )


def _shared_hessian_entries(
    responses: FloatArray,
    has_base: bool,
    n_perturbed: int,
    first_weights: FloatArray,
    second_weights: FloatArray,
    mixed_indices: NDArray[np.intp],
    mixed_base: int,
    mixed_weights: FloatArray,
    steps: FloatArray,
    values: FloatArray,
    gradient_values: FloatArray,
) -> None:
    """Fill the Hessian and gradient entries of all samples with one shared block layout.

    Parameters
    ----------
    responses : numpy.ndarray
        Responses with shape ``(n_samples, block_size, n_outputs)``, row for row with the
        evaluation rows of each sample block.
    has_base : bool
        Whether each block starts with the base row.
    n_perturbed : int
        Axial rows per dimension.
    first_weights, second_weights : numpy.ndarray
        Unit-step weights of the used nodes, base first, shared by every coordinate.
    mixed_indices : numpy.ndarray
        Indices of the used nodes with a nonzero first-derivative weight.
    mixed_base : int
        One when the base node is among the mixed nodes, otherwise zero.
    mixed_weights : numpy.ndarray
        Flattened outer product of the first-derivative weights of the mixed nodes.
    steps : numpy.ndarray
        Fitted steps with shape ``(n_samples, n_dimensions)``.
    values, gradient_values : numpy.ndarray
        Zero arrays with shapes ``(n_samples, n_outputs, n_dimensions, n_dimensions)`` and
        ``(n_samples, n_outputs, n_dimensions)``, filled in place.

    Returns
    -------
    None
        The method writes every entry into ``values`` and ``gradient_values``.

    Notes
    -----
    Each statement applies the per-sample formula of :func:`hessian` to all samples at once:
    the same subtraction of the first stencil response, the same weights, and the same
    division by ``h`` twice for a diagonal entry and by the smaller step first for a mixed
    entry. Out-of-range sums give infinity or NaN, which the caller reports.
    """
    n_sample, _, n_output = responses.shape
    dimension = steps.shape[1]
    base = responses[:, :1, :] if has_base else responses[:, :0, :]
    subsets = []
    with np.errstate(over="ignore", invalid="ignore"):
        # Diagonal entries and gradients: H_ii = ((v_i @ (f - f_first)) / h_i) / h_i.
        for index in range(dimension):
            start = int(has_base) + index * n_perturbed
            subset = np.concatenate((base, responses[:, start : start + n_perturbed, :]), axis=1)
            subsets.append(subset)
            centered = subset - subset[:, :1, :]
            step = steps[:, index, None]
            values[:, :, index, index] = ((second_weights @ centered) / step) / step
            gradient_values[:, :, index] = (first_weights @ centered) / step
        # Mixed entries: H_ij = ((kron(w_i, w_j) @ (f - f_first)) / min(h)) / max(h).
        n_mixed = mixed_indices.size - mixed_base
        cursor = int(has_base) + dimension * n_perturbed
        for first_index in range(dimension):
            for second_index in range(first_index + 1, dimension):
                # The grid of node values; a zero offset on one axis reuses the axial
                # responses of the other axis.
                grid = np.empty((n_sample, mixed_indices.size, mixed_indices.size, n_output))
                grid[:, mixed_base:, mixed_base:] = responses[
                    :, cursor : cursor + n_mixed * n_mixed
                ].reshape(n_sample, n_mixed, n_mixed, n_output)
                cursor += n_mixed * n_mixed
                if mixed_base:
                    grid[:, 0] = subsets[second_index][:, mixed_indices]
                    grid[:, :, 0] = subsets[first_index][:, mixed_indices]
                flat = grid.reshape(n_sample, mixed_weights.size, n_output)
                smaller = np.minimum(steps[:, first_index], steps[:, second_index])[:, None]
                larger = np.maximum(steps[:, first_index], steps[:, second_index])[:, None]
                mixed = ((mixed_weights @ (flat - flat[:, :1, :])) / smaller) / larger
                values[:, :, first_index, second_index] = mixed
                values[:, :, second_index, first_index] = mixed


def _shared_stencil_nodes(
    samples: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    offsets: FloatArray,
    steps: FloatArray,
) -> tuple[FloatArray, FloatArray] | None:
    """Fit the requested stencil of every sample coordinate at once, when every one keeps it.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite design samples with shape ``(n_samples, n_dimensions)``, inside the bounds.
    lower, upper : numpy.ndarray
        Ordered bounds with shape ``(n_dimensions,)``; infinite values are unbounded.
    offsets : numpy.ndarray
        Requested integer stencil offsets with shape ``(n_offsets,)``.
    steps : numpy.ndarray
        Requested positive finite physical steps, with the shape of ``samples``.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(fitted_steps, nodes)`` with shapes ``(n_samples, n_dimensions)`` and
        ``(n_samples, n_dimensions, n_offsets)``, the values that :func:`_fit_stencil` gives
        for each coordinate. None when a sample set is empty, a coordinate is fixed, a stencil
        crosses a bound, or a node set fails a check of :func:`_validate_nodes` or the bound
        check of :func:`_fit_stencil`. The caller then fits each coordinate on its own, which
        raises the error of the first failing coordinate.

    Notes
    -----
    Each statement applies the scalar formula of :func:`_fit_stencil` and
    :func:`_validate_nodes` elementwise over the sample and dimension axes. The values
    therefore equal the per-coordinate values. A stencil that keeps its offsets shares one
    weight vector, so every sample block has the same row layout.
    """
    if samples.size == 0 or np.any(lower == upper):
        return None
    lowest = float(np.min(offsets))
    highest = float(np.max(offsets))
    with np.errstate(over="ignore", invalid="ignore"):
        crosses = (samples + steps * lowest < lower) | (samples + steps * highest > upper)
        if np.any(crosses):
            return None
        # The step shrinks only when the interval is shorter than the stencil; the same
        # minimum as in _fit_stencil keeps the step bit for bit.
        fitted_steps = steps.copy()
        negative = offsets < 0.0
        positive = offsets > 0.0
        if np.any(negative):
            room = (samples - lower) / float(np.max(-offsets[negative]))
            fitted_steps = np.minimum(fitted_steps, room)
        if np.any(positive):
            room = (upper - samples) / float(np.max(offsets[positive]))
            fitted_steps = np.minimum(fitted_steps, room)
        nodes = samples[:, :, None] + fitted_steps[:, :, None] * offsets
        represented = (nodes - samples[:, :, None]) / fitted_steps[:, :, None]
    ordered = np.sort(nodes, axis=2)
    valid = (
        np.all(np.isfinite(nodes), axis=2)
        & np.all(ordered[:, :, 1:] != ordered[:, :, :-1], axis=2)
        & ~np.any(nodes[:, :, offsets != 0.0] == samples[:, :, None], axis=2)
    )
    spacing_floor = 32.0 * float(np.spacing(float(np.max(np.abs(offsets)))))
    tolerance = np.maximum(1e-6 * np.abs(offsets), spacing_floor)
    with np.errstate(invalid="ignore"):
        valid &= np.all(np.isfinite(represented), axis=2) & np.all(
            np.abs(represented - offsets) <= tolerance, axis=2
        )
        valid &= (fitted_steps > 0.0) & (fitted_steps < math.inf)
        valid &= ~np.any((nodes < lower[:, None]) | (nodes > upper[:, None]), axis=2)
    if not np.all(valid):
        return None
    return fitted_steps, nodes


def _validate_nodes(
    nodes: FloatArray, point: float, offsets: FloatArray, step: float, location: str
) -> None:
    """Reject stencil nodes that coincide, are not finite, or round materially.

    Parameters
    ----------
    nodes : numpy.ndarray
        Physical nodes ``point + step * offsets`` of one coordinate, one per offset.
    point : float
        Base coordinate.
    offsets : numpy.ndarray
        Intended relative offsets, including zero when the stencil contains it.
    step : float
        Physical step of the nodes.
    location : str
        Sample and dimension text used in error messages.

    Returns
    -------
    None
        The call returns only when every physical node is distinct, finite, and represents its
        intended offset within the stated tolerance. No stencil value is changed.

    Raises
    ------
    ValueError
        If a node is not finite, two nodes coincide, or a nonzero offset gives the base
        coordinate. Also if a represented offset ``(node - point) / step`` differs from its
        intended offset by more than ``max(1e-6 * abs(offset), 32 * spacing(max(abs(offsets))))``.
        The message names ``step_size``.

    Notes
    -----
    Floating-point rounding can erase a small perturbation at a large coordinate or move it.
    Nominal polynomial weights are exact
    only for nominal spacing, so a relative offset error gives a derivative error of the same
    order without a signal. Coincident nodes give a wrong slope, for example zero. The spacing
    term allows the rounding of the offsets themselves.
    """
    if (
        not np.all(np.isfinite(nodes))
        or np.unique(nodes).size != nodes.size
        or np.any(nodes[offsets != 0.0] == point)
    ):
        raise ValueError(
            f"step_size gives stencil nodes at {location} that are not distinct and finite; "
            "choose a representable step_size"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        represented = (nodes - point) / step
    spacing_floor = 32.0 * float(np.spacing(float(np.max(np.abs(offsets)))))
    tolerance = np.maximum(1e-6 * np.abs(offsets), spacing_floor)
    if not np.all(np.isfinite(represented)) or np.any(np.abs(represented - offsets) > tolerance):
        raise ValueError(
            f"rounding at {location} changes the stencil spacing of step_size by more than "
            "1e-6 of an offset; choose a larger representable step_size or rescale coordinates"
        )


def _resolve_bounds(
    samples: FloatArray, lower_bound: ArrayLike | None, upper_bound: ArrayLike | None
) -> tuple[FloatArray, FloatArray]:
    """Expand the derivative bounds to one ordered pair per dimension.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite design samples with shape ``(n_samples, n_dimensions)``.
    lower_bound, upper_bound : float, array_like, or None
        Scalar or dimension-sized bounds; None is unbounded.

    Returns
    -------
    lower, upper : numpy.ndarray
        Bounds with shape ``(n_dimensions,)``. An omitted bound gives ``-inf`` or ``inf``.

    Raises
    ------
    ValueError
        If a bound is complex, has the wrong size, or contains NaN. Also if a lower bound
        exceeds its upper bound, or if a sample lies outside the bounds.
    """
    n_dimension = samples.shape[1]
    lower = (
        np.full(n_dimension, -np.inf)
        if lower_bound is None
        else expand_row(lower_bound, n_dimension, name="lower_bound")
    )
    upper = (
        np.full(n_dimension, np.inf)
        if upper_bound is None
        else expand_row(upper_bound, n_dimension, name="upper_bound")
    )
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        raise ValueError("lower_bound and upper_bound must not contain NaN")
    if np.any(lower > upper):
        raise ValueError("lower_bound must not exceed upper_bound")
    if np.any((samples < lower) | (samples > upper)):
        raise ValueError("design_sample must lie inside lower_bound and upper_bound")
    return lower, upper


def _uses_base(stencils: list[_CoordinateStencil | None]) -> bool:
    """Return whether one coordinate stencil of a sample uses the base node.

    Parameters
    ----------
    stencils : list
        Fitted stencil of each coordinate, None for a fixed coordinate.

    Returns
    -------
    bool
        True when the sample block starts with the base point.
    """
    return any(coordinate is not None and coordinate.has_base for coordinate in stencils)


def _stencil_rows(
    sample: FloatArray, stencils: list[_CoordinateStencil | None], *, include_mixed: bool
) -> FloatArray:
    """List the evaluation rows of one sample in the sample-first block order.

    Parameters
    ----------
    sample : numpy.ndarray
        Base point with shape ``(n_dimensions,)``.
    stencils : list
        Fitted stencil of each coordinate, None for a fixed coordinate.
    include_mixed : bool
        Add the two-coordinate rows of a Hessian.

    Returns
    -------
    numpy.ndarray
        Rows with shape ``(n_rows, n_dimensions)``: the base point when a stencil uses it,
        then the perturbed nodes of each coordinate. For a Hessian, the grid of the perturbed
        nodes with nonzero first-derivative weights of each coordinate pair ``i < j``
        follows, with the node of ``i`` varying slowest.

    Notes
    -----
    Each row changes one or two coordinates and keeps every other coordinate at the sample
    value. A mixed node with a zero offset on one axis is an axial node of the other axis.
    The mixed grid therefore lists only the nodes that move both coordinates. Fixed
    coordinates add no rows.
    """
    rows: list[FloatArray] = []
    if _uses_base(stencils):
        rows.append(sample[None, :])
    for index, coordinate in enumerate(stencils):
        if coordinate is None:
            continue
        block = np.repeat(sample[None, :], coordinate.perturbed_nodes.size, axis=0)
        block[:, index] = coordinate.perturbed_nodes
        rows.append(block)
    if include_mixed:
        for first_index, row_stencil in enumerate(stencils):
            for second_index in range(first_index + 1, len(stencils)):
                column_stencil = stencils[second_index]
                if row_stencil is None or column_stencil is None:
                    continue
                row_nodes = row_stencil.mixed_perturbed_nodes
                column_nodes = column_stencil.mixed_perturbed_nodes
                block = np.repeat(sample[None, :], row_nodes.size * column_nodes.size, axis=0)
                block[:, first_index] = np.repeat(row_nodes, column_nodes.size)
                block[:, second_index] = np.tile(column_nodes, row_nodes.size)
                rows.append(block)
    return np.vstack(rows) if rows else np.empty((0, sample.size), dtype=np.float64)


def _axial_responses(
    block: FloatArray, stencils: list[_CoordinateStencil | None]
) -> tuple[list[FloatArray | None], int]:
    """Split the responses of one sample block into the responses of each axial stencil.

    Parameters
    ----------
    block : numpy.ndarray
        Responses of one sample, row-for-row with :func:`_stencil_rows`.
    stencils : list
        Fitted stencil of each coordinate, None for a fixed coordinate.

    Returns
    -------
    subsets : list
        For each coordinate, its responses in the node order of its stencil. The base response
        comes first when the stencil uses it. The entry is None for a fixed coordinate.
    cursor : int
        Row index of the first mixed response of the block.
    """
    uses_base = _uses_base(stencils)
    base = block[:1] if uses_base else block[:0]
    cursor = int(uses_base)
    subsets: list[FloatArray | None] = []
    for coordinate in stencils:
        if coordinate is None:
            subsets.append(None)
            continue
        count = coordinate.perturbed_nodes.size
        perturbed = block[cursor : cursor + count]
        cursor += count
        subsets.append(np.vstack((base, perturbed)) if coordinate.has_base else perturbed)
    return subsets, cursor


def _require_finite_derivatives(values: FloatArray) -> None:
    """Raise ValueError that names the first derivative entry that is not finite.

    Parameters
    ----------
    values : numpy.ndarray
        Derivatives with the axes (sample, output, dimension) for first derivatives, or
        (sample, output, dimension, dimension) for second derivatives.

    Returns
    -------
    None
        The call returns only when every derivative is finite. Empty arrays also pass. No
        value is changed.

    Raises
    ------
    ValueError
        If an entry is NaN or infinite. The message names its sample, output, and dimensions.

    Notes
    -----
    Finite responses can still give such an entry. A weighted sum, or its division by a step,
    can leave the float64 range.
    """
    nonfinite = np.argwhere(~np.isfinite(values))
    if nonfinite.size:
        sample, output, *dimensions = (int(index) for index in nonfinite[0])
        directions = " and ".join(f"dimension {dimension}" for dimension in dimensions)
        raise ValueError(
            f"finite-difference derivative of output {output} at sample {sample} with respect "
            f"to {directions} is not finite; its difference quotient leaves the float64 range, "
            "outside the supported domain"
        )


def _step_sizes(
    samples: FloatArray,
    step_size: ArrayLike | None,
    use_relative: bool,
    typical_x: ArrayLike,
    relative: FloatArray,
) -> FloatArray:
    """Calculate positive absolute steps for every sample and design dimension.

    Per-dimension steps match the matrix's final axis and apply across all sample rows. In
    relative scaling, NumPy expands these compatible shapes during arithmetic, called
    broadcasting. A row shape (1, n_dimensions) has a sample axis of length one, a singleton
    dimension.

    Parameters
    ----------
    samples : numpy.ndarray
        Base coordinates with shape ``(n_samples, n_dimensions)``.
    step_size : array_like or None
        Positive scalar or dimension-sized base steps ``h``; None infers the epsilon exponent
        from the stencil's leading truncation-error degree.
    use_relative : bool
        True gives the physical step ``h * max(abs(x), typical_x)``; False gives ``h``.
    typical_x : float or array_like
        Positive finite scalar or dimension-sized typical coordinate magnitudes.
    relative : numpy.ndarray
        Requested stencil offsets. Only an omitted ``step_size`` uses them, through their
        first-derivative coefficients.

    Returns
    -------
    numpy.ndarray
        Positive finite matrix with the same shape as ``samples``.

    Raises
    ------
    ValueError
        If explicit step or ``typical_x`` shapes or values are invalid, or if relative scaling
        overflows. With an omitted ``step_size``, also if the offsets are not distinct
        integers or have fewer than two entries; see :func:`finite_difference_coefficients`.

    Notes
    -----
    A relative step keeps the perturbation proportional to the coordinate magnitude, so it
    stays representable at large coordinates. ``typical_x`` sets the step scale near
    ``x = 0``, where ``abs(x)`` gives no scale. The step is
    ``delta = h * max(abs(x), typical_x)``. With ``typical_x = 1`` it equals
    ``h * max(abs(x), 1)``.

    For inferred steps, inspect the moment at the stencil size and increase its degree if it
    cancels numerically. A moment sums each coefficient times its offset raised to that degree.
    If the first uncancelled moment has degree ``m``, smooth first-derivative approximation error
    scales as ``h**(m-1)``. Response rounding error grows roughly as ``epsilon/h``, where
    ``epsilon`` is float64 machine precision. Balancing these terms gives ``h`` proportional to
    ``epsilon**(1/m)``. The centered stencil ``(-1, 0, 1)`` gives a cube-root scale; the forward
    stencil ``(0, 1)`` gives a square-root scale. This heuristic omits unknown derivative
    magnitudes, response scale, and function noise. It does not replace representability checks.

    The inference checks no moment equations. The weights that a derivative applies come from
    the fitted stencils, which :func:`_fit_stencil` checks. A fixed coordinate fits no stencil,
    so its requested weights are never applied.
    """
    if step_size is None:
        # The fitted stencils report ill-conditioning; a zero threshold avoids a second
        # warning for the same requested stencil.
        coefficients = finite_difference_coefficients(relative, 1, conditioning_threshold=0.0)
        leading_degree = relative.size
        terms = coefficients * relative**leading_degree
        tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.sum(np.abs(terms))))
        if abs(float(np.sum(terms))) <= tolerance:
            leading_degree += 1
        base = np.full(samples.shape[1], np.finfo(np.float64).eps ** (1.0 / leading_degree))
    else:
        base = as_float_array(step_size, name="step_size").reshape(-1)
        if np.any(~np.isfinite(base)) or np.any(base <= 0.0):
            raise ValueError("step_size must contain positive finite values")
        if base.size == 1:
            base = np.full(samples.shape[1], base[0])
        if base.size != samples.shape[1]:
            raise ValueError("step_size must be scalar or dimension-sized")
    if np.any(~np.isfinite(base)) or np.any(base <= 0.0):
        raise ValueError("step_size must contain positive finite values")
    typical = expand_row(typical_x, samples.shape[1], name="typical_x")
    if np.any(~np.isfinite(typical)) or np.any(typical <= 0.0):
        raise ValueError("typical_x must contain positive finite values")
    if use_relative:
        with np.errstate(over="ignore", invalid="ignore"):
            steps = base * np.maximum(np.abs(samples), typical)
        if np.any(~np.isfinite(steps)):
            raise ValueError("step_size produces nonfinite relative perturbations")
        return steps
    return np.repeat(base[None, :], samples.shape[0], axis=0)


@dataclass(frozen=True, slots=True)
class _EvaluationControls:
    """Hold the validated evaluation controls of one derivative call.

    Parameters
    ----------
    max_evaluations : int or None
        Nonnegative row limit, or None for no limit.
    batch_size : int or None
        Positive row cap per call, or None for one call with all rows.
    base_rows : tuple of numpy.ndarray or None
        Known finite base rows, one one-dimensional array per output group, or None.
    """

    max_evaluations: int | None
    batch_size: int | None
    base_rows: tuple[FloatArray, ...] | None


@dataclass(frozen=True, slots=True)
class _PlanOutputs:
    """Hold the outputs and call metadata of the evaluated rows of one derivative plan.

    Parameters
    ----------
    evaluated : tuple of numpy.ndarray
        One matrix per output group, row for row with the evaluated points, in call order.
    assembly : tuple of numpy.ndarray
        One matrix per output group, row for row with the planned points: ``evaluated`` with
        the known base row inserted as row 0 when it replaced that row, else ``evaluated``.
    metadata : tuple of object
        One snapshot of the metadata of each call, None for a call without metadata, or
        ``()`` when the trace is not retained.
    """

    evaluated: tuple[FloatArray, ...]
    assembly: tuple[FloatArray, ...]
    metadata: tuple[object, ...]


def _evaluation_controls(
    samples: FloatArray,
    max_evaluations: int | None,
    evaluation_batch_size: int | None,
    base_value: ArrayLike | tuple[ArrayLike, ...] | None,
) -> _EvaluationControls:
    """Validate the row budget, the row cap per call, and the known base value before planning.

    Parameters
    ----------
    samples : numpy.ndarray
        Design samples with shape ``(n_samples, n_dimensions)``.
    max_evaluations : int or None
        Candidate row limit; None for no limit.
    evaluation_batch_size : int or None
        Candidate row cap per call; None for one call.
    base_value : array_like, tuple of array_like, or None
        Candidate known base value: one row, or a tuple with one row per output group.

    Returns
    -------
    _EvaluationControls
        Validated controls. A base row becomes a finite float64 vector.

    Raises
    ------
    TypeError
        If a count is a Boolean, a float, or another non-integer.
    ValueError
        If ``max_evaluations`` is negative, ``evaluation_batch_size`` is below one, or
        ``base_value`` is given with other than one sample, is an empty tuple, or holds a row
        that is not a scalar, a vector, or a ``(1, width)`` matrix of finite real values.
    """
    if max_evaluations is not None:
        max_evaluations = validate_integer(max_evaluations, "max_evaluations", minimum=0)
    if evaluation_batch_size is not None:
        evaluation_batch_size = validate_integer(
            evaluation_batch_size, "evaluation_batch_size", minimum=1
        )
    if base_value is None:
        return _EvaluationControls(max_evaluations, evaluation_batch_size, None)
    if samples.shape[0] != 1:
        raise ValueError("base_value requires exactly one design sample")
    items = base_value if isinstance(base_value, tuple) else (base_value,)
    if not items:
        raise ValueError("base_value tuple must hold one row per output group")
    return _EvaluationControls(
        max_evaluations, evaluation_batch_size, tuple(_base_row(item) for item in items)
    )


def _base_row(value: ArrayLike) -> FloatArray:
    """Convert one known base row to a finite float64 vector.

    Parameters
    ----------
    value : array_like
        A real scalar, a one-dimensional array, or a ``(1, width)`` array. An empty
        one-dimensional array declares a group of width zero.

    Returns
    -------
    numpy.ndarray
        Finite float64 vector with one value per output column.

    Raises
    ------
    ValueError
        If the value is not real and finite, or has another shape.
    """
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError("base_value must be finite and real")
    row = np.array(raw, dtype=np.float64)
    if row.ndim == 0 or (row.ndim == 2 and row.shape[0] == 1):
        row = row.reshape(-1)
    if row.ndim != 1:
        raise ValueError(
            "base_value must hold one row per output group: a scalar, a vector, or a "
            "(1, width) matrix"
        )
    if not np.all(np.isfinite(row)):
        raise ValueError("base_value must be finite and real")
    return row


def _evaluate_plan(
    function: BatchedFunction,
    adapter: FunctionEvaluationAdapter | None,
    planned_points: FloatArray,
    controls: _EvaluationControls,
    *,
    replace_base: bool,
    retain_metadata: bool,
) -> tuple[FloatArray, _PlanOutputs]:
    """Evaluate the planned rows in batches, with a known base row and a row budget.

    The function removes planned row 0 when a known base value is given and the plan lists the
    base row there. It then compares the remaining rows with ``max_evaluations``, before any
    call. It cuts the rows in plan order into consecutive calls of at most ``batch_size`` rows.
    A plan without rows makes one call with zero rows, so the function declares its output
    widths. Each call returns arrays, a tuple of arrays, or a :class:`FunctionEvaluation`.
    The function copies the outputs of each call before the next call. A function that reuses
    one output buffer therefore cannot change the rows of an earlier call.

    Parameters
    ----------
    function : callable
        Supplied batched function.
    adapter : callable or None
        Supplied evaluation adapter, called as ``adapter(function, rows)``, or None.
    planned_points : numpy.ndarray
        Planned rows with shape ``(n_planned, n_dimensions)``, in plan order.
    controls : _EvaluationControls
        Validated row budget, row cap, and known base rows.
    replace_base : bool
        True when planned row 0 is the base row of the single design sample.
    retain_metadata : bool
        True keeps one metadata snapshot per call.

    Returns
    -------
    evaluated_points : numpy.ndarray
        The rows sent to the function, in call order.
    outputs : _PlanOutputs
        The evaluated outputs, the outputs aligned with the planned rows, and the call
        metadata.

    Raises
    ------
    DerivativeBudgetExceededError
        If the rows to evaluate exceed ``max_evaluations``. No call is made.
    ValueError
        If an output is invalid, if the output groups or widths change between calls, or if a
        known base row does not match the output groups and widths.
    """
    replace = controls.base_rows is not None and replace_base
    points = planned_points[1:] if replace else planned_points
    n_rows = points.shape[0]
    if controls.max_evaluations is not None and n_rows > controls.max_evaluations:
        raise DerivativeBudgetExceededError(n_rows, controls.max_evaluations)
    size = max(1, n_rows if controls.batch_size is None else controls.batch_size)
    parts: list[tuple[FloatArray, ...]] = []
    metadata: list[object] = []
    tuple_form = False
    for start in range(0, max(n_rows, 1), size):
        chunk = points[start : start + size]
        raw = function(chunk) if adapter is None else adapter(function, chunk)
        call_metadata: object | None = None
        if isinstance(raw, FunctionEvaluation):
            call_metadata = raw.metadata
            raw = raw.values
        if retain_metadata:
            # Snapshot now: an adapter can reuse and change one metadata object.
            metadata.append(snapshot_value(call_metadata))
        outputs = _function_outputs(raw, chunk.shape[0])
        if parts and (
            isinstance(raw, tuple) is not tuple_form
            or [group.shape[1] for group in outputs] != [group.shape[1] for group in parts[0]]
        ):
            raise ValueError("function output groups must remain stable between evaluation batches")
        tuple_form = isinstance(raw, tuple)
        # Copy now: a function can reuse and overwrite one output buffer in its next call.
        parts.append(tuple(group.copy() for group in outputs))
    evaluated = (
        parts[0]
        if len(parts) == 1
        else tuple(np.vstack(groups) for groups in zip(*parts, strict=True))
    )
    assembly = evaluated
    if controls.base_rows is not None:
        if len(controls.base_rows) != len(evaluated) or any(
            row.size != group.shape[1]
            for row, group in zip(controls.base_rows, evaluated, strict=False)
        ):
            raise ValueError("base_value must have one value per column of each function output")
        if replace:
            assembly = tuple(
                np.vstack((row[None, :], group))
                for row, group in zip(controls.base_rows, evaluated, strict=True)
            )
    return points, _PlanOutputs(evaluated, assembly, tuple(metadata))


def _function_outputs(value: object, n_sample: int) -> tuple[FloatArray, ...]:
    """Convert each supplied function output to a finite matrix with one row per point.

    Parameters
    ----------
    value : array_like or tuple of array_like
        A vector or response matrix with one sample per row, or independently differentiated
        outputs. Empty groups declare their width using two-dimensional arrays.
    n_sample : int
        Required supplied function row count.

    Returns
    -------
    tuple of numpy.ndarray
        At least one finite real matrix, each with the requested row count.

    Raises
    ------
    ValueError
        If the tuple is empty or an output is nonreal, NaN, infinite, incorrectly
        shaped, or has a mismatched row count.
    """
    values = value if isinstance(value, tuple) else (value,)
    if len(values) == 0:
        raise ValueError("function output tuple must contain at least one output")
    result: list[FloatArray] = []
    for output in values:
        array = as_float_array(output, name="function output")
        if array.ndim == 1:
            array = array[:, None]
        array = as_samples(array, name="function output")
        if array.shape[0] != n_sample:
            raise ValueError("function output must contain one row per evaluated point")
        result.append(array)
    return tuple(result)


def _validate_controls(use_relative: bool, retain_trace: bool) -> None:
    """Validate derivative options even when the sample batch or function outputs are empty.

    Parameters
    ----------
    use_relative, retain_trace : bool
        Step-scaling and retained-trace switches.

    Returns
    -------
    None
        The call returns only when both switches are Python Booleans. No control is changed.

    Raises
    ------
    TypeError
        If a switch has the wrong type.
    """

    if not isinstance(use_relative, bool):
        raise TypeError("use_relative_step_size must be bool")
    if not isinstance(retain_trace, bool):
        raise TypeError("retain_evaluation_trace must be bool")
