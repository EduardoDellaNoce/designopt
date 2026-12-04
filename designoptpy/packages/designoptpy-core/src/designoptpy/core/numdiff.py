# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Differentiate sampled signals and batched functions with finite differences.

A finite-difference derivative is a weighted sum of function values at nearby points. A
stencil is the set of integer offsets ``p_j`` of these points from the derivative point ``x``.
For the step ``h``, the stencil nodes are the points ``x + p_j * h``.

For ``n`` offsets and the derivative order ``m``, the weights ``w_j`` solve the polynomial
moment equations: ``sum_j w_j * p_j**k`` equals ``m!`` for ``k = m`` and zero for every other
``k`` in ``0, ..., n - 1``. The quotient ``sum_j w_j * f(x + p_j * h) / h**m`` then equals the
m-th derivative of every polynomial of degree below ``n``. This property is polynomial
exactness. The equations form a Vandermonde system, whose matrix holds the powers
of the offsets. Its condition number measures how strongly small input changes affect the
weights. A large condition number (ill-conditioning) means that the weights can amplify
rounding errors. A small weight at a far offset can still matter, because a moment multiplies
it by ``p_j**k``. :func:`gradient` and :func:`hessian` therefore skip only the nodes whose
weights are exactly zero.

Step selection balances truncation error with rounding error. Let ``q`` be the degree of the
first stencil moment that the weights of the derivative order ``d`` do not cancel; a stencil
moment is the sum of each weight times its offset raised to that degree. For a smooth function,
the truncation error of a d-th derivative is proportional to ``h**(q-d)``. The rounding error of
the responses grows roughly as ``epsilon / h**d``, where ``epsilon`` is the float64 machine
precision. Balancing the two terms gives ``h`` proportional to ``epsilon**(1/q)``. For the
central stencil ``(-1, 0, 1)``, this is a cube-root scale for a first derivative and a
fourth-root scale for a second derivative. For the forward stencil ``(0, 1)``, it is a
square-root scale for a first derivative. In terms of the order of accuracy ``q - d``, the
step is ``epsilon**(1/(accuracy + d))``. This heuristic
omits the unknown derivative magnitudes, the response scale, and function noise. It does not
guarantee an accurate derivative or an optimal step.

A relative step ``h * max(abs(x), typical_x)`` keeps the perturbation proportional to the
coordinate, so it stays representable at large coordinates. This is the rule of Dennis and
Schnabel. ``typical_x`` sets the step scale near ``x = 0``, where ``abs(x)`` gives none.

A Hessian holds all second partial derivatives. Its diagonal entries use second-derivative
weights. A mixed entry applies the products of the first-derivative weights of two coordinates
to the grid of their nodes. This grid is a tensor-product stencil.

Optional domain bounds keep every node inside a box. Near a bound, the stencil of a coordinate
shifts to the side with more room, and its step shrinks until every node fits. A shifted
stencil gets new weights. Equal bounds fix a coordinate: it gets no nodes and a zero
derivative, because the box allows no motion along it.

The supported numeric domain is ordinary engineering magnitudes in double precision
(float64). Three safeguards keep the results truthful in this domain:

- Generated derivative weights sum to zero, so each derivative first subtracts one response of
  its stencil. For a gradient or Hessian, it is the first stencil response (the base response
  when the stencil uses offset zero). For a signal, it is the value at the derivative sample.
  The subtraction does not change the exact result. It keeps a large constant response offset
  out of the weighted sum, which prevents the cancellation of large terms.
- The weighted sum is divided by the step once per derivative order: by ``h`` for a first
  derivative, by ``h`` twice for a diagonal second derivative, by the smaller and then the
  larger step for a mixed second derivative, and ``k`` times by ``h`` for a k-th signal
  derivative. No product such as ``h*h`` is formed, so a step whose square leaves the float64
  range stays usable. An intermediate quotient is subnormal only when the weighted sum or the
  final derivative is subnormal, so the divisions lose no precision that the inputs still had.
  A mixed entry divided by the larger step first could underflow to zero without a signal.
  The formulas do not rescale responses, weights, or steps that leave the float64 range.
- Before any function call, the stencil nodes must be finite and distinct, and rounding must
  not distort them materially; this error names ``step_size``. Nominal weights are exact only
  for nominal spacing, so a distorted node would give a derivative error of the same order
  without a signal. The weights of each fitted stencil must meet their moment equations; this
  error names ``relative_points``. A derivative that is not finite raises ``ValueError`` that
  names its sample, output, and dimensions, because finite responses alone cannot guarantee
  a finite weighted sum.

Examples
--------
>>> import numpy as np
>>> result = gradient(lambda x: x[:, 0] ** 2 + 3.0 * x[:, 1], [[1.0, 2.0]])
>>> np.round(result.values, 6)
array([[[2., 3.]]])
>>> result.evaluations
4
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
    """Store the outputs of one callback call together with its metadata.

    A supplied function or evaluation adapter can return this record instead of bare arrays.
    :func:`gradient`, :func:`hessian`, and the coefficient recovery of ``designoptpy.point``
    accept it. They use ``values`` as the outputs of the call and keep ``metadata`` as the
    evidence of that call.

    Parameters
    ----------
    values : array_like or tuple of array_like
        Real output arrays with one row per evaluated point. A tuple holds separate output
        groups. The record stores independent read-only copies.
    metadata : object or None, default=None
        Application-specific evidence of the call, for example its input sources or probe
        settings. The record keeps the same object; it does not copy or freeze it.
    """

    values: ArrayLike | tuple[ArrayLike, ...]
    metadata: object | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Convert the values to real arrays, keep a tuple as a tuple, and store copies."""
        values = (
            tuple(as_float_array(value, name="values") for value in self.values)
            if isinstance(self.values, tuple)
            else as_float_array(self.values, name="values")
        )
        object.__setattr__(self, "values", values)
        ImmutableArrayRecord.__post_init__(self)


class DerivativeBudgetExceededError(ValueError):
    """Report a stencil whose rows exceed ``max_evaluations``, raised before any callback call.

    The rows of a stencil are known before any work starts, so an excess is an input contract
    violation, a ``ValueError``. The function was not called.

    Attributes
    ----------
    requested_rows : int
        Rows that the derivative call would send to the function, a nonnegative integer. A
        base row that a known base value replaces is not counted.
    max_evaluations : int
        The supplied row limit, a nonnegative integer smaller than ``requested_rows``.
    """

    def __init__(self, requested_rows: int, max_evaluations: int) -> None:
        """Store the planned rows and the limit, and build the error message."""
        super().__init__(
            f"finite-difference stencil needs {requested_rows} evaluation rows, more than "
            f"max_evaluations={max_evaluations}"
        )
        self.requested_rows = requested_rows
        self.max_evaluations = max_evaluations


@dataclass(frozen=True, slots=True, eq=False)
class DerivativeResult(ImmutableArrayRecord):
    """Store derivatives and the optional trace of the evaluations that produced them.

    The axes of ``values`` are sample, output, and one or two derivative directions, so each
    entry is one partial derivative of one output at one sample.

    Attributes
    ----------
    values : numpy.ndarray
        Gradients with shape ``(n_samples, n_outputs, n_dimensions)``, or Hessians with two
        trailing dimension axes.
    evaluation_points : numpy.ndarray
        Points sent to the function, one per row, in call order. A base row that a known base
        value replaced is not included. Empty with known column count when the trace is not
        retained.
    function_values : numpy.ndarray
        Function values row for row with ``evaluation_points``.
    relative_points : numpy.ndarray
        Requested stencil offsets.
    step_sizes : numpy.ndarray
        Requested physical steps with shape ``(n_samples, n_dimensions)``.
    gradient_values : numpy.ndarray or None, default=None
        Gradients computed with a Hessian from the same axial stencil; None for a gradient.
    evaluations : int
        Keyword-only and required. Rows sent to the function or adapter over all calls, a
        nonnegative integer. It excludes a base row that a known base value replaced. It is
        exact also without the trace; with the trace, it equals
        ``evaluation_points.shape[0]``.
    batch_metadata : tuple of object, default=()
        Keyword-only. One entry per callback call, in call order, including a call with zero
        rows. Each entry is a read-only snapshot of the ``metadata`` of a returned
        :class:`FunctionEvaluation`, taken right after its call, or None for a call without
        metadata. ``()`` when the trace is not retained.

    Notes
    -----
    ``relative_points`` and ``step_sizes`` describe the requested stencil. With domain bounds,
    the fitted stencil of a coordinate can be shifted or use a smaller step, and a fixed
    coordinate has no nodes. ``evaluation_points`` records the nodes that were evaluated.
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
    """Calculate finite-difference weights for a stencil of integer offsets.

    The weights solve the polynomial moment equations of the module docstring.

    Parameters
    ----------
    sampled_points : array_like
        Distinct finite integer offsets relative to the differentiation point.
    derivative_order : int
        Positive derivative order smaller than the number of offsets.
    conditioning_threshold : float, default=1e-12
        Smallest reciprocal condition number of the Vandermonde matrix that gives no warning,
        in ``[0, 1]``. Zero disables the warning.

    Returns
    -------
    numpy.ndarray
        Weights in the order of ``sampled_points``. Divide their weighted sum by the step once
        per derivative order.

    Raises
    ------
    ValueError
        If offsets, derivative order, or threshold are invalid.

    Warns
    -----
    RuntimeWarning
        When the reciprocal condition number is below ``conditioning_threshold``. The weights
        are still returned.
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

    Interior samples use a centered stencil. Samples near the two ends use the same number of
    points, shifted to stay inside the signal.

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
        Derivative estimate at every signal sample.

    Raises
    ------
    ValueError
        If the coordinates are materially nonuniform or another signal input is invalid.
        Also if a derivative is not finite, outside the supported numeric domain of the
        module docstring.

    Warns
    -----
    RuntimeWarning
        When the weights of a stencil are ill-conditioned, once per distinct stencil and call;
        see :func:`finite_difference_coefficients`.

    Notes
    -----
    Uniform-spacing weights are exact only on a uniform grid. A coordinate error ``d`` at one
    stencil point changes the result by about ``abs(f') * d * sum(abs(w)) / h**k``. Float64
    rounding of a uniform grid changes each interval by only a few floating-point spacings of
    the largest coordinate, so the coordinate tolerance accepts ten such spacings. A larger
    deviation is real irregularity, not rounding, and raises. The ``1e-6`` cap keeps the
    tolerance relative to the step at a large coordinate origin.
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
        """Return the weights of the offsets ``relative``, solved and warned once per stencil."""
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
    """Calculate gradients of a batched function with finite differences, sample axis first.

    The function evaluates nodes displaced along one coordinate at a time and weights the
    responses to estimate each partial derivative; the module docstring gives the theory. The
    gradients of several outputs form one Jacobian matrix per design.

    Parameters
    ----------
    function : callable
        Function or callable object that receives the generated points as rows, with shape
        ``(n_rows, n_dimensions)``. It is called once per batch (see
        ``evaluation_batch_size``). Each output must have one row per point; tuple outputs are
        differentiated independently. It can return a :class:`FunctionEvaluation`, whose
        ``metadata`` the result keeps in ``batch_metadata``.
    design_sample : array_like
        Finite base points with shape ``(n_samples, n_dimensions)``.
    step_size : array_like or None, default=None
        Positive finite scalar or one value per dimension: the base step ``h``. None infers
        ``h = epsilon**(1/q)`` from the stencil (see the module docstring).
    use_relative_step_size : bool, default=True
        True uses the physical step ``h * max(abs(x), typical_x)`` for each coordinate ``x``.
        False uses ``h`` at every sample. Tradeoff: the relative step stays representable at
        large coordinates, but it increases the truncation error at large ``abs(x)`` when the
        curvature does not grow with ``x``. For example, the derivative of ``sin`` at
        ``x = 1e3`` has the error ``3.4e-6`` with the relative step and ``3.6e-9`` with the
        absolute step. For such coordinates, use False.
    typical_x : float or array_like, default=1.0
        Positive finite scalar or one value per dimension. Where ``abs(x)`` is smaller, the
        relative step is ``h * typical_x``, which can be a large relative change for a small
        variable; set it to the characteristic size of the variable. Only relative steps use it.
    relative_points : array_like, default=(-1, 0, 1)
        Distinct integer stencil offsets, at least two.
    lower_bound, upper_bound : float or array_like or None, default=None
        Domain bounds of the function: a scalar for every dimension or one value per
        dimension. None is unbounded, and infinite entries are allowed. Bounds must be
        ordered, contain no NaN, and contain every design sample. Equal bounds fix a
        coordinate.
    evaluation_adapter : callable or None, default=None
        Function called as ``adapter(function, rows)`` for each batch, instead of
        ``function(rows)``. It can return a :class:`FunctionEvaluation` with call metadata.
    retain_evaluation_trace : bool, default=True
        Keep the evaluation trace: the points, their function values, and the metadata of
        each call. False keeps the derivatives, steps, and ``evaluations`` but returns empty
        trace matrices with known column counts and an empty ``batch_metadata``.
    max_evaluations : int or None, default=None
        Hard limit on the rows sent to the function, a nonnegative integer. It counts rows,
        not calls, and excludes a base row that ``base_value`` replaces. The planned rows of
        the whole call are compared with the limit before the first call. None sets no limit.
    evaluation_batch_size : int or None, default=None
        Largest number of rows in one call, a positive integer. The planned rows are cut in
        plan order into consecutive calls, so rows of different samples can share one call.
        None sends all rows in one call. Batches do not change the derivative of a function
        that treats its rows independently; a function whose batch arithmetic differs at
        rounding level gives other last bits.
    base_value : array_like or tuple of array_like or None, default=None
        Known function value at the single design sample; it requires exactly one sample. For
        a function with one output it is one row: a real scalar (width one), a vector, or a
        ``(1, width)`` array. For a tuple-valued function it is a tuple with one such row per
        output group; an empty vector declares a group of width zero. The value replaces the
        base row only for a stencil with a nonzero weight at offset zero, for example
        ``(0, 1)``. The default ``(-1, 0, 1)`` has a zero first-derivative weight there, so
        the value is only checked. The value must come from the same function at the same
        sample; the function cannot verify this. None evaluates the base row when the stencil
        uses it.

    Returns
    -------
    DerivativeResult or tuple of DerivativeResult
        Gradients with shape ``(n_samples, n_outputs, n_dimensions)`` and the evaluation
        trace. A tuple-valued function gives one result per output group. These results share
        the same rows, so they report the same ``evaluations`` and ``batch_metadata``. A fixed
        coordinate has zero derivatives.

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
        widths change between batches. Also if a safeguard of the module docstring fails: the
        nodes (the message names ``step_size``), the weights of a fitted stencil (the message
        names ``relative_points``), or a derivative that is not finite. A fixed coordinate
        fits no stencil, so a call whose coordinates are all fixed checks no weights.

    Warns
    -----
    RuntimeWarning
        When the weights of a fitted stencil are ill-conditioned, once per distinct stencil
        and call; see :func:`finite_difference_coefficients`.

    Notes
    -----
    The algorithm has three steps:

    1. Fit one stencil per sample coordinate. Without bounds, it is the requested stencil.
       When an end of the stencil crosses a bound, the offsets shift to the side with more
       room, and the step shrinks until every node fits inside the bounds. A shifted stencil
       gets new weights. A fixed coordinate gets no stencil.
    2. Validate the nodes ``x + h * offsets`` of each fitted stencil before any evaluation.
       The nodes must be finite and distinct, and each nonzero offset must change ``x``.
       Rounding may change each relative offset ``(node - x) / h`` by at most
       ``max(1e-6 * abs(offset), 32 * spacing(max abs offset))``. The weights must satisfy
       their moment equations within ``1e-6`` of the summed term magnitudes, so a failed
       solve raises instead of giving wrong weights.
    3. Evaluate every node with a nonzero weight, in one call or in batches. A known
       ``base_value`` replaces the base row, and ``max_evaluations`` is checked against the
       remaining rows before the first call.

    The rows are ordered sample first: the base point when a stencil has a nonzero weight at
    offset zero, then the perturbed nodes grouped by dimension. A central gradient therefore
    evaluates ``2 * n_dimensions`` rows per sample. Without bounds, every sample block has the
    same size. A plan without rows, for example when every coordinate is fixed, still makes one
    call with a ``(0, n_dimensions)`` matrix, so that the function declares its output widths.
    That call counts zero ``evaluations``. When several coordinates fail, the first failing
    coordinate, in sample order, raises its error.

    For example, the forward stencil ``(0, 1)`` of a function of three coordinates evaluates
    four rows: the base row and one node per coordinate. With ``base_value`` it evaluates three
    rows and gives the same gradient.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace)
    known = _evaluation_controls(samples, max_evaluations, evaluation_batch_size, base_value)
    stencil = as_vector(relative_points, name="relative_points")
    weight_cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]] = {}
    steps = _step_sizes(samples, step_size, use_relative_step_size, typical_x, stencil, 1)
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
    step_size: ArrayLike | None = 1e-4,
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
    """Calculate Hessians of a batched function with finite differences, sample axis first.

    Diagonal entries use second-derivative weights, and mixed entries use a tensor-product
    stencil (see the module docstring). Each coordinate gets one fitted and validated stencil,
    with the same bound, node, and weight rules as :func:`gradient`. The same rows also give
    the gradients.

    Parameters
    ----------
    function : callable
        As in :func:`gradient`.
    design_sample : array_like
        Finite base points with shape ``(n_samples, n_dimensions)``.
    step_size : array_like or None, default=1e-4
        Positive finite scalar or one value per dimension: the base step ``h``. None infers
        ``h = epsilon**(1/q)`` from the second-derivative weights of the stencil (see the module
        docstring). The mixed entries use the same step.
    use_relative_step_size : bool, default=True
        As in :func:`gradient`, with the same truncation-error tradeoff at large ``abs(x)``.
    typical_x : float or array_like, default=1.0
        As in :func:`gradient`.
    relative_points : array_like, default=(-1, 0, 1)
        Distinct integer stencil offsets, at least three, so that they support both first-
        and second-derivative weights.
    lower_bound, upper_bound : float or array_like or None, default=None
        As in :func:`gradient`.
    evaluation_adapter : callable or None, default=None
        As in :func:`gradient`.
    retain_evaluation_trace : bool, default=True
        As in :func:`gradient`.
    max_evaluations : int or None, default=None
        As in :func:`gradient`.
    evaluation_batch_size : int or None, default=None
        As in :func:`gradient`.
    base_value : array_like or tuple of array_like or None, default=None
        As in :func:`gradient`. The default stencil ``(-1, 0, 1)`` has the second-derivative
        weight ``-2`` at offset zero, so the value saves the base row.

    Returns
    -------
    DerivativeResult or tuple of DerivativeResult
        Symmetric Hessians with shape ``(n_samples, n_outputs, n_dimensions,
        n_dimensions)``, and the gradients from the same axial stencil in
        ``gradient_values``. A tuple-valued function gives one result per output group; these
        results report the same ``evaluations`` and ``batch_metadata``. A fixed coordinate
        has a zero Hessian row and column.

    Raises
    ------
    TypeError
        If ``use_relative_step_size`` or ``retain_evaluation_trace`` is not Boolean, or if
        ``max_evaluations`` or ``evaluation_batch_size`` is not an integer.
    DerivativeBudgetExceededError
        If the planned rows exceed ``max_evaluations``, before any call of the function.
    ValueError
        For the conditions of :func:`gradient`. Also if a fitted stencil is too short for a
        second derivative (the message names ``derivative_order``).

    Warns
    -----
    RuntimeWarning
        When the weights of a fitted stencil are ill-conditioned, once per distinct stencil
        and call; see :func:`finite_difference_coefficients`.

    Notes
    -----
    The rows of each sample are the base point when a stencil uses it, the axial nodes of each
    coordinate, and then, for each coordinate pair, the grid of their nodes with nonzero
    first-derivative weights. A grid node with a zero offset on one axis is an axial node of
    the other axis, so it is not evaluated again. For example, the default Hessian of a
    function of three coordinates evaluates nineteen rows: the base row, six axial rows, and
    four corner rows for each of the three coordinate pairs. With ``base_value`` it evaluates
    eighteen rows and gives the same Hessian and gradient.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace)
    known = _evaluation_controls(samples, max_evaluations, evaluation_batch_size, base_value)
    stencil = as_vector(relative_points, name="relative_points")
    weight_cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]] = {}
    steps = _step_sizes(samples, step_size, use_relative_step_size, typical_x, stencil, 2)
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
    """Calculate gradients from stored finite-difference evaluations without new calls.

    The function applies the supplied stencil weights and steps to the stored responses.

    Parameters
    ----------
    function_values : array_like
        Finite responses, one row per stencil point, in the row order of :func:`gradient`:
        sample blocks with the optional base point first, then the perturbed points grouped by
        dimension. A vector is one output.
    is_base_point_included : bool
        Whether each sample block starts with its base response.
    active_coefficients : array_like
        Finite weights: the base weight first when included, then the perturbation weights.
        At least one perturbation weight is required.
    step_sizes : array_like
        Positive matrix of shape ``(n_samples, n_dimensions)``.

    Returns
    -------
    numpy.ndarray
        Gradients with shape ``(n_samples, n_outputs, n_dimensions)``. An empty batch keeps
        the output width of a two-dimensional ``function_values`` and the dimensions of
        ``step_sizes``.

    Raises
    ------
    TypeError
        If ``is_base_point_included`` is not Boolean.
    ValueError
        If an input is invalid, the row count does not match the block layout, or a
        derivative is not finite (see the module docstring).

    Notes
    -----
    Only unbounded :func:`gradient` results fit this path, because their sample blocks share
    one stencil layout. Bounds can shift the stencil of a coordinate, change its weights, or
    remove its nodes, so a bounded result has no single weight vector. Supplied weights can
    have a small nonzero sum, so the function keeps their literal weighted sum instead of
    subtracting a response. It computes the sum with extended-precision products, which reduce
    cancellation error.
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

    The arguments are those of :func:`gradient_from_function_values` after validation. An
    entry that leaves the float64 range is not finite; the caller reports it.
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
        Row whose response is subtracted before the weighted sum of generated weights. None
        keeps the literal weighted sum of supplied weights, computed by ``math.sumprod`` with
        extended-precision products.

    Returns
    -------
    numpy.ndarray
        One derivative per output. An entry is infinite or NaN when the weighted sum or a
        division leaves the float64 range; the public caller reports it.

    Notes
    -----
    The module docstring explains the subtraction and the division order. The subtraction is
    unconditional: a computed weight sum that differs from zero by rounding would otherwise
    multiply the full constant offset.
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
        """Nodes other than the base node, in stencil order, as a view of ``nodes``."""
        return self.nodes[int(self.has_base) :]

    @property
    def mixed_indices(self) -> NDArray[np.intp]:
        """Increasing indices of the nodes with a nonzero first-derivative weight.

        Only these nodes enter a mixed Hessian product, because a zero factor makes the product
        weight zero. The comparison with zero is exact.
        """
        return np.flatnonzero(self.first != 0.0)

    @property
    def mixed_uses_base(self) -> bool:
        """Whether the base node is present and has a nonzero first-derivative weight."""
        return self.has_base and bool(self.first[0] != 0.0)

    @property
    def mixed_perturbed_nodes(self) -> FloatArray:
        """Copy of the non-base nodes with a nonzero first-derivative weight, in stencil order.

        The base is excluded so that it is not evaluated again among the mixed rows.
        """
        return self.nodes[self.mixed_indices[int(self.mixed_uses_base) :]]


def _stencil_weights(
    offsets: FloatArray,
    degree: int,
    cache: dict[tuple[float, ...], tuple[FloatArray, FloatArray | None]],
) -> tuple[FloatArray, FloatArray | None]:
    """Return verified unit-step weights of one stencil: first, and second when ``degree`` is 2.

    ``second`` is None when ``degree`` is 1. Bounds can shift the stencils of many samples in
    the same way, so ``cache`` solves each distinct stencil once per call.

    Raises
    ------
    ValueError
        If the offsets are invalid, or if a weight vector is not finite or misses its moment
        equations. The moment message names ``relative_points``.

    Warns
    -----
    RuntimeWarning
        When the Vandermonde matrix is ill-conditioned; see
        :func:`finite_difference_coefficients`.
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
    """Check that unit-step weights of derivative order ``order`` meet their moment equations.

    Returns
    -------
    bool
        True when every weight is finite and each moment ``sum_j weights[j] * offsets[j]**k``,
        ``k = 0, ..., n - 1`` with ``n = offsets.size``, meets its target (see the module
        docstring) within ``1e-6`` times the summed term magnitudes plus the target. NaN or
        infinite moments give False.

    Notes
    -----
    A backward-stable solve leaves a residual near ``n * epsilon`` relative to the term
    magnitudes. The ``1e-6`` tolerance, equal to the offset tolerance of
    :func:`_validate_nodes`, accepts ill-conditioned but solved stencils. It rejects the
    weights of a failed solve, for example when an offset power exceeds the float64 range.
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
        The nodes with a nonzero weight, base first, their unit-step weights, and the fitted
        step. None for a fixed coordinate (``lower == upper``).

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
    highest offset, so it ends at ``x``. In an interval narrower than the stencil both ends
    can cross; a shift toward the upper side at the upper bound would then leave no room, and
    the step would collapse to zero. The step then shrinks until the interval holds every
    node.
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

    Notes
    -----
    Each statement applies the per-sample formula of :func:`hessian` to all samples at once,
    with the same subtraction, weights, and division order, so the values are equal.
    Out-of-range sums give infinity or NaN, which the caller reports.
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
        ``(n_samples, n_dimensions, n_offsets)``, equal to the values that
        :func:`_fit_stencil` gives for each coordinate. None when the sample set is empty, a
        coordinate is fixed, a stencil crosses a bound, or a node set fails a check of
        :func:`_validate_nodes` or the bound check of :func:`_fit_stencil`. The caller then
        fits each coordinate on its own, which raises the error of the first failing
        coordinate.

    Notes
    -----
    A stencil that keeps its offsets shares one weight vector, so every sample block has the
    same row layout and the steps of :func:`gradient` and :func:`hessian` run as array
    statements over the sample axis.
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

    Raises
    ------
    ValueError
        If a node is not finite, two nodes coincide, or a nonzero offset gives the base
        coordinate. Also if a represented offset ``(node - point) / step`` differs from its
        intended offset by more than ``max(1e-6 * abs(offset), 32 * spacing(max(abs(offsets))))``.
        The message names ``step_size``.

    Notes
    -----
    Rounding can erase or move a small perturbation at a large coordinate. Coincident nodes
    give a wrong slope, for example zero. The spacing term allows the rounding of the offsets
    themselves.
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

    Returns
    -------
    lower, upper : numpy.ndarray
        Bounds with shape ``(n_dimensions,)``. A None bound gives ``-inf`` or ``inf``.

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
    """Return whether any coordinate stencil of a sample uses the base node."""
    return any(coordinate is not None and coordinate.has_base for coordinate in stencils)


def _stencil_rows(
    sample: FloatArray, stencils: list[_CoordinateStencil | None], *, include_mixed: bool
) -> FloatArray:
    """List the evaluation rows of one sample in the sample-first block order.

    Returns
    -------
    numpy.ndarray
        Rows with shape ``(n_rows, n_dimensions)``: the base point when a stencil uses it,
        then the perturbed nodes of each coordinate. With ``include_mixed``, the grid of the
        perturbed nodes with nonzero first-derivative weights of each coordinate pair
        ``i < j`` follows, with the node of ``i`` varying slowest. Fixed coordinates (None
        stencils) add no rows.

    Notes
    -----
    A mixed node with a zero offset on one axis is an axial node of the other axis, so the
    mixed grid lists only the nodes that move both coordinates.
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

    ``block`` holds the responses of one sample, row for row with :func:`_stencil_rows`.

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
    """Raise ValueError that names the sample, output, and dimensions of the first nonfinite entry.

    ``values`` has the axes (sample, output, dimension) or (sample, output, dimension,
    dimension). An empty array passes.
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
    derivative_order: int,
) -> FloatArray:
    """Calculate the requested physical step of every sample and dimension.

    Parameters
    ----------
    samples : numpy.ndarray
        Base coordinates with shape ``(n_samples, n_dimensions)``.
    step_size : array_like or None
        Positive scalar or dimension-sized base steps ``h``. None infers ``epsilon**(1/q)``
        from the weights of ``derivative_order`` for ``relative`` (see the module docstring).
    use_relative : bool
        True gives the physical step ``h * max(abs(x), typical_x)``; False gives ``h``.
    typical_x : float or array_like
        Positive finite scalar or dimension-sized typical coordinate magnitudes.
    relative : numpy.ndarray
        Requested stencil offsets.
    derivative_order : int
        Order ``d`` of the derivative weights that set an inferred step: 1 or 2.

    Returns
    -------
    numpy.ndarray
        Positive finite matrix with the same shape as ``samples``.

    Raises
    ------
    ValueError
        If explicit step or ``typical_x`` shapes or values are invalid, or if relative scaling
        overflows. With an omitted ``step_size``, also if the offsets are not distinct
        integers or are too few for ``derivative_order``; see
        :func:`finite_difference_coefficients`.

    Notes
    -----
    The inference takes ``q`` as the stencil size, or one more when the moment of that degree
    cancels numerically. It checks no moment equations, because the weights that a derivative
    applies come from the fitted stencils, which :func:`_fit_stencil` checks. A fixed
    coordinate fits no stencil, so its requested weights are never applied.
    """
    if step_size is None:
        # The fitted stencils report ill-conditioning; a zero threshold avoids a second
        # warning for the same requested stencil.
        coefficients = finite_difference_coefficients(
            relative, derivative_order, conditioning_threshold=0.0
        )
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

    The arguments are those of :func:`gradient`. A base row becomes a finite ``float64``
    vector.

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
    """Convert a known base row (scalar, vector, or ``(1, width)``) to a ``float64`` vector.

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

    The function removes planned row 0 when a known base value is given and ``replace_base``
    says that row 0 is the base row. It then compares the remaining rows with
    ``max_evaluations``, before any call, and cuts them in plan order into consecutive calls.
    A plan without rows makes one call with zero rows, so the function declares its output
    widths. The outputs of each call are copied before the next call, so a function that
    reuses one output buffer cannot change the rows of an earlier call.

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
    """Convert each function output to a finite matrix with ``n_sample`` rows.

    ``value`` is a vector, a matrix, or a tuple of output groups. A vector becomes one column.
    An empty group declares its width with a two-dimensional array.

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
    """Require both switches to be Python Booleans, also for an empty sample batch.

    Raises
    ------
    TypeError
        If a switch has the wrong type.
    """

    if not isinstance(use_relative, bool):
        raise TypeError("use_relative_step_size must be bool")
    if not isinstance(retain_trace, bool):
        raise TypeError("retain_evaluation_trace must be bool")
