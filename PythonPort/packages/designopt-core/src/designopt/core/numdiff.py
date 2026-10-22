"""Differentiate sampled signals and batched functions with finite differences.

Return derivatives and, when requested, the evaluations used to calculate them. A stencil is the
set of offsets where the function is evaluated. Its weights reproduce polynomial derivatives.
Step selection balances truncation error with floating-point error. Validate perturbations before
evaluating the supplied function.

Supported numeric domain: ordinary engineering magnitudes in double precision.
Each derivative is a weighted sum of responses divided by a step product. The step product is
h for a first derivative, h_i*h_j for a second derivative, and h**k for a k-th signal
derivative. The formulas use this plain form. They do not rescale responses, weights, or steps
that leave the float64 range. Generated derivative weights sum to zero, so they first subtract
the first response. This keeps a large constant response offset out of the weighted sum.
Outside the domain, a local check raises ValueError that names the quantity:

- A step product that is not a normal float64 number raises before the function is called.
  A normal float64 number is finite and at least about 2.2e-308 in magnitude.
- A step that collapses or rounds materially at its base coordinate raises before the call.
- A derivative that is not finite raises and names its sample, output, and dimensions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_samples,
    as_vector,
)

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]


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
        Stencil evaluation points stored with one sample per row and passed to the function.
    function_values : numpy.ndarray
        Function values corresponding row-for-row to ``evaluation_points``.
    relative_points : numpy.ndarray
        Dimensionless stencil offsets requested by the caller.
    step_sizes : numpy.ndarray
        Absolute perturbation sizes of shape ``(n_samples, n_dimensions)``.
    gradient_values : numpy.ndarray, optional
        Gradients computed alongside a Hessian, otherwise ``None``.
    """

    values: FloatArray
    evaluation_points: FloatArray
    function_values: FloatArray
    relative_points: FloatArray
    step_sizes: FloatArray
    gradient_values: FloatArray | None = None


def finite_difference_coefficients(
    sampled_points: object,
    derivative_order: int,
    conditioning_threshold: float = 1e-12,
) -> FloatArray:
    """Calculate finite-difference weights for a set of integer evaluation offsets.

    The set of offsets is a finite-difference stencil. Solve polynomial moment equations so
    the weights reproduce derivatives up to the stencil's polynomial degree.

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
    signal_values: object,
    signal_step: object = 1.0,
    derivative_order: int = 1,
    n_point: int = 7,
) -> FloatArray:
    """Calculate derivatives of a uniformly sampled, one-dimensional signal.

    A stencil selects nearby points for a weighted derivative sum. Center it inside the signal
    and shift it near the endpoints.

    Parameters
    ----------
    signal_values : array_like
        Finite one-dimensional samples.
    signal_step : float or array_like, default=1.0
        Positive uniform spacing, or a finite, strictly increasing coordinate vector whose
        spacing is uniform to floating-point tolerance. Coordinate rounding cannot justify
        interval differences greater than ``1e-6`` times the first interval.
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
        Also raised outside the supported numeric domain: if ``step**derivative_order`` is not
        a normal float64 number, or if a derivative is not finite. The module docstring states
        the domain.

    Notes
    -----
    Limit spacing error by both coordinate rounding and interval magnitude. A large coordinate
    origin must not admit a materially irregular grid. Zero-sum derivative weights remove a
    constant response before accumulation. This keeps a large response offset from adding
    rounding error to terms that cancel.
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
    with np.errstate(over="ignore", under="ignore"):
        divisor = float(np.float64(step) ** derivative_order)
    # Local domain check: the plain formula divides by step**derivative_order.
    if not np.finfo(np.float64).tiny <= divisor < np.inf:
        raise ValueError(
            f"signal_step={step:.3g} gives step**{derivative_order} that is not a normal "
            "float64 number, outside the supported domain"
        )
    result = np.empty_like(signal)
    half = n_point // 2
    coefficient_cache: dict[tuple[int, ...], FloatArray] = {}
    for index in range(signal.size):
        start = min(max(index - half, 0), signal.size - n_point)
        sample_indices = np.arange(start, start + n_point)
        relative = sample_indices - index
        stencil = tuple(int(item) for item in relative)
        coefficients = coefficient_cache.get(stencil)
        if coefficients is None:
            coefficients = finite_difference_coefficients(relative, derivative_order)
            coefficient_cache[stencil] = coefficients
        result[index] = _weighted_derivative(signal[sample_indices, None], coefficients, divisor)[0]
    nonfinite = np.flatnonzero(~np.isfinite(result))
    if nonfinite.size:
        raise ValueError(
            f"signal derivative at sample {int(nonfinite[0])} is not finite; its difference "
            "quotient leaves the float64 range, outside the supported domain"
        )
    return result


def gradient(
    function: BatchedFunction,
    design_sample: object,
    *,
    step_size: object | None = None,
    use_relative_step_size: bool = False,
    relative_points: object = (-1, 0, 1),
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    retain_evaluation_trace: bool = True,
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Calculate gradients for batched scalar or vector outputs, with the sample axis first.

    Evaluate points displaced along one coordinate at a time, then weight the results to
    approximate each partial derivative. Validate step representability before supplied function
    evaluation.

    The evaluation offsets form a finite-difference stencil. A scalar output's partial
    derivatives form its gradient; stacking those gradients for multiple outputs gives a
    Jacobian matrix. The sample axis stores one such matrix per design. A supplied wrapper that
    changes function evaluation conventions is an adapter.

    Parameters
    ----------
    function : callable
        Function or callable object receiving all generated points in one call, with shape
        ``(n_evaluations, n_dimensions)``. Each output must have one row per evaluation;
        tuple outputs are differentiated independently.
    design_sample : array_like
        Base points with shape ``(n_samples, n_dimensions)``.
    step_size : array_like, optional
        Positive scalar or one positive value per dimension. If omitted, a step is inferred
        from the stencil to balance approximation error and floating-point rounding error.
    use_relative_step_size : bool, default=False
        Scale each dimensional step by the absolute base value, with the supplied step
        retained as the minimum near zero.
    relative_points : array_like, default=(-1, 0, 1)
        Distinct integer stencil offsets.
    evaluation_adapter : callable, optional
        Supplied wrapper function called as ``adapter(function, evaluation_points)`` instead
        of invoking ``function`` directly.
    retain_evaluation_trace : bool, default=True
        Retain the evaluation trace: stencil points and their function values. False keeps
        derivative and step evidence but returns empty trace matrices with known column
        counts.

    Returns
    -------
    DerivativeResult or tuple of DerivativeResult
        Gradients with shape ``(n_samples, n_outputs, n_dimensions)`` and the flattened
        evaluation data. Tuple-valued functions produce one result per tuple element.

    Raises
    ------
    TypeError
        If ``use_relative_step_size`` or ``retain_evaluation_trace`` is not Boolean.
    ValueError
        If an input is invalid or the run leaves the supported numeric domain: a step that
        collapses or rounds materially, a step ``h`` that is not a normal float64 number, or
        a derivative that is not finite. The module docstring states the domain.

    Warns
    -----
    RuntimeWarning
        When the stencil weights are ill-conditioned; see
        :func:`finite_difference_coefficients`.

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
    it does not guarantee an accurate derivative or an optimal step.

    The evaluation order is sample-first: an optional base point, then perturbations grouped by
    dimension. Coefficients numerically equal to zero are omitted from the evaluation set. Steps
    that collapse, overflow, or differ materially from their requested offsets raise
    ``ValueError`` before calling the function. Scale coordinates or select representable
    relative steps when the absolute default is too small for a large coordinate.
    Each derivative subtracts the first response, because the weights sum to zero, and divides
    the weighted sum by ``h``. Finite callback values alone cannot guarantee a finite
    derivative; a derivative that is not finite raises ``ValueError``.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace)
    stencil = as_vector(relative_points, name="relative_points")
    coefficients = finite_difference_coefficients(stencil, 1)
    steps = _step_sizes(samples, step_size, use_relative_step_size, stencil, coefficients)
    coefficient_scale = float(np.max(np.abs(coefficients)))
    active = np.abs(coefficients) > 10.0 * abs(np.spacing(coefficient_scale))
    if not np.any(active & (stencil != 0.0)):
        raise ValueError("relative_points do not retain derivative-supporting coefficients")
    active_points = stencil[active]
    active_coefficients = coefficients[active]
    base_indices = np.flatnonzero(active_points == 0.0)
    has_base = base_indices.size > 0
    if has_base:
        base_index = int(base_indices[0])
        perturbation_mask = np.arange(active_points.size) != base_index
        perturbation_points = active_points[perturbation_mask]
        ordered_coefficients = np.concatenate(
            (active_coefficients[[base_index]], active_coefficients[perturbation_mask])
        )
    else:
        perturbation_points = active_points
        ordered_coefficients = active_coefficients
    _validate_perturbations(samples, steps, perturbation_points)
    _check_step_products(steps, 1, "step_size")
    blocks: list[FloatArray] = []
    for sample_index, sample in enumerate(samples):
        if has_base:
            blocks.append(sample[None, :])
        for dimension in range(samples.shape[1]):
            block = np.repeat(sample[None, :], perturbation_points.size, axis=0)
            block[:, dimension] += steps[sample_index, dimension] * perturbation_points
            blocks.append(block)
    evaluation_points = np.vstack(blocks) if blocks else np.empty((0, samples.shape[1]))
    blocks.clear()
    raw_outputs = (
        function(evaluation_points)
        if evaluation_adapter is None
        else evaluation_adapter(function, evaluation_points)
    )
    outputs = _function_outputs(raw_outputs, evaluation_points.shape[0])
    results: list[DerivativeResult] = []
    for function_values in outputs:
        values = _accumulate_gradient(
            function_values,
            has_base,
            ordered_coefficients,
            steps,
            annihilate_constant=True,
        )
        _require_finite_derivatives(values)
        results.append(
            DerivativeResult(
                values,
                evaluation_points if retain_evaluation_trace else np.empty((0, samples.shape[1])),
                function_values
                if retain_evaluation_trace
                else np.empty((0, function_values.shape[1])),
                stencil,
                steps,
            )
        )
    return results[0] if len(results) == 1 else tuple(results)


def hessian(
    function: BatchedFunction,
    design_sample: object,
    *,
    step_size: object = 1e-4,
    use_relative_step_size: bool = False,
    relative_points: object = (-1, 0, 1),
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    retain_evaluation_trace: bool = True,
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Calculate Hessians for batched outputs, with the sample axis first.

    A Hessian contains all second partial derivatives. A stencil specifies the offsets used to
    estimate them. Use second-derivative weights on the diagonal. Mixed derivatives use products
    of first-derivative weights along two different coordinates. Combining every selected offset
    on one axis with every selected offset on another forms a tensor-product stencil.

    Parameters
    ----------
    function : callable
        Function or callable object called once with all generated points, one point per
        row. Tuple outputs are differentiated independently.
    design_sample : array_like
        Base points with shape ``(n_samples, n_dimensions)``.
    step_size : array_like, default=1e-4
        Positive scalar or one positive value per dimension.
    use_relative_step_size : bool, default=False
        Scale each dimensional step by the absolute base value, retaining the supplied step
        as the minimum near zero.
    relative_points : array_like, default=(-1, 0, 1)
        Distinct integer stencil offsets supporting both first- and second-derivative
        coefficients.
    evaluation_adapter : callable, optional
        Supplied wrapper function called as ``adapter(function, evaluation_points)`` instead
        of invoking ``function`` directly.
    retain_evaluation_trace : bool, default=True
        Retain the evaluation trace: stencil points and their function values. False returns
        empty trace matrices while retaining derivatives, steps, and stencil metadata.

    Returns
    -------
    DerivativeResult or tuple of DerivativeResult
        Symmetric Hessians with shape ``(n_samples, n_outputs, n_dimensions,
        n_dimensions)``. ``gradient_values`` contains first derivatives from the same axial
        stencil.

    Raises
    ------
    TypeError
        If ``use_relative_step_size`` or ``retain_evaluation_trace`` is not Boolean.
    ValueError
        If an input is invalid or the run leaves the supported numeric domain: a step that
        collapses or rounds materially, a step ``h`` whose square is not a normal float64
        number, or a derivative that is not finite. The module docstring states the domain.

    Warns
    -----
    RuntimeWarning
        When the stencil weights are ill-conditioned; see
        :func:`finite_difference_coefficients`.

    Notes
    -----
    Mixed partials use the tensor product of non-base perturbation points. Tuple-valued
    functions produce independent result objects while sharing the same evaluation points. If
    offsets are unrepresentable or materially rounded, raise ``ValueError`` before evaluating
    the supplied function. Diagonal entries divide by ``h**2`` and mixed entries by
    ``h_i*h_j``.

    An offset is left out of the evaluation set only when both of its weights are numerically
    zero: each weight is at most ten floating-point spacings of the largest weight of the same
    derivative order. The comparison uses each order's own largest weight, so equivalent
    stencils such as ``(-1, 0, 1)`` with step ``h`` and ``(-s, 0, s)`` with step ``h/s``
    evaluate the same points. The weights of derivative order ``m`` solve moment equations:
    for every degree ``k`` below the stencil size, the weighted sum of ``offset**k`` equals
    the m-th derivative of ``x**k`` at zero, which is ``m!`` for ``k = m`` and zero
    otherwise. This property is polynomial exactness. A small weight at a far offset can
    still matter, because a moment multiplies it by ``offset**k``. If leaving out the small
    weights changes a moment by more than rounding error, every offset is evaluated with the
    solved weights instead. The stencil then keeps its full polynomial exactness.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace)
    stencil = as_vector(relative_points, name="relative_points")
    first_all = finite_difference_coefficients(stencil, 1)
    second_all = finite_difference_coefficients(stencil, 2)
    steps = _step_sizes(samples, step_size, use_relative_step_size, stencil, first_all)
    # Omit an offset from the evaluation set only when both of its weights are rounding noise.
    # Each weight vector is compared with its own largest weight, as in gradient().
    first_scale = float(np.max(np.abs(first_all)))
    second_scale = float(np.max(np.abs(second_all)))
    keep = (np.abs(first_all) > 10.0 * np.spacing(first_scale)) | (
        np.abs(second_all) > 10.0 * np.spacing(second_scale)
    )
    # A small weight at a far offset can still carry a moment equation, because the moment
    # multiplies it by offset**k. Keep the full solved stencil when omission breaks a moment.
    if not (
        _omission_keeps_moments(stencil, first_all, keep)
        and _omission_keeps_moments(stencil, second_all, keep)
    ):
        keep = np.ones(stencil.size, dtype=np.bool_)
    active_points = stencil[keep]
    first = first_all[keep]
    second = second_all[keep]
    base_indices = np.flatnonzero(active_points == 0.0)
    has_base = base_indices.size > 0
    if has_base:
        base_index = int(base_indices[0])
        perturbation_mask = np.arange(active_points.size) != base_index
        perturbation_points = active_points[perturbation_mask]
        first = np.concatenate((first[[base_index]], first[perturbation_mask]))
        second = np.concatenate((second[[base_index]], second[perturbation_mask]))
    else:
        perturbation_points = active_points
    dimension = samples.shape[1]
    perturbations = int(perturbation_points.size)
    total = samples.shape[0] * (
        int(has_base)
        + dimension * perturbations
        + dimension * (dimension - 1) // 2 * perturbations**2
    )
    _validate_perturbations(samples, steps, perturbation_points)
    _check_step_products(steps, 2, "step_size")
    evaluation: list[FloatArray] = []
    for sample_index, sample in enumerate(samples):
        if has_base:
            evaluation.append(sample.copy())
        for first_dimension in range(samples.shape[1]):
            for relative in perturbation_points:
                point = sample.copy()
                point[first_dimension] += steps[sample_index, first_dimension] * relative
                evaluation.append(point)
        for first_dimension in range(samples.shape[1]):
            for second_dimension in range(first_dimension + 1, samples.shape[1]):
                for first_relative in perturbation_points:
                    for second_relative in perturbation_points:
                        point = sample.copy()
                        point[first_dimension] += (
                            steps[sample_index, first_dimension] * first_relative
                        )
                        point[second_dimension] += (
                            steps[sample_index, second_dimension] * second_relative
                        )
                        evaluation.append(point)
    evaluation_points = (
        np.asarray(evaluation, dtype=np.float64).reshape(total, dimension)
        if evaluation
        else np.empty((total, dimension), dtype=np.float64)
    )
    evaluation.clear()
    raw_outputs = (
        function(evaluation_points)
        if evaluation_adapter is None
        else evaluation_adapter(function, evaluation_points)
    )
    outputs = _function_outputs(raw_outputs, evaluation_points.shape[0])
    results: list[DerivativeResult] = []
    for function_values in outputs:
        n_output = function_values.shape[1]
        values = np.zeros(
            (samples.shape[0], n_output, samples.shape[1], samples.shape[1]),
            dtype=np.float64,
        )
        gradient_values = np.empty(
            (samples.shape[0], n_output, samples.shape[1]),
            dtype=np.float64,
        )
        cursor = 0
        for sample_index in range(samples.shape[0]):
            base_value: FloatArray | None = None
            if has_base:
                base_value = function_values[cursor]
                cursor += 1
            diagonal_values: list[FloatArray] = []
            for first_dimension in range(samples.shape[1]):
                perturbation_values = function_values[cursor : cursor + perturbation_points.size]
                cursor += perturbation_points.size
                diagonal_values.append(perturbation_values)
                subset = (
                    np.vstack((base_value, perturbation_values))
                    if base_value is not None
                    else perturbation_values
                )
                axial_step = float(steps[sample_index, first_dimension])
                derivative = _weighted_derivative(subset, second, axial_step * axial_step)
                values[sample_index, :, first_dimension, first_dimension] = derivative
                gradient_values[sample_index, :, first_dimension] = _weighted_derivative(
                    subset, first, axial_step
                )
            for first_dimension in range(samples.shape[1]):
                for second_dimension in range(first_dimension + 1, samples.shape[1]):
                    count = perturbation_points.size**2
                    mixed_nonbase = function_values[cursor : cursor + count].reshape(
                        perturbation_points.size, perturbation_points.size, n_output
                    )
                    cursor += count
                    if base_value is not None:
                        subset = np.empty((first.size, first.size, n_output), dtype=np.float64)
                        subset[0, 0] = base_value
                        subset[0, 1:] = diagonal_values[second_dimension]
                        subset[1:, 0] = diagonal_values[first_dimension]
                        subset[1:, 1:] = mixed_nonbase
                    else:
                        subset = mixed_nonbase
                    derivative = _weighted_derivative(
                        subset.reshape(first.size * first.size, n_output),
                        np.multiply.outer(first, first).reshape(-1),
                        float(steps[sample_index, first_dimension])
                        * float(steps[sample_index, second_dimension]),
                    )
                    values[sample_index, :, first_dimension, second_dimension] = derivative
                    values[sample_index, :, second_dimension, first_dimension] = derivative
        _require_finite_derivatives(values)
        _require_finite_derivatives(gradient_values)
        results.append(
            DerivativeResult(
                values,
                evaluation_points if retain_evaluation_trace else np.empty((0, dimension)),
                function_values if retain_evaluation_trace else np.empty((0, n_output)),
                stencil,
                steps,
                gradient_values,
            )
        )
    return results[0] if len(results) == 1 else tuple(results)


def gradient_from_function_values(
    function_values: object,
    is_base_point_included: bool,
    active_coefficients: object,
    step_sizes: object,
) -> FloatArray:
    """Calculate gradients from supplied finite-difference evaluation blocks.

    Apply the supplied stencil weights and step sizes without evaluating the original supplied
    function again.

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
        If an input is invalid or the run leaves the supported numeric domain: a step that is
        not a normal float64 number, or a derivative that is not finite. The module docstring
        states the domain.

    Notes
    -----
    Blocks must use the same ordering returned in :class:`DerivativeResult`: optional base point
    first, followed by perturbations grouped by dimension. Retain the literal
    contribution of every supplied weight, including a small nonzero sum. Extended-precision
    products reduce cancellation error. Divide each weighted sum by its step.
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
    _check_step_products(steps, 1, "step_sizes")
    result = _accumulate_gradient(
        values, is_base_point_included, coefficients, steps, annihilate_constant=False
    )
    _require_finite_derivatives(result)
    return result


def _accumulate_gradient(
    values: FloatArray,
    is_base_point_included: bool,
    coefficients: FloatArray,
    steps: FloatArray,
    *,
    annihilate_constant: bool,
) -> FloatArray:
    """Apply validated gradient blocks with the selected constant-offset policy.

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
    annihilate_constant : bool
        Select generated derivative-weight centering or literal supplied-weight accumulation.

    Returns
    -------
    numpy.ndarray
        Derivatives with shape ``(n_samples, n_outputs, n_dimensions)``. An entry is not
        finite when its difference quotient leaves the float64 range; the caller reports it.

    Notes
    -----
    Generated derivative coefficients remove constants within their rounding error.
    Supplied general coefficients retain their literal nonzero constant contribution.
    Each block starts with its optional base response and then one axis's perturbations.
    Return an array with sample, output, and derivative-direction axes.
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
                float(steps[sample_index, dimension]),
                annihilate_constant=annihilate_constant,
            )
    return result


def _weighted_derivative(
    values: FloatArray,
    coefficients: FloatArray,
    divisor: float,
    *,
    annihilate_constant: bool = True,
) -> FloatArray:
    """Divide the weighted response sum of one stencil by its step product.

    Parameters
    ----------
    values : numpy.ndarray
        Finite response matrix with one row per coefficient and one column per output.
    coefficients : numpy.ndarray
        Finite one-dimensional stencil weights.
    divisor : float
        Step product: ``h`` for a first derivative, ``h_i*h_j`` for a second derivative, or
        ``h**k`` for a k-th signal derivative. The caller has checked that it is a normal
        float64 number.
    annihilate_constant : bool, default=True
        Subtract the first response when the weights sum to zero within rounding error.
        False keeps the literal contribution of supplied general weights.

    Returns
    -------
    numpy.ndarray
        One derivative per output. An entry is infinite or NaN when the weighted sum or the
        division leaves the float64 range. The public caller reports that entry.

    Notes
    -----
    Derivative weights give zero for a constant response, so their sum is zero. Subtracting
    the first response then keeps the derivative's mathematical value. It removes a large
    constant offset before the weighted sum, which reduces cancellation error. The weights
    count as zero-sum when their sum is within 32 machine epsilons of their absolute sum.
    Machine epsilon, about 2.2e-16, is the relative spacing of float64 numbers.

    Supplied general weights can have a small nonzero sum that contributes to the result.
    That path keeps the literal sum. ``math.sumprod`` calculates it with extended-precision
    products, which reduces cancellation error.
    """
    # Out-of-range sums give infinity or NaN; the public caller raises ValueError for them.
    with np.errstate(over="ignore", invalid="ignore"):
        if not annihilate_constant:
            weights = coefficients.tolist()
            sums = [math.sumprod(weights, column.tolist()) for column in values.T]
            return np.asarray(sums, dtype=np.float64) / divisor
        weight_sum = abs(float(np.sum(coefficients)))
        if weight_sum <= 32.0 * np.finfo(np.float64).eps * float(np.sum(np.abs(coefficients))):
            values = values - values[0]
        return np.asarray((coefficients @ values) / divisor, dtype=np.float64)


def _omission_keeps_moments(points: FloatArray, weights: FloatArray, keep: BoolArray) -> bool:
    """Check that leaving out the unkept stencil weights preserves every moment equation.

    A moment of degree ``k`` is ``sum_j weights[j] * points[j]**k``. The solved weights give
    each moment of degree ``0`` to ``n - 1`` its exact value, where ``n`` is the stencil size.
    This property is polynomial exactness.

    Parameters
    ----------
    points : numpy.ndarray
        Integer-valued stencil offsets with shape ``(n,)``.
    weights : numpy.ndarray
        Solved derivative weights for ``points``, with shape ``(n,)``.
    keep : numpy.ndarray of bool
        True for each offset that stays in the evaluation set.

    Returns
    -------
    bool
        True when, for each degree ``k < n``, the left-out terms change the moment by at most
        ``10 * n * eps`` times the absolute term sum ``sum_j |weights[j]| * |points[j]|**k``.
        Here ``eps`` is the float64 machine epsilon, about 2.2e-16.

    Notes
    -----
    Leaving out weight ``j`` changes moment ``k`` by exactly ``weights[j] * points[j]**k``.
    A left-out weight is at most ten floating-point spacings of the largest weight, and one
    spacing is at most ``eps`` times the value. The degree-zero change is therefore always
    within the allowance. A higher degree fails the check only when ``|points[j]|**k``
    enlarges a small weight to the size of the other terms. Polynomial exactness then needs
    that weight.
    """
    powers = np.vstack([points**degree for degree in range(points.size)])
    change = np.abs(powers[:, ~keep] @ weights[~keep])
    term_sum = np.abs(powers) @ np.abs(weights)
    return bool(np.all(change <= 10.0 * points.size * np.finfo(np.float64).eps * term_sum))


def _check_step_products(steps: FloatArray, order: int, name: str) -> None:
    """Reject steps whose product ``h**order`` is not a normal float64 number.

    Parameters
    ----------
    steps : numpy.ndarray
        Positive finite absolute steps with shape ``(n_samples, n_dimensions)``.
    order : int
        Derivative order: 1 for gradients and 2 for Hessians.
    name : str
        Public parameter that sets the steps, used in the error message.

    Raises
    ------
    ValueError
        If ``h**order`` is zero, subnormal, or infinite for a step. The message names the
        parameter, the step, its sample, and its dimension.

    Notes
    -----
    The plain formulas divide a weighted response sum by this product. A subnormal number is
    smaller than about 2.2e-308 and has fewer significant bits, so a subnormal divisor loses
    precision. An infinite divisor hides the derivative. A mixed Hessian divisor ``h_i*h_j``
    lies between the squares of its two steps, so the check of ``h**2`` covers it.
    """
    with np.errstate(over="ignore", under="ignore"):
        products = steps**order
    outside = np.argwhere(~((products >= np.finfo(np.float64).tiny) & (products < np.inf)))
    if outside.size:
        sample, dimension = (int(index) for index in outside[0])
        raise ValueError(
            f"{name} gives step h={steps[sample, dimension]:.3g} for sample {sample}, "
            f"dimension {dimension}; h**{order} is not a normal float64 number, outside the "
            "supported domain"
        )


def _require_finite_derivatives(values: FloatArray) -> None:
    """Raise ValueError that names the first derivative entry that is not finite.

    Parameters
    ----------
    values : numpy.ndarray
        Derivatives with the axes (sample, output, dimension) for first derivatives, or
        (sample, output, dimension, dimension) for second derivatives.

    Raises
    ------
    ValueError
        If an entry is NaN or infinite. The message names its sample, output, and dimensions.

    Notes
    -----
    Finite responses can still give such an entry. A weighted sum, or its division by the
    step product, can leave the float64 range.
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
    step_size: object | None,
    use_relative: bool,
    relative: FloatArray,
    coefficients: FloatArray,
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
        Positive scalar or dimension-sized steps; None infers the epsilon exponent from the
        stencil's leading truncation-error degree.
    use_relative : bool
        Scale each step by the coordinate magnitude, retaining its base value as the minimum
        near zero.
    relative, coefficients : numpy.ndarray
        Stencil offsets and first-derivative coefficients used for inference.

    Returns
    -------
    numpy.ndarray
        Positive finite matrix with the same shape as ``samples``.

    Raises
    ------
    ValueError
        If explicit step shape/values are invalid or relative scaling overflows.

    Notes
    -----
    For inferred steps, inspect the moment at the stencil size and increase its degree if it
    cancels numerically. A moment sums each coefficient times its offset raised to that degree.
    If the first uncancelled moment has degree ``m``, smooth first-derivative approximation error
    scales as ``h**(m-1)``. Response rounding error grows roughly as ``epsilon/h``, where
    ``epsilon`` is float64 machine precision. Balancing these terms gives ``h`` proportional to
    ``epsilon**(1/m)``. The centered stencil ``(-1, 0, 1)`` gives a cube-root scale; the forward
    stencil ``(0, 1)`` gives a square-root scale. This heuristic omits unknown derivative
    magnitudes, response scale, and function noise. It does not replace representability checks.
    """
    if step_size is None:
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
    if use_relative:
        with np.errstate(over="ignore", invalid="ignore"):
            steps = np.maximum(np.abs(samples * base), base)
        if np.any(~np.isfinite(steps)):
            raise ValueError("step_size produces nonfinite relative perturbations")
        return steps
    return np.repeat(base[None, :], samples.shape[0], axis=0)


def _function_outputs(value: object, n_sample: int) -> tuple[FloatArray, ...]:
    """Convert each supplied function output group to a finite matrix with one row per point.

    Parameters
    ----------
    value : array_like or tuple of array_like
        A vector or response matrix with one sample per row, or independently differentiated
        output groups. Empty groups declare their width using two-dimensional arrays.
    n_sample : int
        Required supplied function row count.

    Returns
    -------
    tuple of numpy.ndarray
        At least one finite real matrix, each with the requested row count.

    Raises
    ------
    ValueError
        If the tuple is empty or an output group is nonreal, NaN, infinite, incorrectly
        shaped, or has a mismatched row count.
    """
    values = value if isinstance(value, tuple) else (value,)
    if len(values) == 0:
        raise ValueError("function output tuple must contain at least one channel")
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
    """Validate derivative options even when the sample batch or output channels are empty.

    Parameters
    ----------
    use_relative, retain_trace : bool
        Step-scaling and retained-trace switches.

    Raises
    ------
    TypeError
        If a switch has the wrong type.
    """

    if not isinstance(use_relative, bool):
        raise TypeError("use_relative_step_size must be bool")
    if not isinstance(retain_trace, bool):
        raise TypeError("retain_evaluation_trace must be bool")


def _validate_perturbations(
    samples: FloatArray, steps: FloatArray, relative_points: FloatArray
) -> None:
    """Reject perturbations that collapse, overflow, or round materially when added to a point.

    Parameters
    ----------
    samples, steps : numpy.ndarray
        Base coordinates and positive absolute steps with matching shapes and one sample per
        row.
    relative_points : numpy.ndarray
        Non-base stencil offsets used in evaluation.

    Raises
    ------
    ValueError
        If any offset overflows, collapses, or has more than ``1e-4`` relative
        representation error. This threshold limits material step error. It does not
        guarantee derivative accuracy.

    Notes
    -----
    Checking one axis and offset at a time uses only temporary vectors with one entry per
    sample. Mixed probes add the same independently checked offsets along individual
    coordinates.
    """

    for dimension in range(samples.shape[1]):
        for relative in relative_points:
            with np.errstate(over="ignore", invalid="ignore"):
                requested = steps[:, dimension] * relative
                probe = samples[:, dimension] + requested
                realized = probe - samples[:, dimension]
            if (
                np.any(~np.isfinite(probe))
                or np.any(~np.isfinite(requested))
                or np.any(
                    (requested != 0.0)
                    & ((realized == 0.0) | (np.abs(realized / requested - 1.0) > 1e-4))
                )
            ):
                raise ValueError(
                    "step_size is not representable at the base coordinate; "
                    "use a larger step, relative scaling, or nondimensional coordinates"
                )
