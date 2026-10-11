"""Differentiate sampled signals and batched functions with finite differences.

Return derivatives and, when requested, the evaluations used to calculate them. A stencil is the
set of offsets where the function is evaluated. Its weights reproduce polynomial derivatives.
Step selection balances truncation error with floating-point error. Validate perturbations and
resource estimates before evaluating the supplied function.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from designopt.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_samples,
    as_vector,
)
from designopt.core.resources import ResourceBudgetPolicy

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]


@dataclass(frozen=True, slots=True, kw_only=True)
class DerivativePolicy:
    """Store positive relative finite-difference steps for point-based numerical algorithms.

    Scale each step by ``max(1, abs(coordinate))`` so perturbations remain meaningful near zero
    and at large coordinates.

    Parameters
    ----------
    gradient_relative_step, jacobian_relative_step : float, optional
        Positive finite relative steps, defaulting to ``sqrt(float64 epsilon)``. Point
        differentiation multiplies each by ``max(1, abs(coordinate))``.
    hessian_relative_step : float, optional
        Positive finite relative step, defaulting to ``cbrt(float64 epsilon)``.

    Notes
    -----
    This policy carries point-algorithm controls through iterations and final verification.
    Batched :func:`gradient` and :func:`hessian` retain their separate absolute steps and rules
    for arbitrary evaluation offsets, called stencils.

    Raises
    ------
    ValueError
        If a step is Boolean, nonreal, NaN, infinite, nonpositive, or nonscalar.
    """

    gradient_relative_step: float = float(np.sqrt(np.finfo(np.float64).eps))
    jacobian_relative_step: float = float(np.sqrt(np.finfo(np.float64).eps))
    hessian_relative_step: float = float(np.cbrt(np.finfo(np.float64).eps))

    def __post_init__(self) -> None:
        """Validate all three relative steps before calling a supplied numerical function."""

        for name in ("gradient_relative_step", "jacobian_relative_step", "hessian_relative_step"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a positive finite real scalar")
            array = as_float_array(value, name=name, ndim=0)
            if not np.isfinite(array) or array <= 0.0:
                raise ValueError(f"{name} must be a positive finite real scalar")
            object.__setattr__(self, name, float(array))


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
    """Calculate derivative weights for integer-valued evaluation offsets, called a
    finite-difference stencil.

    Solve polynomial moment equations so the weights reproduce derivatives up to the stencil's
    polynomial degree.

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
    RuntimeWarning
        Emitted when the stencil Vandermonde matrix (powers of the evaluation offsets) has a
        reciprocal condition number below ``conditioning_threshold``.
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
    OverflowError
        If the derivative cannot be represented as a finite floating-point value.

    Notes
    -----
    Limit spacing error by both coordinate rounding and interval magnitude. A large coordinate
    origin must not admit a materially irregular grid. Zero-sum derivative weights remove a
    constant response before accumulation. This prevents a large response offset from
    overflowing terms that should cancel.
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
        result[index] = _weighted_derivative(
            signal[sample_indices, None], coefficients, (step,) * derivative_order
        )[0]
    return result


def gradient(
    function: BatchedFunction,
    design_sample: object,
    *,
    step_size: object | None = None,
    use_relative_step_size: bool = False,
    relative_points: object = (-1, 0, 1),
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    retain_evaluation_trace: bool = True,
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Calculate gradients for batched scalar or vector outputs, with the sample axis first.

    Evaluate points displaced along one coordinate at a time, then weight the results to
    approximate each partial derivative. Validate step representability and known resource use
    before supplied function evaluation.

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
    resource_policy : ResourceBudgetPolicy, optional
        Bounds stencil rows and known array allocations before evaluation.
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
    OverflowError
        If a derivative is unrepresentable or a known allocation exceeds the resource policy.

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
    Remove constant response offsets for zero-sum weights, then accumulate scaled values.
    Restore the response scale after division by the steps. Finite callback values alone
    cannot guarantee representable derivatives; unrepresentable results raise ``OverflowError``.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace, resource_policy)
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
    policy = resource_policy or ResourceBudgetPolicy()
    evaluation_count = int(samples.shape[0]) * (
        int(has_base) + int(samples.shape[1]) * int(perturbation_points.size)
    )
    policy.require_at_most(evaluation_count, "maximum_evaluations", "gradient stencil rows")
    policy.estimate_allocation(
        evaluation_count, int(samples.shape[1]), copies=3, operation="gradient stencil arrays"
    )
    _validate_perturbations(samples, steps, perturbation_points)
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
    _plan_derivative_results(
        policy,
        samples,
        outputs,
        stencil,
        int(active_points.size),
        retain_evaluation_trace=retain_evaluation_trace,
        hessian_result=False,
    )
    results: list[DerivativeResult] = []
    for function_values in outputs:
        values = _accumulate_gradient(
            function_values,
            has_base,
            ordered_coefficients,
            steps,
            annihilate_constant=True,
        )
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
    resource_policy: ResourceBudgetPolicy | None = None,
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
    resource_policy : ResourceBudgetPolicy, optional
        Bounds stencil rows and known array-allocation estimates before supplied functions.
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
    OverflowError
        If a derivative is unrepresentable or a known allocation exceeds the resource policy.

    Notes
    -----
    Mixed partials use the tensor product of non-base perturbation points. Tuple-valued
    functions produce independent result objects while sharing the same evaluation points. If
    offsets are unrepresentable or materially rounded, raise ``ValueError`` before evaluating
    the supplied function. Resource estimates include simultaneously retained tuple output
    groups, derivative snapshots, and temporary stencil arrays allocated here. Exclude supplied
    function workspace and hidden NumPy implementation workspace.
    """

    samples = as_samples(design_sample)
    _validate_controls(use_relative_step_size, retain_evaluation_trace, resource_policy)
    stencil = as_vector(relative_points, name="relative_points")
    first_all = finite_difference_coefficients(stencil, 1)
    second_all = finite_difference_coefficients(stencil, 2)
    steps = _step_sizes(samples, step_size, use_relative_step_size, stencil, first_all)
    first_scale = max(float(np.max(np.abs(first_all))), 1.0)
    second_scale = max(float(np.max(np.abs(second_all))), 1.0)
    inactive = (np.abs(first_all) <= 10.0 * np.spacing(first_scale)) & (
        np.abs(second_all) <= 10.0 * np.spacing(second_scale)
    )
    active_points = stencil[~inactive]
    first = first_all[~inactive]
    second = second_all[~inactive]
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
    policy = resource_policy or ResourceBudgetPolicy()
    dimension = samples.shape[1]
    perturbations = int(perturbation_points.size)
    total = samples.shape[0] * (
        int(has_base)
        + dimension * perturbations
        + dimension * (dimension - 1) // 2 * perturbations**2
    )
    policy.require_at_most(total, "maximum_evaluations", "Hessian stencil")
    policy.estimate_allocation(total, dimension, copies=3, operation="Hessian stencil")
    _validate_perturbations(samples, steps, perturbation_points)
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
    _plan_derivative_results(
        policy,
        samples,
        outputs,
        stencil,
        int(active_points.size),
        retain_evaluation_trace=retain_evaluation_trace,
        hessian_result=True,
    )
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
                derivative = _weighted_derivative(subset, second, (axial_step, axial_step))
                values[sample_index, :, first_dimension, first_dimension] = derivative
                gradient_values[sample_index, :, first_dimension] = _weighted_derivative(
                    subset, first, (axial_step,)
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
                        (
                            float(steps[sample_index, first_dimension]),
                            float(steps[sample_index, second_dimension]),
                        ),
                    )
                    values[sample_index, :, first_dimension, second_dimension] = derivative
                    values[sample_index, :, second_dimension, first_dimension] = derivative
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
    OverflowError
        If the weighted derivative cannot be represented as a finite value.

    Notes
    -----
    Blocks must use the same ordering returned in :class:`DerivativeResult`: optional base point
    first, followed by perturbations grouped by dimension.
    Retain the literal contribution of every supplied weight, including a small nonzero sum.
    Extended-precision products reduce cancellation error. If an intermediate weighted sum
    overflows or underflows, exact binary fractions preserve it until division by the steps.
    A final range check rejects unrepresentable derivatives.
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
    return _accumulate_gradient(
        values, is_base_point_included, coefficients, steps, annihilate_constant=False
    )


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
        Derivatives with shape ``(n_samples, n_outputs, n_dimensions)``.

    Raises
    ------
    OverflowError
        If a weighted derivative lies outside finite floating-point range.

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
                (float(steps[sample_index, dimension]),),
                annihilate_constant=annihilate_constant,
            )
    return result


def _weighted_derivative(
    values: FloatArray,
    coefficients: FloatArray,
    steps: tuple[float, ...],
    *,
    annihilate_constant: bool = True,
) -> FloatArray:
    """Accumulate stencil responses without overflowing cancellable terms.

    Parameters
    ----------
    values : numpy.ndarray
        Finite response matrix with one row per coefficient and one column per output.
    coefficients : numpy.ndarray
        Finite one-dimensional stencil weights.
    steps : tuple of float
        Positive finite step divisors. Repeat one step for a higher derivative order.
    annihilate_constant : bool, default=True
        Remove a constant offset when generated derivative weights sum to rounding error.
        False preserves the literal contribution of supplied general weights.

    Returns
    -------
    numpy.ndarray
        One finite weighted derivative per output.

    Raises
    ------
    OverflowError
        If the resulting derivative lies outside finite floating-point range.

    Notes
    -----
    If ``annihilate_constant`` is True and the weight sum is zero within 32 machine epsilons
    times its absolute sum, subtract the first response. Then scale responses and weights to
    magnitudes at most one. Derivative
    weights annihilate constants, so this subtraction preserves their mathematical meaning.
    Nonzero-sum weights and supplied general weights keep their constant contribution.
    If subtraction itself overflows, scale the original responses before subtracting instead.

    Split each scale into a fraction and a power of two, called a binary exponent. Combine
    those exponents with the step divisors before restoring scale. This prevents an
    intermediate product or squared step from overflowing when the derivative is finite.
    """
    if not annihilate_constant:
        return _literal_weighted_derivative(values, coefficients, steps)
    coefficient_scale = float(np.max(np.abs(coefficients)))
    if coefficient_scale == 0.0:
        return np.zeros(values.shape[1], dtype=np.float64)
    normalized_coefficients = coefficients / coefficient_scale
    weight_sum = float(np.sum(normalized_coefficients))
    rounding = 32.0 * np.finfo(np.float64).eps * float(np.sum(np.abs(normalized_coefficients)))
    zero_sum = abs(weight_sum) <= rounding
    with np.errstate(over="ignore", invalid="ignore"):
        normalized_values = values - values[0] if zero_sum else values.copy()
    if not np.all(np.isfinite(normalized_values)):
        response_scale = np.max(np.abs(values), axis=0)
        response_scale[response_scale == 0.0] = 1.0
        np.divide(values, response_scale, out=normalized_values)
        normalized_values -= normalized_values[0].copy()
    else:
        response_scale = np.max(np.abs(normalized_values), axis=0)
        response_scale[response_scale == 0.0] = 1.0
        np.divide(normalized_values, response_scale, out=normalized_values)
    combined = normalized_coefficients @ normalized_values
    fraction, exponent = np.frexp(combined)
    response_fraction, response_exponent = np.frexp(response_scale)
    coefficient_fraction, coefficient_exponent = math.frexp(coefficient_scale)
    fraction *= response_fraction * coefficient_fraction
    exponent += response_exponent + coefficient_exponent
    for step in steps:
        step_fraction, step_exponent = math.frexp(step)
        fraction /= step_fraction
        exponent -= step_exponent
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = np.ldexp(fraction, exponent)
    if np.any(~np.isfinite(result)):
        raise OverflowError(
            "derivative is not representable; reduce response scale or select a larger step_size"
        )
    return np.asarray(result, dtype=np.float64)


def _literal_weighted_derivative(
    values: FloatArray, coefficients: FloatArray, steps: tuple[float, ...]
) -> FloatArray:
    """Preserve supplied weighted sums across cancellation and extreme binary scales.

    Parameters
    ----------
    values : numpy.ndarray
        Finite response matrix with one row per coefficient and one column per output.
    coefficients : numpy.ndarray
        Supplied finite weights whose literal contributions must be preserved.
    steps : tuple of float
        Positive finite divisors applied to each weighted sum.

    Returns
    -------
    numpy.ndarray
        Finite weighted sums divided by the step product, one value per output.

    Raises
    ------
    OverflowError
        If the final weighted derivative is unrepresentable.

    Notes
    -----
    Calculate one sum per output with extended-precision products. A common coefficient
    scale could underflow a small but contributing weight, so do not use that scale here.
    If a sum is nonfinite or subnormal, accumulate exact binary fractions instead. A
    subnormal number has reduced precision near zero. Divide exact fallback sums by the
    steps before conversion to a finite floating-point result.
    """
    weights = coefficients.tolist()
    result = np.empty(values.shape[1], dtype=np.float64)
    for column in range(values.shape[1]):
        responses = values[:, column].tolist()
        combined = math.sumprod(weights, responses)
        if not math.isfinite(combined) or abs(combined) < np.finfo(np.float64).tiny:
            exact = sum(
                (
                    Fraction(weight) * Fraction(response)
                    for weight, response in zip(weights, responses, strict=True)
                ),
                Fraction(0),
            )
            for step in steps:
                exact /= Fraction(step)
            try:
                derivative = float(exact)
            except OverflowError:
                derivative = math.inf
        else:
            fraction, exponent = math.frexp(combined)
            for step in steps:
                step_fraction, step_exponent = math.frexp(step)
                fraction /= step_fraction
                exponent -= step_exponent
            try:
                derivative = math.ldexp(fraction, exponent)
            except OverflowError:
                derivative = math.inf
        if not math.isfinite(derivative):
            raise OverflowError(
                "derivative is not representable; reduce response scale or select a larger "
                "step_size"
            )
        result[column] = derivative
    return result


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
    """Convert independent supplied function output channels to finite matrices with one sample per
    row.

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


def _validate_controls(
    use_relative: bool,
    retain_trace: bool,
    policy: ResourceBudgetPolicy | None,
) -> None:
    """Validate derivative options even when the sample batch or output channels are empty.

    Parameters
    ----------
    use_relative, retain_trace : bool
        Step-scaling and retained-trace switches.
    policy : ResourceBudgetPolicy or None
        Explicit maximum known work and array-allocation estimates.

    Raises
    ------
    TypeError
        If a switch or supplied resource policy has the wrong type.
    """

    if not isinstance(use_relative, bool):
        raise TypeError("use_relative_step_size must be bool")
    if not isinstance(retain_trace, bool):
        raise TypeError("retain_evaluation_trace must be bool")
    if policy is not None and not isinstance(policy, ResourceBudgetPolicy):
        raise TypeError("resource_policy must be ResourceBudgetPolicy or None")


def _validate_perturbations(
    samples: FloatArray, steps: FloatArray, relative_points: FloatArray
) -> None:
    """Reject perturbations that collapse, overflow, or change materially during floating-point
    addition.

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


def _plan_derivative_results(
    policy: ResourceBudgetPolicy,
    samples: FloatArray,
    outputs: tuple[FloatArray, ...],
    stencil: FloatArray,
    active_count: int,
    *,
    retain_evaluation_trace: bool,
    hessian_result: bool,
) -> None:
    """Check known response-dependent allocations against the resource policy before assembling
    derivatives.

    Parameters
    ----------
    policy : ResourceBudgetPolicy
        Memory estimate limit used by the complete operation.
    samples : numpy.ndarray
        Base points, determining sample and dimension axes.
    outputs : tuple of numpy.ndarray
        Validated output groups returned by the supplied function, determining response
        widths and rows.
    stencil : numpy.ndarray
        Retained offset metadata.
    active_count : int
        Number of active coefficients, including an active base coefficient.
    retain_evaluation_trace : bool
        Whether each result snapshots evaluation points and response rows.
    hessian_result : bool
        Include Hessian and associated gradient tensors when true.

    Raises
    ------
    OverflowError
        If a conservative estimate for arrays held in memory at the same time exceeds the
        policy.

    Notes
    -----
    Include storage for converting response arrays even when NumPy can reuse a supplied function
    array. Include two derivative-tensor copies during snapshot creation, retained metadata per
    tuple output group, and the largest active-stencil temporary array. Exclude supplied
    function work and hidden implementation workspace.
    """

    n_sample, dimension = map(int, samples.shape)
    rows = int(outputs[0].shape[0])
    widths = [int(output.shape[1]) for output in outputs]
    n_channel = len(widths)
    gradient_elements = n_sample * dimension * sum(widths)
    derivative_elements = gradient_elements * (dimension + 1 if hessian_result else 1)
    metadata_elements = (n_channel + 1) * (n_sample * dimension + int(stencil.size))
    coordinate_elements = rows * dimension
    response_elements = rows * sum(widths)
    if retain_evaluation_trace:
        coordinate_elements *= n_channel + 1
        response_elements *= 2
    scratch_width = max(widths, default=0)
    scratch_elements = scratch_width * (
        3 * active_count**2 + 2 * active_count + 10 if hessian_result else 3 * active_count + 10
    )
    scratch_elements += 3 * (active_count**2 if hessian_result else active_count)
    estimate = 8 * (
        2 * derivative_elements
        + metadata_elements
        + coordinate_elements
        + response_elements
        + scratch_elements
    )
    policy.require_at_most(
        estimate, "maximum_memory_estimate_bytes", "derivative results and retained arrays"
    )
