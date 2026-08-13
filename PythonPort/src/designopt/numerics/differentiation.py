"""Finite-difference differentiation for signals and batched functions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designopt.core._arrays import FloatArray, as_samples, as_vector

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]


@dataclass(frozen=True, slots=True)
class DerivativeResult:
    """A derivative tensor and the evaluations used to compute it."""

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
    """Solve the Vandermonde system for an arbitrary integer stencil."""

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
    """Differentiate a uniformly sampled one-dimensional signal."""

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
    step_array = np.asarray(signal_step, dtype=np.float64)
    if step_array.ndim == 0 or step_array.size == 1:
        step = float(step_array.reshape(-1)[0])
    else:
        coordinates = step_array.reshape(-1)
        if coordinates.size != signal.size or not np.all(np.isfinite(coordinates)):
            raise ValueError("coordinate vector must have one finite value per signal sample")
        differences = np.diff(coordinates)
        tolerance = 10.0 * np.spacing(max(float(np.max(np.abs(coordinates))), 1.0))
        if np.any(differences <= 0.0) or np.any(np.abs(differences - differences[0]) > tolerance):
            raise ValueError("coordinate vector must be strictly increasing and equally spaced")
        step = float(differences[0])
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("signal_step must be positive and finite")
    result = np.empty_like(signal)
    half = n_point // 2
    for index in range(signal.size):
        start = min(max(index - half, 0), signal.size - n_point)
        sample_indices = np.arange(start, start + n_point)
        relative = sample_indices - index
        coefficients = finite_difference_coefficients(relative, derivative_order)
        result[index] = signal[sample_indices] @ coefficients / step**derivative_order
    return result


def gradient(
    function: BatchedFunction,
    design_sample: object,
    *,
    step_size: object | None = None,
    use_relative_step_size: bool = False,
    relative_points: object = (-1, 0, 1),
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Compute sample-first gradients for a batched scalar/vector function.

    Returned values have shape ``(n_samples, n_outputs, n_dimensions)``.
    Tuple-valued functions return a tuple of independent results.
    """

    samples = as_samples(design_sample)
    stencil = as_vector(relative_points, name="relative_points")
    coefficients = finite_difference_coefficients(stencil, 1)
    steps = _step_sizes(samples, step_size, use_relative_step_size, stencil, coefficients)
    active = np.abs(coefficients) > 10.0 * np.spacing(max(float(np.max(np.abs(coefficients))), 1.0))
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
    blocks: list[FloatArray] = []
    for sample_index, sample in enumerate(samples):
        if has_base:
            blocks.append(sample[None, :])
        for dimension in range(samples.shape[1]):
            block = np.repeat(sample[None, :], perturbation_points.size, axis=0)
            block[:, dimension] += steps[sample_index, dimension] * perturbation_points
            blocks.append(block)
    evaluation_points = np.vstack(blocks) if blocks else np.empty((0, samples.shape[1]))
    raw_outputs = (
        function(evaluation_points)
        if evaluation_adapter is None
        else evaluation_adapter(function, evaluation_points)
    )
    outputs = _function_outputs(raw_outputs, evaluation_points.shape[0])
    results: list[DerivativeResult] = []
    for function_values in outputs:
        values = gradient_from_function_values(
            function_values,
            has_base,
            ordered_coefficients,
            steps,
        )
        results.append(
            DerivativeResult(values, evaluation_points, function_values, stencil, steps)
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
) -> DerivativeResult | tuple[DerivativeResult, ...]:
    """Compute sample-first Hessians with tensor-product mixed stencils.

    Returned values have shape
    ``(n_samples, n_outputs, n_dimensions, n_dimensions)``.
    """

    samples = as_samples(design_sample)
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
    evaluation_points = np.asarray(evaluation, dtype=np.float64).reshape(-1, samples.shape[1])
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
                perturbation_values = function_values[
                    cursor : cursor + perturbation_points.size
                ]
                cursor += perturbation_points.size
                diagonal_values.append(perturbation_values)
                subset = (
                    np.vstack((base_value, perturbation_values))
                    if base_value is not None
                    else perturbation_values
                )
                derivative = second @ subset / steps[sample_index, first_dimension] ** 2
                values[sample_index, :, first_dimension, first_dimension] = derivative
                gradient_values[sample_index, :, first_dimension] = (
                    first @ subset / steps[sample_index, first_dimension]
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
                    derivative = np.einsum("i,j,ijo->o", first, first, subset) / (
                        steps[sample_index, first_dimension]
                        * steps[sample_index, second_dimension]
                    )
                    values[sample_index, :, first_dimension, second_dimension] = derivative
                    values[sample_index, :, second_dimension, first_dimension] = derivative
        results.append(
            DerivativeResult(
                values,
                evaluation_points,
                function_values,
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
    """Assemble sample-first gradients from already evaluated stencil blocks.

    Blocks must use the same ordering returned in :class:`DerivativeResult`:
    optional base point first, followed by perturbations grouped by dimension.
    """

    values = np.asarray(function_values, dtype=np.float64)
    if values.size == 0 and values.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    values = as_samples(values, name="function_values")
    coefficients = as_vector(active_coefficients, name="active_coefficients")
    steps = as_samples(step_sizes, name="step_sizes")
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
            result[sample_index, :, dimension] = (
                coefficients @ subset / steps[sample_index, dimension]
            )
    return result


def _step_sizes(
    samples: FloatArray,
    step_size: object | None,
    use_relative: bool,
    relative: FloatArray,
    coefficients: FloatArray,
) -> FloatArray:
    if step_size is None:
        leading_degree = relative.size
        terms = coefficients * relative**leading_degree
        tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.sum(np.abs(terms))))
        if abs(float(np.sum(terms))) <= tolerance:
            leading_degree += 1
        base = np.full(samples.shape[1], np.finfo(np.float64).eps ** (1.0 / leading_degree))
    else:
        base = np.asarray(step_size, dtype=np.float64).reshape(-1)
        if base.size == 1:
            base = np.full(samples.shape[1], base[0])
        if base.size != samples.shape[1]:
            raise ValueError("step_size must be scalar or dimension-sized")
    if np.any(~np.isfinite(base)) or np.any(base <= 0.0):
        raise ValueError("step_size must contain positive finite values")
    if use_relative:
        return np.maximum(np.abs(samples * base), base)
    return np.repeat(base[None, :], samples.shape[0], axis=0)


def _function_outputs(value: object, n_sample: int) -> tuple[FloatArray, ...]:
    values = value if isinstance(value, tuple) else (value,)
    result: list[FloatArray] = []
    for output in values:
        array = np.asarray(output, dtype=np.float64)
        if array.ndim == 1:
            array = array[:, None]
        array = as_samples(array, name="function output")
        if array.shape[0] != n_sample:
            raise ValueError("function output must contain one row per evaluated point")
        result.append(array)
    return tuple(result)
