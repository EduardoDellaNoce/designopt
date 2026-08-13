"""Numerical extraction of affine and quadratic coefficients.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from designopt.core._arrays import FloatArray, as_samples

BatchedFunction = Callable[[FloatArray], object]


@dataclass(frozen=True, slots=True)
class AffineCoefficients:
    """Coefficients for ``f(x) = linear @ x + constant``."""

    linear: FloatArray
    constant: FloatArray


@dataclass(frozen=True, slots=True)
class QuadraticCoefficients(AffineCoefficients):
    """Coefficients for ``f(x) = x.T @ quadratic @ x + linear @ x + constant``."""

    quadratic: FloatArray


def extract_affine_coefficients(function: BatchedFunction, n_dimension: int) -> AffineCoefficients:
    """Recover exact affine coefficients from origin and unit-vector evaluations."""

    _validate_dimension(n_dimension)
    points = np.vstack((np.zeros((1, n_dimension)), np.eye(n_dimension)))
    values = _evaluate_functions(function, points)
    constant = values[0].copy()
    linear = (values[1:] - constant).T
    return AffineCoefficients(linear, constant)


def extract_quadratic_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction],
    n_dimension: int,
) -> QuadraticCoefficients:
    """Recover exact symmetric quadratic, linear, and constant coefficients."""

    _validate_dimension(n_dimension)
    points: list[FloatArray] = [np.zeros(n_dimension)]
    for dimension in range(n_dimension):
        positive = np.zeros(n_dimension)
        positive[dimension] = 1.0
        points.extend((positive, -positive))
    pairs: list[tuple[int, int]] = []
    for first in range(n_dimension - 1):
        for second in range(first + 1, n_dimension):
            point = np.zeros(n_dimension)
            point[[first, second]] = 1.0
            points.append(point)
            pairs.append((first, second))
    evaluation_points = np.asarray(points)
    if isinstance(function, Sequence):
        values = np.column_stack(
            [_evaluate_functions(item, evaluation_points) for item in function]
        )
    else:
        values = _evaluate_functions(function, evaluation_points)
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
        cross_total = (
            values[cursor]
            - positive_values[first]
            - positive_values[second]
            + constant
        )
        cursor += 1
        quadratic[:, first, second] = cross_total / 2.0
        quadratic[:, second, first] = cross_total / 2.0
    return QuadraticCoefficients(linear, constant, quadratic)


def _evaluate_functions(function: BatchedFunction, points: FloatArray) -> FloatArray:
    values = np.asarray(function(points), dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    result = as_samples(values, name="function values")
    if result.shape[0] != points.shape[0]:
        raise ValueError("function must return one row per evaluation point")
    return result


def _validate_dimension(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("n_dimension must be a positive integer")
