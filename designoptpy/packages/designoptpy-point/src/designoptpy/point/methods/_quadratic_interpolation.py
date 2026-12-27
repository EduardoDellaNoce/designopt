# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Interpolation points and radius updates for Powell's quadratic methods."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods._interpolation_models import _InterpolationSet


def _point_count(n: int, requested: int | None) -> int:
    """Check that the set can determine some or all of the curvature."""
    if n == 0:
        if requested is not None:
            raise ValueError("n_interpolation_points must be None for a fixed box.")
        return 1
    count = 2 * n + 1 if requested is None else requested
    full = (n + 1) * (n + 2) // 2
    if not n + 2 <= count <= full:
        raise ValueError(f"n_interpolation_points must be between {n + 2} and {full}.")
    return count


def _initial_points(
    start: FloatArray, first: FloatArray, second: FloatArray, count: int
) -> FloatArray:
    """Use two axis displacements per coordinate, then pairs of first displacements."""
    n = start.size
    points = np.tile(start, (count, 1))
    with np.errstate(over="raise", invalid="raise"):
        axes = np.arange(n)
        points[1 + axes, axes] += first
        axes = axes[: count - n - 1]
        points[1 + n + axes, axes] += second[axes]
        for row, (i, j) in enumerate(combinations(range(n), 2), 2 * n + 1):
            if row >= count:
                break
            points[row, [i, j]] += first[[i, j]]
    return points


def _replacement_index(
    models: _InterpolationSet, trial: FloatArray, delta: float, keep_index: int
) -> tuple[int, float] | None:
    """Favor a large update denominator and the removal of distant points.

    A row close to the center can have a large denominator while a distant
    row has a tiny one. Compare the latter with the largest squared cardinal
    before applying the distance weight. A poor pivot calls for a geometry step.
    """
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        denominators = models.denominators(trial)
        distances = np.hypot.reduce(models.points - models.origin, axis=1)
        weights = np.maximum(1.0, distances / delta) ** 6
        scores = weights * denominators
        scores[keep_index] = -1.0
        index = int(np.argmax(scores))
        scale = max(1.0, np.max(models.lagrange_values(trial) ** 2))
        if denominators[index] <= np.sqrt(np.finfo(float).eps) * scale:
            return None
        return index, float(denominators[index])


def _next_radius(rho: float, final_radius: float) -> tuple[float, float]:
    """Reduce the resolution in stages and keep room for a larger trust step."""
    if rho <= 16 * final_radius:
        reduced = final_radius
    elif rho <= 250 * final_radius:
        reduced = float(np.sqrt(rho) * np.sqrt(final_radius))
    else:
        reduced = 0.1 * rho
    return reduced, max(0.5 * rho, reduced)


def _next_trust_radius(rho: float, delta: float, length: float, ratio: float) -> float:
    """Use the agreement with the model to control the next trust region."""
    if ratio <= 0.1:
        delta = 0.5 * length
    elif ratio <= 0.7:
        delta = max(0.5 * delta, length)
    else:
        delta = max(0.5 * delta, 2 * length)
    if not np.isfinite(delta):
        raise FloatingPointError("The trust radius overflowed.")
    return rho if delta <= 1.5 * rho else delta
