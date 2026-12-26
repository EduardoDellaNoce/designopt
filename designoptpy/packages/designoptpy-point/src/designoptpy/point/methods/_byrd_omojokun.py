# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Byrd-Omojokun steps in the coordinates of a Euclidean trust region.

The normal step follows a least-squares dogleg in the row space of the
Jacobian. The tangential step lies in its null space. These spaces are
orthogonal, so the two squared lengths share the squared radius.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import null_space

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods.powell_hybrid import _dogleg


def normal_step(residual: FloatArray, jacobian: FloatArray, radius: float) -> FloatArray:
    """Reduce the linearized residual while reserving room for descent."""
    if not residual.size or not np.any(residual):
        return np.zeros(jacobian.shape[1])
    return _dogleg(jacobian, residual, 0.8 * radius)


def tangential_step(
    gradient: FloatArray,
    hessian: FloatArray,
    jacobian: FloatArray,
    normal: FloatArray,
    radius: float,
) -> FloatArray:
    """Apply truncated conjugate gradients in an orthonormal null-space basis."""
    basis: FloatArray = null_space(jacobian)
    # The tangent minimizes the model starting from the normal step.
    reduced = basis.T @ hessian @ basis
    residual = basis.T @ (gradient + hessian @ normal)
    length = float(np.hypot.reduce(normal))
    remaining = np.sqrt(max(0.0, (radius - length) * (radius + length)))
    tangent = np.zeros_like(residual)
    direction = -residual
    squared = float(residual @ residual)
    threshold = np.finfo(float).eps * squared
    for _ in range(direction.size):
        if squared <= threshold:
            break
        product = reduced @ direction
        curvature = float(direction @ product)
        # Intersect the ray with the ball before taking a negative-curvature step.
        cross = float(tangent @ direction)
        gap = max(0.0, remaining**2 - float(tangent @ tangent))
        slope = float(direction @ direction)
        edge = (np.sqrt(cross**2 + slope * gap) - cross) / slope
        if curvature <= 0 or squared >= edge * curvature:
            tangent += edge * direction
            break
        alpha = squared / curvature
        tangent += alpha * direction
        residual += alpha * product
        new_squared = float(residual @ residual)
        direction = -residual + (new_squared / squared) * direction
        squared = new_squared
    return basis @ tangent


def merit_prediction(
    model_change: float, violation_decrease: float, penalty: float
) -> tuple[float, float]:
    """Return the penalty and predicted reduction in the Euclidean merit.

    A feasibility step can increase the quadratic objective. In that case,
    reserve at least a fifth of the weighted feasibility gain for progress.
    """
    if violation_decrease > 0.0 and model_change > 0.0:
        penalty = max(penalty, 1.25 * model_change / violation_decrease)
    return penalty, penalty * violation_decrease - model_change
