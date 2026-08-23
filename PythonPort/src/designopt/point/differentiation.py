"""Finite-difference derivatives and guarded BFGS updates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from designopt.point.problem import FloatArray


def finite_difference_gradient(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
) -> FloatArray:
    """Compute a central finite-difference gradient of a scalar function.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Scalar- or vector-valued callback to differentiate or evaluate.
    point : object
        Design point to evaluate.
    relative_step : float
        Positive relative perturbation used for finite differences.

    Returns
    -------
    FloatArray
        Finite-difference derivative array with output axes preceding design variables.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    gradient = np.empty_like(x)
    for index in range(x.size):
        step = relative_step * max(1.0, abs(float(x[index])))
        forward = x.copy()
        backward = x.copy()
        forward[index] += step
        backward[index] -= step
        gradient[index] = (function(forward) - function(backward)) / (2.0 * step)
    return gradient


def finite_difference_jacobian(
    function: Callable[[FloatArray], FloatArray],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
) -> FloatArray:
    """Compute a central finite-difference Jacobian with outputs in rows.

    Parameters
    ----------
    function : Callable[[FloatArray], FloatArray]
        Scalar- or vector-valued callback to differentiate or evaluate.
    point : object
        Design point to evaluate.
    relative_step : float
        Positive relative perturbation used for finite differences.

    Returns
    -------
    FloatArray
        Finite-difference derivative array with output axes preceding design variables.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    initial = np.asarray(function(x), dtype=np.float64).reshape(-1)
    jacobian = np.empty((initial.size, x.size), dtype=np.float64)
    for index in range(x.size):
        step = relative_step * max(1.0, abs(float(x[index])))
        forward = x.copy()
        backward = x.copy()
        forward[index] += step
        backward[index] -= step
        jacobian[:, index] = (
            np.asarray(function(forward), dtype=np.float64).reshape(-1)
            - np.asarray(function(backward), dtype=np.float64).reshape(-1)
        ) / (2.0 * step)
    return jacobian


def finite_difference_hessian(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.cbrt(np.finfo(np.float64).eps),
) -> FloatArray:
    """Compute a symmetric central finite-difference Hessian.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Scalar- or vector-valued callback to differentiate or evaluate.
    point : object
        Design point to evaluate.
    relative_step : float
        Positive relative perturbation used for finite differences.

    Returns
    -------
    FloatArray
        Finite-difference derivative array with output axes preceding design variables.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    dimension = x.size
    steps = relative_step * np.maximum(1.0, np.abs(x))
    hessian = np.empty((dimension, dimension), dtype=np.float64)
    center = function(x)
    for i in range(dimension):
        forward = x.copy()
        backward = x.copy()
        forward[i] += steps[i]
        backward[i] -= steps[i]
        hessian[i, i] = (function(forward) - 2.0 * center + function(backward)) / (steps[i] ** 2)
        for j in range(i + 1, dimension):
            pp = x.copy()
            pm = x.copy()
            mp = x.copy()
            mm = x.copy()
            pp[i] += steps[i]
            pp[j] += steps[j]
            pm[i] += steps[i]
            pm[j] -= steps[j]
            mp[i] -= steps[i]
            mp[j] += steps[j]
            mm[i] -= steps[i]
            mm[j] -= steps[j]
            value = (function(pp) - function(pm) - function(mp) + function(mm)) / (
                4.0 * steps[i] * steps[j]
            )
            hessian[i, j] = value
            hessian[j, i] = value
    return hessian


def bfgs_inverse_update(
    inverse_hessian: object,
    step: object,
    gradient_change: object,
    *,
    curvature_tolerance: float = 1e-12,
) -> tuple[FloatArray, bool]:
    """Apply a guarded BFGS inverse-Hessian update.

    Parameters
    ----------
    inverse_hessian : object
        Current square inverse-Hessian approximation. It is copied unchanged if
        the guarded update is rejected.
    step : object
        Candidate design displacement or line-search step.
    gradient_change : object
        Difference between consecutive objective gradients.
    curvature_tolerance : float
        Threshold below which a BFGS curvature update is skipped.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetric updated inverse Hessian and an application flag. When
        curvature or finiteness checks fail, the returned matrix is an
        unchanged copy and the flag is ``False``.

    """

    matrix = np.asarray(inverse_hessian, dtype=np.float64)
    s = np.asarray(step, dtype=np.float64).reshape(-1)
    y = np.asarray(gradient_change, dtype=np.float64).reshape(-1)
    curvature = float(y @ s)
    scale = np.linalg.norm(y) * np.linalg.norm(s)
    if not np.isfinite(curvature) or curvature <= curvature_tolerance * max(1.0, scale):
        return matrix.copy(), False
    rho = 1.0 / curvature
    identity = np.eye(s.size)
    left = identity - rho * np.outer(s, y)
    updated = left @ matrix @ left.T + rho * np.outer(s, s)
    if not np.all(np.isfinite(updated)):
        return matrix.copy(), False
    return 0.5 * (updated + updated.T), True


def bfgs_hessian_update(
    hessian: object,
    step: object,
    gradient_change: object,
    *,
    curvature_tolerance: float = 1e-12,
) -> tuple[FloatArray, bool]:
    """Apply a guarded direct BFGS Hessian update.

    Parameters
    ----------
    hessian : object
        Current square Hessian approximation. It is copied unchanged if the
        guarded update is rejected.
    step : object
        Candidate design displacement or line-search step.
    gradient_change : object
        Difference between consecutive objective gradients.
    curvature_tolerance : float
        Threshold below which a BFGS curvature update is skipped.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetric updated Hessian and an application flag. When curvature or
        finiteness checks fail, the returned matrix is an unchanged copy and
        the flag is ``False``.

    """

    matrix = np.asarray(hessian, dtype=np.float64)
    s = np.asarray(step, dtype=np.float64).reshape(-1)
    y = np.asarray(gradient_change, dtype=np.float64).reshape(-1)
    ys = float(y @ s)
    bs = matrix @ s
    sbs = float(s @ bs)
    scale = np.linalg.norm(y) * np.linalg.norm(s)
    if (
        not np.isfinite(ys)
        or not np.isfinite(sbs)
        or ys <= curvature_tolerance * max(1.0, scale)
        or sbs <= curvature_tolerance
    ):
        return matrix.copy(), False
    updated = matrix - np.outer(bs, bs) / sbs + np.outer(y, y) / ys
    if not np.all(np.isfinite(updated)):
        return matrix.copy(), False
    return 0.5 * (updated + updated.T), True


def is_negligible_step(step: object, reference: object) -> tuple[bool, float, float]:
    """Classify a step using a scale-aware floating-point tolerance.

    Parameters
    ----------
    step : object
        Candidate design displacement or line-search step.
    reference : object
        Design vector whose Euclidean norm scales the floating-point threshold.

    Returns
    -------
    tuple[bool, float, float]
        Negligibility decision, Euclidean step norm, and scale-aware
        tolerance, in that order.

    """

    delta = np.asarray(step, dtype=np.float64).reshape(-1)
    reference_values = np.asarray(reference, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(delta))
    scale = max(1.0, float(np.linalg.norm(reference_values)))
    tolerance = np.sqrt(np.finfo(np.float64).eps) * scale
    return norm <= tolerance, norm, tolerance
