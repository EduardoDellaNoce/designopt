"""Finite-difference derivatives and guarded BFGS updates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from designopt.point.problem import Bounds, FloatArray


def _stencil(
    point: FloatArray, index: int, relative_step: float, bounds: Bounds | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return bounded three-point offsets and first/second derivative weights.

    Fixed coordinates have zero derivatives. The dimensionless polynomial
    system gives central stencils in the interior and one-sided stencils at
    endpoints, without evaluating the callback outside the supplied bounds.
    """
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    step = relative_step * max(1.0, abs(float(point[index])))
    lower = -np.inf if bounds is None else float(bounds.lower[index] - point[index])
    upper = np.inf if bounds is None else float(bounds.upper[index] - point[index])
    if lower > 0.0 or upper < 0.0:
        raise ValueError("point must lie inside bounds.")
    if lower == upper:
        return np.zeros(1), np.zeros(1), np.zeros(1)
    if lower <= -step and upper >= step:
        offsets = np.array([-1.0, 0.0, 1.0])
    elif upper >= -lower:
        step = min(step, upper / 2.0)
        offsets = np.array([0.0, 1.0, 2.0])
    else:
        step = min(step, -lower / 2.0)
        offsets = np.array([-2.0, -1.0, 0.0])
    matrix = np.vstack((np.ones(3), offsets, offsets**2))
    return (
        offsets * step,
        np.linalg.solve(matrix, np.array([0.0, 1.0, 0.0])) / step,
        np.linalg.solve(matrix, np.array([0.0, 0.0, 2.0])) / step**2,
    )


def finite_difference_gradient(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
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
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.

    Returns
    -------
    FloatArray
        Finite-difference derivative array with output axes preceding design variables.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    jacobian = finite_difference_jacobian(
        lambda value: np.atleast_1d(function(value)),
        x,
        relative_step=relative_step,
        bounds=bounds,
    )
    return np.asarray(jacobian[0], dtype=np.float64)


def finite_difference_jacobian(
    function: Callable[[FloatArray], FloatArray],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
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
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.

    Returns
    -------
    FloatArray
        Finite-difference derivative array with output axes preceding design variables.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    if not np.all(np.isfinite(x)):
        raise ValueError("point must contain finite values.")
    initial = np.asarray(function(x), dtype=np.float64).reshape(-1)
    jacobian = np.empty((initial.size, x.size), dtype=np.float64)
    for index in range(x.size):
        offsets, weights, _ = _stencil(x, index, relative_step, bounds)
        jacobian[:, index] = 0.0
        for offset, weight in zip(offsets, weights, strict=True):
            if weight != 0.0:
                trial = x.copy()
                trial[index] += offset
                if bounds is not None:
                    trial = bounds.clip(trial)[0]
                jacobian[:, index] += weight * (np.asarray(function(trial)).reshape(-1) - initial)
    return jacobian


def finite_difference_hessian(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.cbrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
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
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.

    Returns
    -------
    FloatArray
        Finite-difference derivative array with output axes preceding design variables.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    if not np.all(np.isfinite(x)):
        raise ValueError("point must contain finite values.")
    if bounds is not None:
        stencils = [_stencil(x, i, relative_step, bounds) for i in range(x.size)]
        bounded_hessian = np.zeros((x.size, x.size))
        center_value = function(x)
        for i, (offsets, first, second) in enumerate(stencils):
            for offset, weight in zip(offsets, second, strict=True):
                if weight != 0.0:
                    trial = x.copy()
                    trial[i] += offset
                    bounded_hessian[i, i] += weight * (
                        function(bounds.clip(trial)[0]) - center_value
                    )
            for j in range(i + 1, x.size):
                other_offsets, other_first, _ = stencils[j]
                for offset, weight in zip(offsets, first, strict=True):
                    for other_offset, other_weight in zip(other_offsets, other_first, strict=True):
                        if weight * other_weight != 0.0:
                            trial = x.copy()
                            trial[i] += offset
                            trial[j] += other_offset
                            bounded_hessian[i, j] += (
                                weight
                                * other_weight
                                * (function(bounds.clip(trial)[0]) - center_value)
                            )
                bounded_hessian[j, i] = bounded_hessian[i, j]
        return bounded_hessian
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
