"""Approximate derivatives within design bounds and update Hessian approximations.

Use polynomial finite difference weights and guarded Broyden-Fletcher-Goldfarb-Shanno (BFGS)
updates.
One-sided probes preserve endpoint domains; curvature checks prevent invalid matrix updates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from designopt.point.problem import Bounds, FloatArray, _as_real_array, _as_real_scalar


def _stencil(
    point: FloatArray, index: int, relative_step: float, bounds: Bounds | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return bounded three-point offsets and first/second derivative weights.

    Return finite difference offsets and derivative weights for one design coordinate.
    Fit a dimensionless polynomial through three representable probe coordinates.

    Fixed coordinates have zero derivatives. The dimensionless polynomial
    system gives central stencils in the interior and one-sided stencils at
    endpoints, without evaluating the callback outside the supplied bounds.

    A stencil is the set of probe offsets and weights used for one derivative.
    Central probes lie on both sides; one-sided probes stay on the available side.
    """
    relative_step = _as_real_scalar(relative_step, name="relative_step")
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
    actual = point[index] + offsets * step
    if not np.all(np.isfinite(actual)) or np.unique(actual).size != 3:
        raise ValueError("relative_step cannot produce a representable three-point stencil.")
    actual_offsets = actual - point[index]
    offsets = actual_offsets / step
    matrix = np.vstack((np.ones(3), offsets, offsets**2))
    return (
        actual_offsets,
        np.linalg.solve(matrix, np.array([0.0, 1.0, 0.0])) / step,
        np.linalg.solve(matrix, np.array([0.0, 0.0, 2.0])) / step / step,
    )


def finite_difference_gradient(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
) -> FloatArray:
    """Approximate the gradient of a scalar function within its design domain.

    Return one derivative per design coordinate for a finite scalar objective.
    Use central three-point weights inside bounds and one-sided weights near an endpoint.
    A fixed coordinate contributes zero because no independent movement is allowed.

    A stencil is a set of probe positions and derivative weights.
    Central probes use both sides of the point.
    One-sided probes use the side permitted by the bounds.
    The weights differentiate a polynomial fitted through nearby callback values.
    Assume local smoothness at the probe scale. Smaller steps reduce truncation error,
    but they amplify floating-point rounding and callback noise. A smaller step is
    therefore not always more accurate.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Finite scalar objective callback evaluated at one design vector.
    point : object
        Design point to evaluate.
    relative_step : float
        Positive finite perturbation scale. Coordinate i starts with step
        ``relative_step * max(1, abs(point[i]))``. Near a bound, reduce the step
        to fit two one-sided offsets in the available span. Three distinct finite
        probe coordinates must be representable for each nonfixed variable.
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.

    Returns
    -------
    FloatArray
        Gradient vector with one entry per design coordinate.
    """

    evaluation_point = _as_real_array(point, name="point").reshape(-1)
    relative_step = _as_real_scalar(relative_step, name="relative_step")
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    jacobian = finite_difference_jacobian(
        lambda value: np.atleast_1d(_finite_scalar(function(value))),
        evaluation_point,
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
    """Approximate a Jacobian within the design domain, with outputs in rows.

    Return output derivatives in rows and design coordinate derivatives in columns.
    Approximate each derivative with polynomial weights from bounded three-point probes.

    A stencil is a set of probe positions and derivative weights.
    Central probes use both sides of the point.
    One-sided probes use the side permitted by the bounds.
    The weights differentiate a polynomial fitted through nearby callback values.
    Assume local smoothness at the probe scale. Smaller steps reduce truncation error,
    but they amplify floating-point rounding and callback noise. A smaller step is
    therefore not always more accurate.

    Parameters
    ----------
    function : Callable[[FloatArray], FloatArray]
        Scalar- or vector-valued callback to differentiate or evaluate.
    point : object
        Design point to evaluate.
    relative_step : float
        Positive finite perturbation scale. Coordinate i starts with step
        ``relative_step * max(1, abs(point[i]))``. Near a bound, reduce the step
        to fit two one-sided offsets in the available span. Three distinct finite
        probe coordinates must be representable for each nonfixed variable.
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.

    Returns
    -------
    FloatArray
        Matrix with one row per flattened output and one column per design coordinate.
    """

    evaluation_point = _as_real_array(point, name="point").reshape(-1)
    relative_step = _as_real_scalar(relative_step, name="relative_step")
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    if not np.all(np.isfinite(evaluation_point)):
        raise ValueError("point must contain finite values.")
    _validate_domain(evaluation_point, bounds)
    stencils = [
        _stencil(evaluation_point, index, relative_step, bounds)
        for index in range(evaluation_point.size)
    ]
    initial = _finite_vector(function(evaluation_point))
    jacobian = np.empty((initial.size, evaluation_point.size), dtype=np.float64)
    for index in range(evaluation_point.size):
        offsets, weights, _ = stencils[index]
        jacobian[:, index] = 0.0
        for offset, weight in zip(offsets, weights, strict=True):
            if weight != 0.0:
                trial = evaluation_point.copy()
                trial[index] += offset
                if bounds is not None:
                    trial = bounds.clip(trial)[0]
                jacobian[:, index] += weight * (
                    _finite_vector(function(trial), initial.size) - initial
                )
    return jacobian


def finite_difference_hessian(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.cbrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
) -> FloatArray:
    """Approximate a symmetric Hessian within the design domain.

    Return a symmetric matrix of second derivatives for a finite scalar objective.
    Use second derivative weights for diagonal entries and products of first derivative weights for
    mixed entries.

    A stencil is a set of probe positions and derivative weights.
    Central probes use both sides of the point.
    One-sided probes use the side permitted by the bounds.
    The weights differentiate a polynomial fitted through nearby callback values.
    Assume local smoothness at the probe scale. Smaller steps reduce truncation error,
    but they amplify floating-point rounding and callback noise. A smaller step is
    therefore not always more accurate.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Finite scalar objective callback evaluated at one design vector.
    point : object
        Design point to evaluate.
    relative_step : float
        Positive finite perturbation scale. Coordinate i starts with step
        ``relative_step * max(1, abs(point[i]))``. Near a bound, reduce the step
        to fit two one-sided offsets in the available span. Three distinct finite
        probe coordinates must be representable for each nonfixed variable.
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.

    Returns
    -------
    FloatArray
        Symmetric matrix with one row and column per design coordinate.
    """

    evaluation_point = _as_real_array(point, name="point").reshape(-1)
    relative_step = _as_real_scalar(relative_step, name="relative_step")
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    if not np.all(np.isfinite(evaluation_point)):
        raise ValueError("point must contain finite values.")
    _validate_domain(evaluation_point, bounds)
    stencils = [
        _stencil(evaluation_point, i, relative_step, bounds) for i in range(evaluation_point.size)
    ]
    hessian = np.zeros((evaluation_point.size, evaluation_point.size))
    center_value = _finite_scalar(function(evaluation_point))
    for i, (offsets, first, second) in enumerate(stencils):
        for offset, weight in zip(offsets, second, strict=True):
            if weight != 0.0 and offset != 0.0:
                trial = evaluation_point.copy()
                trial[i] += offset
                hessian[i, i] += weight * (
                    _finite_scalar(
                        function(trial if bounds is None else bounds.clip(trial)[0]),
                    )
                    - center_value
                )
        for j in range(i + 1, evaluation_point.size):
            other_offsets, other_first, _ = stencils[j]
            for offset, weight in zip(offsets, first, strict=True):
                for other_offset, other_weight in zip(other_offsets, other_first, strict=True):
                    if weight * other_weight != 0.0:
                        trial = evaluation_point.copy()
                        trial[i] += offset
                        trial[j] += other_offset
                        hessian[i, j] += (
                            weight
                            * other_weight
                            * (
                                _finite_scalar(
                                    function(trial if bounds is None else bounds.clip(trial)[0]),
                                )
                                - center_value
                            )
                        )
            hessian[j, i] = hessian[i, j]
    return hessian


def _validate_domain(point: FloatArray, bounds: Bounds | None) -> None:
    """Reject incompatible derivative domains before callback evaluation.

    Require matching point and bound dimensions and a point inside the bounds.
    Validate the domain before constructing callback probes.
    """
    if bounds is not None and (
        bounds.dimension != point.size or not np.all(bounds.contains(point))
    ):
        raise ValueError("bounds must match point dimensions and contain point.")


def _finite_vector(value: object, width: int | None = None) -> FloatArray:
    """Require finite callback outputs with a stable flattened output width.

    Flatten real finite callback outputs and require the established output width.
    A stable width keeps derivative rows aligned across probes.
    """
    values = _as_real_array(value, name="function").reshape(-1)
    if not np.all(np.isfinite(values)) or (width is not None and values.size != width):
        raise ValueError("function must return finite outputs with a stable width.")
    return values


def _finite_scalar(value: object) -> float:
    """Require exactly one finite scalar callback output for scalar derivatives.

    Require one finite real callback value.
    Scalar gradients and Hessians need a single objective value at each probe.
    """
    values = _finite_vector(value, 1)
    return float(values[0])


def bfgs_inverse_update(
    inverse_hessian: object,
    step: object,
    gradient_change: object,
    *,
    curvature_tolerance: float = 1e-12,
) -> tuple[FloatArray, bool]:
    """Apply a guarded BFGS inverse-Hessian update.

    Update the inverse Hessian from a displacement and gradient change when curvature and arithmetic
    checks pass.
    The Broyden-Fletcher-Goldfarb-Shanno (BFGS) formula satisfies the inverse secant relation for
    that step.
    When a guard fails, return an unchanged matrix copy and False.

    The inverse secant relation is H @ y = s, where s is displacement and y is gradient change.
    Positive s.T @ y permits an update consistent with positive curvature.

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
        Relative secant-curvature threshold t. Require
        ``s.T @ y > t * norm(s) * norm(y)`` for displacement s and gradient change y.
        This relative guard rejects insufficient positive curvature
        and nearly orthogonal secant data.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetric updated inverse Hessian and an application flag. When
        curvature or finiteness checks fail, the returned matrix is an
        unchanged copy and the flag is ``False``.
    """

    curvature_tolerance = _as_real_scalar(curvature_tolerance, name="curvature_tolerance")
    matrix = _as_real_array(inverse_hessian, name="inverse_hessian")
    step_vector = _as_real_array(step, name="step").reshape(-1)
    gradient_difference = _as_real_array(gradient_change, name="gradient_change").reshape(-1)
    curvature = float(gradient_difference @ step_vector)
    scale = np.linalg.norm(gradient_difference) * np.linalg.norm(step_vector)
    if not np.isfinite(curvature) or curvature <= curvature_tolerance * scale:
        return matrix.copy(), False
    inverse_curvature = 1.0 / curvature
    identity = np.eye(step_vector.size)
    left = identity - inverse_curvature * np.outer(step_vector, gradient_difference)
    updated = left @ matrix @ left.T + inverse_curvature * np.outer(step_vector, step_vector)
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

    Update the Hessian approximation from a displacement and gradient change when curvature and
    arithmetic checks pass.
    The Broyden-Fletcher-Goldfarb-Shanno (BFGS) formula satisfies the direct secant relation for
    that step.
    When a guard fails, return an unchanged matrix copy and False.

    The direct secant relation is B @ s = y, where s is displacement and y is gradient change.
    Positive s.T @ y permits an update consistent with positive curvature.
    The direct update also requires ``s.T @ B @ s > t * norm(s) * norm(B @ s)``.
    This second guard protects the denominator associated with the current Hessian B.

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
        Relative secant-curvature threshold t. Require
        ``s.T @ y > t * norm(s) * norm(y)`` for displacement s and gradient change y.
        This relative guard rejects insufficient positive curvature
        and nearly orthogonal secant data.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetric updated Hessian and an application flag. When curvature or
        finiteness checks fail, the returned matrix is an unchanged copy and
        the flag is ``False``.
    """

    curvature_tolerance = _as_real_scalar(curvature_tolerance, name="curvature_tolerance")
    matrix = _as_real_array(hessian, name="hessian")
    step_vector = _as_real_array(step, name="step").reshape(-1)
    gradient_difference = _as_real_array(gradient_change, name="gradient_change").reshape(-1)
    gradient_curvature = float(gradient_difference @ step_vector)
    hessian_step = matrix @ step_vector
    hessian_curvature = float(step_vector @ hessian_step)
    scale = np.linalg.norm(gradient_difference) * np.linalg.norm(step_vector)
    if (
        not np.isfinite(gradient_curvature)
        or not np.isfinite(hessian_curvature)
        or gradient_curvature <= curvature_tolerance * scale
        or hessian_curvature
        <= curvature_tolerance * np.linalg.norm(step_vector) * np.linalg.norm(hessian_step)
    ):
        return matrix.copy(), False
    updated = (
        matrix
        - np.outer(hessian_step, hessian_step) / hessian_curvature
        + np.outer(gradient_difference, gradient_difference) / gradient_curvature
    )
    if not np.all(np.isfinite(updated)):
        return matrix.copy(), False
    return 0.5 * (updated + updated.T), True


def is_negligible_step(step: object, reference: object) -> tuple[bool, float, float]:
    """Classify a step using a scale-aware floating-point tolerance.

    Return whether the displacement norm falls below a reference-scaled floating-point threshold.
    Scaling by the reference norm distinguishes numerical stagnation from ordinary design movement.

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

    delta = _as_real_array(step, name="step").reshape(-1)
    reference_values = _as_real_array(reference, name="reference").reshape(-1)
    norm = float(np.linalg.norm(delta))
    scale = max(1.0, float(np.linalg.norm(reference_values)))
    tolerance = np.sqrt(np.finfo(np.float64).eps) * scale
    return norm <= tolerance, norm, tolerance
