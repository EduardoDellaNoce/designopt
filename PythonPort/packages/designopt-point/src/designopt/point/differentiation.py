"""Approximate bounded derivatives, store their relative steps, and update Hessian approximations.

Use polynomial finite difference weights and guarded Broyden-Fletcher-Goldfarb-Shanno (BFGS)
updates. One-sided probes preserve endpoint domains; curvature checks prevent invalid matrix
updates.

Supported numeric domain: ordinary engineering magnitudes in double precision.
Coordinate i uses the step h = relative_step * max(1, abs(x_i)). The weights divide by h and
h**2 in plain form. They do not rescale steps or sums that leave the float64 range.
A stencil raises ValueError that names relative_step and the design variable in two cases.
In the first case, three distinct finite probes do not fit inside the bounds. A box one
floating-point spacing wide is an example. In the second case, h**2 is not a normal float64
number. A normal float64 number is finite and at least about 2.2e-308 in magnitude.
A derivative that is not finite raises ValueError that names its entry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray, as_float_array
from designopt.point.problem import Bounds, _as_real_scalar


@dataclass(frozen=True, slots=True, kw_only=True)
class DerivativePolicy:
    """Store positive relative finite-difference steps for point-based numerical algorithms.

    SLP, SQP, MMA, and penalty-method options take this policy. The methods pass each step as
    ``relative_step`` to :func:`finite_difference_gradient`, :func:`finite_difference_jacobian`,
    or :func:`finite_difference_hessian`. Each function scales the step by
    ``max(1, abs(coordinate))`` so perturbations remain meaningful near zero and at large
    coordinates.

    Parameters
    ----------
    gradient_relative_step, jacobian_relative_step : float, optional
        Positive finite relative steps, defaulting to ``sqrt(float64 epsilon)``, about
        ``1.5e-8``. Here epsilon is the float64 machine precision, about ``2.2e-16``.
    hessian_relative_step : float, optional
        Positive finite relative step, defaulting to ``cbrt(float64 epsilon)``, about ``6.1e-6``.

    Raises
    ------
    ValueError
        If a step is Boolean, nonreal, NaN, infinite, nonpositive, or nonscalar.

    Notes
    -----
    This policy carries point-algorithm controls through iterations and final verification.
    A smaller step reduces the truncation error of a difference formula but increases the
    rounding error from the callback values. The defaults are conventional starting values
    for this balance; they do not adapt to the noise level of a callback. The batched core
    functions :func:`designopt.core.numdiff.gradient` and :func:`designopt.core.numdiff.hessian`
    keep their separate step controls, absolute by default with their own relative-step
    option, and their rules for arbitrary evaluation offsets, called stencils.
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


def _stencil(
    point: FloatArray, index: int, relative_step: float, bounds: Bounds | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return bounded three-point offsets and first/second derivative weights.

    Return probe offsets and derivative weights for one design coordinate. The caller has
    validated ``relative_step``. The step is h = relative_step * max(1, abs(x_i)).
    An interior coordinate uses the offsets (-h, 0, h). Near a bound, the offsets (0, h, 2h)
    or (-2h, -h, 0) use the available side, and h shrinks to at most half the available span.
    A fixed coordinate returns zero weights, because no independent movement is allowed.

    The weights differentiate the quadratic polynomial through the three probe values.
    They solve a moment system in the dimensionless offsets o = offset / h. The weighted sums
    of o**0, o**1 and o**2 equal the derivatives of these powers at o = 0.
    Division by h, once or twice, then gives the first or second derivative weights.

    A stencil is the set of probe offsets and weights used for one derivative.
    The module docstring states the supported domain and its ValueError signals.

    Parameters
    ----------
    point : FloatArray
        Finite design vector, shape (n_variables,), inside ``bounds``.
    index : int
        Coordinate to differentiate, in ``[0, n_variables)``.
    relative_step : float
        Validated positive finite relative step.
    bounds : Bounds | None
        Design bounds that every probe must respect, or None for no bounds.

    Returns
    -------
    offsets : FloatArray
        Probe offsets from ``point[index]``, shape (3,), after float64 rounding of the probes.
        A fixed coordinate returns one zero offset, shape (1,).
    first_weights : FloatArray
        Weights whose dot product with the probe values gives the first derivative.
    second_weights : FloatArray
        Weights whose dot product with the probe values gives the second derivative.

    Raises
    ------
    ValueError
        The point lies outside the bounds, three distinct finite probes do not fit, or h**2 is
        not a normal float64 number.
    """
    step = relative_step * max(1.0, abs(float(point[index])))
    lower = -np.inf if bounds is None else float(bounds.lower[index] - point[index])
    upper = np.inf if bounds is None else float(bounds.upper[index] - point[index])
    if lower > 0.0 or upper < 0.0:
        raise ValueError("point must lie inside bounds.")
    if lower == upper:
        return np.zeros(1), np.zeros(1), np.zeros(1)
    # Central probes need h on both sides; else half the span keeps one-sided probes in the box.
    if lower <= -step and upper >= step:
        offsets = np.array([-1.0, 0.0, 1.0])
    elif upper >= -lower:
        step = min(step, upper / 2.0)
        offsets = np.array([0.0, 1.0, 2.0])
    else:
        step = min(step, -lower / 2.0)
        offsets = np.array([-2.0, -1.0, 0.0])
    probes = point[index] + offsets * step
    # Local domain check: a box narrower than the stencil cannot hold three distinct probes.
    if not np.all(np.isfinite(probes)) or np.unique(probes).size != 3:
        raise ValueError(
            f"relative_step={relative_step:.3g} cannot place three distinct finite probes for "
            f"design variable {index} at {float(point[index]):.17g} inside its bounds. A box or "
            "step narrower than the float64 spacing, or a probe beyond the float64 range, is "
            "outside the supported domain."
        )
    squared_step = step * step
    # Local domain check: the plain weights divide by h and h**2, so h**2 must be normal.
    if not np.finfo(np.float64).tiny <= squared_step < np.inf:
        raise ValueError(
            f"relative_step={relative_step:.3g} gives step h={step:.3g} for design variable "
            f"{index}; h**2 is not a normal float64 number, outside the supported domain."
        )
    # The offsets of the rounded probes make the weights match the evaluated points.
    actual_offsets = probes - point[index]
    unit_offsets = actual_offsets / step
    moments = np.vstack((np.ones(3), unit_offsets, unit_offsets**2))
    return (
        actual_offsets,
        np.linalg.solve(moments, np.array([0.0, 1.0, 0.0])) / step,
        np.linalg.solve(moments, np.array([0.0, 0.0, 2.0])) / step / step,
    )


def finite_difference_gradient(
    function: Callable[[FloatArray], float],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
) -> FloatArray:
    """Approximate the gradient of a scalar function within its design domain.

    Return one derivative per design coordinate for a finite scalar objective.
    Use central three-point weights inside bounds and one-sided weights near an endpoint.
    A fixed coordinate contributes zero because no independent movement is allowed.
    Evaluate the function once at ``point``, or not at all when ``value_at_point`` is supplied.
    Then evaluate it twice for each coordinate that is not fixed.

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
    value_at_point : float | None
        Finite ``function(point)`` when the caller already has it, for example the current
        objective value of a solver. The function then makes no callback at ``point``. The value
        must equal ``function(point)``; a different value gives a wrong derivative. None
        evaluates the function at ``point``.

    Returns
    -------
    FloatArray
        Gradient vector with one entry per design coordinate.

    Raises
    ------
    ValueError
        If an input or callback output is invalid, the stencil is outside the supported
        numeric domain, or a derivative is not finite. The module docstring states the domain.
    """

    evaluation_point = as_float_array(point, name="point").reshape(-1)
    relative_step = _as_real_scalar(relative_step, name="relative_step")
    if relative_step <= 0.0 or not np.isfinite(relative_step):
        raise ValueError("relative_step must be finite and positive.")
    jacobian = finite_difference_jacobian(
        lambda value: np.atleast_1d(_finite_scalar(function(value))),
        evaluation_point,
        relative_step=relative_step,
        bounds=bounds,
        value_at_point=None
        if value_at_point is None
        else np.atleast_1d(_finite_scalar(value_at_point)),
    )
    return np.asarray(jacobian[0], dtype=np.float64)


def finite_difference_jacobian(
    function: Callable[[FloatArray], FloatArray],
    point: object,
    *,
    relative_step: float = np.sqrt(np.finfo(np.float64).eps),
    bounds: Bounds | None = None,
    value_at_point: object | None = None,
) -> FloatArray:
    """Approximate a Jacobian within the design domain, with outputs in rows.

    Return output derivatives in rows and design coordinate derivatives in columns.
    Approximate each derivative with polynomial weights from bounded three-point probes.
    Evaluate the callback once at ``point``, or not at all when ``value_at_point`` is supplied.
    Then evaluate it twice for each design coordinate that is not fixed. A one-sided stencil
    also has a probe at ``point``; it reuses that value instead of a second callback.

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
    value_at_point : object | None
        Callback output at ``point`` when the caller already has it. The function then makes
        no callback at ``point``. The value must equal ``function(point)``; a different value
        gives a wrong derivative. None evaluates the callback at ``point``.

    Returns
    -------
    FloatArray
        Matrix with one row per flattened output and one column per design coordinate.

    Raises
    ------
    ValueError
        If an input or callback output is invalid, the stencil is outside the supported
        numeric domain, or a derivative is not finite. The module docstring states the domain.
    """

    evaluation_point = as_float_array(point, name="point").reshape(-1)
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
    initial = _finite_vector(
        function(evaluation_point) if value_at_point is None else value_at_point
    )
    jacobian = np.empty((initial.size, evaluation_point.size), dtype=np.float64)
    for index in range(evaluation_point.size):
        offsets, weights, _ = stencils[index]
        jacobian[:, index] = 0.0
        for offset, weight in zip(offsets, weights, strict=True):
            # The probe at offset 0 is the point itself; its difference from initial is zero.
            if weight != 0.0 and offset != 0.0:
                trial = evaluation_point.copy()
                trial[index] += offset
                if bounds is not None:
                    # Clipping removes a last-bit rounding of x + offset past a bound.
                    trial = bounds.clip(trial)[0]
                values = _finite_vector(function(trial), initial.size)
                # Overflow gives a derivative that is not finite; the check below reports it.
                with np.errstate(over="ignore", invalid="ignore"):
                    jacobian[:, index] += weight * (values - initial)
    nonfinite = np.argwhere(~np.isfinite(jacobian))
    if nonfinite.size:
        output, variable = (int(position) for position in nonfinite[0])
        raise ValueError(
            f"finite-difference derivative of output {output} with respect to design variable "
            f"{variable} is not finite; its difference quotient leaves the float64 range."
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

    Raises
    ------
    ValueError
        If an input or callback output is invalid, the stencil is outside the supported
        numeric domain, or a derivative is not finite. The module docstring states the domain.
    """

    evaluation_point = as_float_array(point, name="point").reshape(-1)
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
                # Clipping removes a last-bit rounding of x + offset past a bound.
                value = _finite_scalar(function(trial if bounds is None else bounds.clip(trial)[0]))
                # Overflow gives a derivative that is not finite; the check below reports it.
                with np.errstate(over="ignore", invalid="ignore"):
                    hessian[i, i] += weight * (value - center_value)
        for j in range(i + 1, evaluation_point.size):
            other_offsets, other_first, _ = stencils[j]
            for offset, weight in zip(offsets, first, strict=True):
                for other_offset, other_weight in zip(other_offsets, other_first, strict=True):
                    if weight * other_weight != 0.0:
                        trial = evaluation_point.copy()
                        trial[i] += offset
                        trial[j] += other_offset
                        value = _finite_scalar(
                            function(trial if bounds is None else bounds.clip(trial)[0])
                        )
                        with np.errstate(over="ignore", invalid="ignore"):
                            hessian[i, j] += weight * other_weight * (value - center_value)
            hessian[j, i] = hessian[i, j]
    nonfinite = np.argwhere(~np.isfinite(hessian))
    if nonfinite.size:
        row, column = (int(position) for position in nonfinite[0])
        raise ValueError(
            f"finite-difference Hessian entry ({row}, {column}) is not finite; "
            "its difference quotient leaves the float64 range."
        )
    return hessian


def _validate_domain(point: FloatArray, bounds: Bounds | None) -> None:
    """Reject incompatible derivative domains before callback evaluation.

    Require matching point and bound dimensions and a point inside the bounds.
    Validate the domain before constructing callback probes.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    bounds : Bounds | None
        Design bounds, or None for no bounds.

    Raises
    ------
    ValueError
        The bounds have another dimension or do not contain ``point``.
    """
    if bounds is not None and (
        bounds.dimension != point.size or not np.all(bounds.contains(point))
    ):
        raise ValueError("bounds must match point dimensions and contain point.")


def _finite_vector(value: object, width: int | None = None) -> FloatArray:
    """Require finite callback outputs with a stable flattened output width.

    Flatten real finite callback outputs and require the established output width.
    A stable width keeps derivative rows aligned across probes.

    Parameters
    ----------
    value : object
        Raw callback output at one probe.
    width : int | None
        Output width established by an earlier probe, or None at the first probe.

    Returns
    -------
    FloatArray
        Flattened finite real output, shape (width,).

    Raises
    ------
    ValueError
        The output holds NaN or infinity, or its flattened size differs from ``width``.
    """
    values = as_float_array(value, name="function").reshape(-1)
    if not np.all(np.isfinite(values)) or (width is not None and values.size != width):
        raise ValueError("function must return finite outputs with a stable width.")
    return values


def _finite_scalar(value: object) -> float:
    """Require exactly one finite scalar callback output for scalar derivatives.

    Require one finite real callback value.
    Scalar gradients and Hessians need a single objective value at each probe.

    Parameters
    ----------
    value : object
        Raw callback output at one probe.

    Returns
    -------
    float
        The single finite output value.

    Raises
    ------
    ValueError
        The output is not finite or does not hold exactly one value.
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
    checks pass. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) formula satisfies the inverse secant
    relation for that step. When a guard fails, return an unchanged matrix copy and False.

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
    matrix = as_float_array(inverse_hessian, name="inverse_hessian")
    step_vector = as_float_array(step, name="step").reshape(-1)
    gradient_difference = as_float_array(gradient_change, name="gradient_change").reshape(-1)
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
    arithmetic checks pass. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) formula satisfies the direct
    secant relation for that step. When a guard fails, return an unchanged matrix copy and False.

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
    matrix = as_float_array(hessian, name="hessian")
    step_vector = as_float_array(step, name="step").reshape(-1)
    gradient_difference = as_float_array(gradient_change, name="gradient_change").reshape(-1)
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

    delta = as_float_array(step, name="step").reshape(-1)
    reference_values = as_float_array(reference, name="reference").reshape(-1)
    norm = float(np.linalg.norm(delta))
    scale = max(1.0, float(np.linalg.norm(reference_values)))
    tolerance = np.sqrt(np.finfo(np.float64).eps) * scale
    return norm <= tolerance, norm, tolerance
