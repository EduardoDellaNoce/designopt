# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Approximate bounded derivatives, store their relative steps, and update Hessian approximations.

The module uses polynomial finite difference weights, a guarded Broyden-Fletcher-Goldfarb-Shanno
(BFGS) inverse update, and a Powell-damped direct BFGS update. One-sided probes preserve endpoint
domains; curvature checks and damping keep the updated matrices positive definite.

Supported numeric domain: ordinary engineering magnitudes in double precision.
Coordinate i uses the step h_i = relative_step_i * max(abs(x_i), typical_x_i). The relative
step and the typical magnitude ``typical_x`` are one scalar or one value per design variable.
Each derivative uses the nominal unit weights of its stencil, the textbook three-point weights.
The weighted sum of value differences is divided by h after the summation. The division happens
once for a first derivative and twice for a second derivative. For a mixed entry, it happens
first by the smaller and then by the larger of the two steps. No h**2 is formed, so a step whose
square is not a normal float64 number stays usable. The sums are not rescaled when they leave the
float64 range.
A stencil raises ValueError that names relative_step and the design variable in two cases.
In the first case, three distinct finite probes do not fit inside the bounds. A box one
floating-point spacing wide is an example. In the second case, float64 rounding moves a probe
from its nominal offset o by more than ``max(1e-6 * abs(o), 32 * spacing(max abs(o)))`` in units
of h. The nominal weights then do not describe the evaluated points. A step near the rounding
scale of the coordinate is an example.
A derivative that is not finite raises ValueError that names its entry.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array, expand_row
from designoptpy.point.problem import Bounds, _as_real_scalar

DEFAULT_GRADIENT_STEP = float(np.cbrt(np.finfo(np.float64).eps))
"""Default relative step of first derivatives, ``cbrt(eps)``, about ``6.1e-6``.

A three-point first difference has truncation error ``O(h**2)`` and rounding error
``O(eps / h)``, where eps is the float64 machine epsilon (about ``2.2e-16``). The two errors
balance near ``h = eps**(1/3)``.
"""

DEFAULT_HESSIAN_STEP = 1e-4
"""Default relative step of second derivatives, ``1e-4``.

A three-point second difference has truncation error ``O(h**2)`` and rounding error
``O(eps / h**2)``. The two errors balance near ``h = eps**(1/4)``, about ``1.2e-4``.
"""

# Nominal three-point stencils: offsets in units of h, and unit weights. The first-derivative
# weights w satisfy sum(w) = 0, sum(w * o) = 1, and sum(w * o**2) = 0; the second-derivative
# weights v satisfy sum(v) = 0, sum(v * o) = 0, and sum(v * o**2) = 2. These moment equations
# make the weights exact for every quadratic polynomial. A derivative is sum(w * (f - f0)) / h or
# sum(v * (f - f0)) / h / h, where f0 is the value at the point.
_CENTRAL_STENCIL = (
    np.array([-1.0, 0.0, 1.0]),
    np.array([-0.5, 0.0, 0.5]),
    np.array([1.0, -2.0, 1.0]),
)
_FORWARD_STENCIL = (
    np.array([0.0, 1.0, 2.0]),
    np.array([-1.5, 2.0, -0.5]),
    np.array([1.0, -2.0, 1.0]),
)
_BACKWARD_STENCIL = (
    np.array([-2.0, -1.0, 0.0]),
    np.array([0.5, -2.0, 1.5]),
    np.array([1.0, -2.0, 1.0]),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class DerivativePolicy:
    """Store positive relative finite-difference steps for point-based numerical algorithms.

    The options of sequential linear programming (SLP), sequential quadratic programming (SQP),
    the method of moving asymptotes (MMA), and the penalty method take this policy. The methods
    pass each step as ``relative_step`` to :func:`finite_difference_gradient`,
    :func:`finite_difference_jacobian`, or :func:`finite_difference_hessian`. Each function
    scales the step by
    ``max(abs(coordinate), typical_x)``, with the default ``typical_x = 1``, so perturbations
    remain meaningful near zero and at large coordinates.

    Parameters
    ----------
    gradient_relative_step, jacobian_relative_step : float, optional
        Positive finite relative steps, defaulting to ``cbrt(float64 epsilon)``
        (:data:`DEFAULT_GRADIENT_STEP`, about ``6.1e-6``). Here epsilon is the float64 machine
        precision, about ``2.2e-16``.
    hessian_relative_step : float, optional
        Positive finite relative step, defaulting to ``1e-4`` (:data:`DEFAULT_HESSIAN_STEP`).

    Raises
    ------
    ValueError
        If a step is Boolean, nonreal, NaN, infinite, nonpositive, or nonscalar.

    Notes
    -----
    This policy carries point-algorithm controls through iterations and final verification.
    A smaller step reduces the truncation error of a difference formula but increases the
    rounding error from the callback values. The interior stencils are three-point central
    differences. A central first difference has truncation error ``O(h**2)`` and rounding error
    ``O(eps / h)``; the two balance near ``h = eps**(1/3)``, where the relative error is about
    ``eps**(2/3)``, near ``4e-11``. The step ``sqrt(eps)`` balances the forward difference
    instead and leaves a rounding error near ``1e-8`` for the central stencil. A central second
    difference has rounding error ``O(eps / h**2)``; it balances its truncation error near
    ``h = eps**(1/4)``, about ``1.2e-4``, where the relative error is about ``1e-8``. At
    ``h = cbrt(eps)`` the rounding error of a second difference grows to about ``6e-6``.
    These values are also the :class:`LocalOptions` defaults. They do not
    adapt to the noise level of a callback. The batched core functions
    :func:`designoptpy.core.numdiff.gradient` and :func:`designoptpy.core.numdiff.hessian` keep
    their separate step controls. Their steps are relative by default with the scale
    ``max(abs(x), typical_x)``. They also offer an absolute-step option, optional domain bounds,
    and rules for arbitrary evaluation offsets, called stencils.
    """

    gradient_relative_step: float = DEFAULT_GRADIENT_STEP
    jacobian_relative_step: float = DEFAULT_GRADIENT_STEP
    hessian_relative_step: float = DEFAULT_HESSIAN_STEP

    def __post_init__(self) -> None:
        """Validate all three relative steps before calling a supplied numerical function.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`DerivativePolicy`.

        Returns
        -------
        None
            The method validates and initializes this DerivativePolicy instance in place. It
            returns no value.
        """

        for name in ("gradient_relative_step", "jacobian_relative_step", "hessian_relative_step"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a positive finite real scalar")
            array = as_float_array(value, name=name, ndim=0)
            if not np.isfinite(array) or array <= 0.0:
                raise ValueError(f"{name} must be a positive finite real scalar")
            object.__setattr__(self, name, float(array))


def _coordinate_controls(
    relative_step: float | FloatArray, typical_x: float | FloatArray, size: int
) -> tuple[FloatArray, FloatArray]:
    """Expand and validate the per-coordinate relative steps and typical magnitudes.

    The function repeats a scalar for every design variable, or accepts one value per design
    variable. Both controls must be finite and positive, because the step
    ``relative_step * max(|x|, typical_x)`` must be a positive length. ``typical_x`` sets the step
    scale near ``x = 0``, where ``|x|`` gives no scale. This rule appears in Dennis and Schnabel.

    Parameters
    ----------
    relative_step, typical_x : float | FloatArray
        Scalar or shape ``(size,)`` controls.
    size : int
        Number of design variables.

    Returns
    -------
    steps, typical : FloatArray
        Validated controls, each with shape ``(size,)``.

    Raises
    ------
    ValueError
        A control has another number of entries, or an entry is not finite and positive.
    """
    steps = expand_row(relative_step, size, name="relative_step")
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0.0):
        raise ValueError(
            "relative_step must be finite and positive: one scalar or one value per variable."
        )
    typical = expand_row(typical_x, size, name="typical_x")
    if not np.all(np.isfinite(typical)) or np.any(typical <= 0.0):
        raise ValueError(
            "typical_x must be finite and positive: one scalar or one value per variable."
        )
    return steps, typical


def _stencil(
    point: FloatArray,
    index: int,
    relative_step: float,
    typical_x: float,
    bounds: Bounds | None,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Return bounded three-point probe offsets, nominal unit weights, and the step.

    The function returns the probes, weights, and step for one design coordinate. The caller has
    validated ``relative_step`` and ``typical_x``. The step is
    h = relative_step * max(abs(x_i), typical_x). An interior coordinate uses the nominal offsets
    (-1, 0, 1) in units of h. Near a bound, the offsets (0, 1, 2) or (-2, -1, 0) use the available
    side, and h shrinks to at most half the available span. When neither side holds the central
    stencil, as in an interval narrower than 2 h, the function uses the side with more room.
    Ties use the upper side. Otherwise a design at the upper bound of such an interval would get
    a step of zero. A fixed coordinate returns zero weights and step zero, because no independent
    movement is allowed.

    The probes are the rounded float64 values of ``x_i + o * h``. The weights belong to the
    nominal offsets o, so they stay the textbook values. The weighted sum is a derivative only
    if the rounded probes lie at their nominal offsets. The represented offset
    ``(probe - x_i) / h`` must therefore differ from o by at most ``max(1e-6 * |o|,
    32 * spacing(max |o|))``. A step near the rounding scale of ``x_i`` fails this test.

    A stencil is the set of probe offsets and weights used for one derivative.
    The module docstring states the supported domain and its ValueError signals.

    Parameters
    ----------
    point : FloatArray
        Finite design vector, shape (n_variables,), inside ``bounds``.
    index : int
        Coordinate to differentiate, in ``[0, n_variables)``.
    relative_step : float
        Validated positive finite relative step of this coordinate.
    typical_x : float
        Validated positive finite typical magnitude of this coordinate.
    bounds : Bounds | None
        Design bounds that every probe must respect, or None for no bounds.

    Returns
    -------
    offsets : FloatArray
        Probe offsets from ``point[index]``, shape (3,), after float64 rounding of the probes.
        A fixed coordinate returns one zero offset, shape (1,).
    first_weights : FloatArray
        Nominal unit weights w: ``sum(w * (f - f0)) / h`` is the first derivative.
    second_weights : FloatArray
        Nominal unit weights v: ``sum(v * (f - f0)) / h / h`` is the second derivative.
    step : float
        The step h, positive; zero for a fixed coordinate.

    Raises
    ------
    ValueError
        The point lies outside the bounds, three distinct finite probes do not fit, or rounding
        moves a probe from its nominal offset.
    """
    step = relative_step * max(abs(float(point[index])), typical_x)
    lower = -np.inf if bounds is None else float(bounds.lower[index] - point[index])
    upper = np.inf if bounds is None else float(bounds.upper[index] - point[index])
    if lower > 0.0 or upper < 0.0:
        raise ValueError("point must lie inside bounds.")
    if lower == upper:
        return np.zeros(1), np.zeros(1), np.zeros(1), 0.0
    # Central probes need h on both sides; else half the span keeps one-sided probes in the box.
    if lower <= -step and upper >= step:
        nominal, first, second = _CENTRAL_STENCIL
    elif upper >= -lower:
        step = min(step, upper / 2.0)
        nominal, first, second = _FORWARD_STENCIL
    else:
        step = min(step, -lower / 2.0)
        nominal, first, second = _BACKWARD_STENCIL
    probes = point[index] + nominal * step
    # Local domain check: a box narrower than the stencil cannot hold three distinct probes.
    if not np.all(np.isfinite(probes)) or np.unique(probes).size != 3:
        raise ValueError(
            f"relative_step={relative_step:.3g} cannot place three distinct finite probes for "
            f"design variable {index} at {float(point[index]):.17g} inside its bounds. A box or "
            "step narrower than the float64 spacing, or a probe beyond the float64 range, is "
            "outside the supported domain."
        )
    # Local domain check: the nominal weights apply only at the nominal probe offsets.
    represented = (probes - point[index]) / step
    tolerance = np.maximum(1e-6 * np.abs(nominal), 32.0 * np.spacing(np.max(np.abs(nominal))))
    if not np.all(np.isfinite(represented)) or np.any(np.abs(represented - nominal) > tolerance):
        raise ValueError(
            f"relative_step={relative_step:.3g} gives step h={step:.3g} for design variable "
            f"{index} at {float(point[index]):.17g}; float64 rounding changes a probe offset by "
            "more than a relative 1e-6, so the nominal weights do not apply. Choose a larger "
            "representable step or rescale the coordinate."
        )
    return probes - point[index], first.copy(), second.copy(), float(step)


def finite_difference_gradient(
    function: Callable[[FloatArray], float],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_GRADIENT_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
) -> FloatArray:
    """Approximate the gradient of a scalar function within its design domain.

    The function returns one derivative per design coordinate for a finite scalar objective.
    It uses central three-point weights inside bounds and one-sided weights near an endpoint.
    A fixed coordinate contributes zero because no independent movement is allowed.
    The function evaluates the objective once at ``point``, or not at all when ``value_at_point``
    is supplied. Then it evaluates the objective twice for each coordinate that is not fixed.

    A stencil is a set of probe positions and derivative weights.
    Central probes use both sides of the point.
    One-sided probes use the side permitted by the bounds.
    The weights differentiate a polynomial fitted through nearby callback values.
    The method assumes local smoothness at the probe scale. Smaller steps reduce truncation
    error, but they amplify floating-point rounding and callback noise. A smaller step is
    therefore not always more accurate. The default step ``cbrt(eps)`` balances the
    truncation error ``O(h**2)`` of the three-point formulas against the rounding error
    ``O(eps / h)``.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Finite scalar objective callback evaluated at one design vector.
    point : object
        Design point to evaluate.
    relative_step : float | FloatArray
        Positive finite perturbation scale, one scalar or one value per variable; default
        ``cbrt(eps)``, about ``6.1e-6``. Coordinate i starts with step
        ``relative_step[i] * max(abs(point[i]), typical_x[i])``. Near a bound, the function reduces
        the step to fit two one-sided offsets in the available span. Three distinct finite
        probe coordinates must be representable for each nonfixed variable.
    typical_x : float | FloatArray
        Positive finite typical coordinate magnitude, one scalar or one value per variable;
        default ``1.0``. It sets the step scale where ``abs(point[i])`` is smaller.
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
    jacobian = finite_difference_jacobian(
        lambda value: np.atleast_1d(_finite_scalar(function(value))),
        evaluation_point,
        relative_step=relative_step,
        typical_x=typical_x,
        bounds=bounds,
        value_at_point=None
        if value_at_point is None
        else np.atleast_1d(_finite_scalar(value_at_point)),
    )
    return np.asarray(jacobian[0], dtype=np.float64)


def finite_difference_jacobian(
    function: Callable[[FloatArray], FloatArray],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_GRADIENT_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: object | None = None,
) -> FloatArray:
    """Approximate a Jacobian within the design domain, with outputs in rows.

    The function returns output derivatives in rows and design coordinate derivatives in columns.
    It approximates each derivative with polynomial weights from bounded three-point probes.
    It evaluates the callback once at ``point``, or not at all when ``value_at_point`` is
    supplied. Then it evaluates the callback twice for each design coordinate that is not fixed.
    A one-sided stencil also has a probe at ``point``; it reuses that value instead of a second
    callback.
    Column i is ``sum(w * (f - f0)) / h_i`` with the nominal unit weights w.

    A stencil is a set of probe positions and derivative weights.
    Central probes use both sides of the point.
    One-sided probes use the side permitted by the bounds.
    The weights differentiate a polynomial fitted through nearby callback values.
    The method assumes local smoothness at the probe scale. Smaller steps reduce truncation
    error, but they amplify floating-point rounding and callback noise. A smaller step is
    therefore not always more accurate. The default step ``cbrt(eps)`` balances the
    truncation error ``O(h**2)`` of the three-point formulas against the rounding error
    ``O(eps / h)``.

    Parameters
    ----------
    function : Callable[[FloatArray], FloatArray]
        Scalar- or vector-valued callback to differentiate or evaluate.
    point : object
        Design point to evaluate.
    relative_step : float | FloatArray
        Positive finite perturbation scale, one scalar or one value per variable; default
        ``cbrt(eps)``, about ``6.1e-6``. Coordinate i starts with step
        ``relative_step[i] * max(abs(point[i]), typical_x[i])``. Near a bound, the function reduces
        the step to fit two one-sided offsets in the available span. Three distinct finite
        probe coordinates must be representable for each nonfixed variable.
    typical_x : float | FloatArray
        Positive finite typical coordinate magnitude, one scalar or one value per variable;
        default ``1.0``. It sets the step scale where ``abs(point[i])`` is smaller.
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
    steps, typical = _coordinate_controls(relative_step, typical_x, evaluation_point.size)
    if not np.all(np.isfinite(evaluation_point)):
        raise ValueError("point must contain finite values.")
    _validate_domain(evaluation_point, bounds)
    stencils = [
        _stencil(evaluation_point, index, float(steps[index]), float(typical[index]), bounds)
        for index in range(evaluation_point.size)
    ]
    initial = _finite_vector(
        function(evaluation_point) if value_at_point is None else value_at_point
    )
    jacobian = np.zeros((initial.size, evaluation_point.size), dtype=np.float64)
    for index in range(evaluation_point.size):
        offsets, weights, _, step = stencils[index]
        if step == 0.0:
            # A fixed coordinate keeps a zero derivative.
            continue
        weighted_sum = np.zeros(initial.size, dtype=np.float64)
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
                    weighted_sum += weight * (values - initial)
        # Divide after the summation, so no product of steps is formed.
        with np.errstate(over="ignore", invalid="ignore"):
            jacobian[:, index] = weighted_sum / step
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
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_HESSIAN_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
) -> FloatArray:
    """Approximate a symmetric Hessian within the design domain.

    The function returns a symmetric matrix of second derivatives for a finite scalar objective.
    It uses second derivative weights for diagonal entries and products of first derivative
    weights for mixed entries. It evaluates the objective once at ``point``, or not at all when
    ``value_at_point`` is supplied. A diagonal entry is ``sum(v * (f - f0)) / h_i / h_i``. A
    mixed entry is
    ``sum(w_i * w_j * (f - f0)) / min(h_i, h_j) / max(h_i, h_j)``; division by the smaller step
    first keeps a large step from removing the entry by underflow.

    A stencil is a set of probe positions and derivative weights.
    Central probes use both sides of the point.
    One-sided probes use the side permitted by the bounds.
    The weights differentiate a polynomial fitted through nearby callback values.
    The method assumes local smoothness at the probe scale. Smaller steps reduce truncation
    error, but they amplify floating-point rounding and callback noise. A smaller step is
    therefore not always more accurate. The default step ``1e-4`` balances the truncation
    error ``O(h**2)`` of a second difference against its rounding error ``O(eps / h**2)``.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Finite scalar objective callback evaluated at one design vector.
    point : object
        Design point to evaluate.
    relative_step : float | FloatArray
        Positive finite perturbation scale, one scalar or one value per variable; default
        ``1e-4``. Coordinate i starts with step
        ``relative_step[i] * max(abs(point[i]), typical_x[i])``. Near a bound, the function reduces
        the step to fit two one-sided offsets in the available span. Three distinct finite
        probe coordinates must be representable for each nonfixed variable.
    typical_x : float | FloatArray
        Positive finite typical coordinate magnitude, one scalar or one value per variable;
        default ``1.0``. It sets the step scale where ``abs(point[i])`` is smaller.
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.
    value_at_point : float | None
        Finite ``function(point)`` when the caller already has it, for example the current
        objective value of a solver. The function then makes no callback at ``point``. The value
        must equal ``function(point)``; a different value gives a wrong Hessian. None evaluates
        the function at ``point``.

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

    _, hessian = _second_order_sweep(
        function, point, relative_step, typical_x, bounds, value_at_point
    )
    _require_finite_hessian(hessian)
    return hessian


def finite_difference_gradient_and_hessian(
    function: Callable[[FloatArray], float],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_HESSIAN_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Approximate the gradient and the Hessian from the probes of one Hessian stencil.

    The function returns the gradient and the symmetric Hessian of a finite scalar objective. The
    diagonal probes of the Hessian stencil are the probes of a gradient stencil with the same
    step, so the first-derivative weights give the gradient from those values. The gradient
    therefore costs no callback beyond the Hessian. It equals
    :func:`finite_difference_gradient` with the same ``relative_step``, ``typical_x``, and
    ``bounds``, up to rounding.

    The probes, weights, and domain rules are those of :func:`finite_difference_hessian`. The
    gradient uses the Hessian step, ``1e-4`` by default. Its three-point truncation error,
    ``O(h**2)``, is then larger than with the gradient default ``cbrt(eps)``.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Finite scalar objective callback evaluated at one design vector.
    point : object
        Design point to evaluate.
    relative_step : float | FloatArray
        Positive finite relative step of both derivatives, one scalar or one value per
        variable; default ``1e-4``.
    typical_x : float | FloatArray
        Positive finite typical coordinate magnitude, one scalar or one value per variable;
        default ``1.0``.
    bounds : Bounds | None
        Optional callback domain. Endpoints use one-sided stencils and fixed
        coordinates have zero derivatives.
    value_at_point : float | None
        Finite ``function(point)`` when the caller already has it. The function then makes no
        callback at ``point``. None evaluates the function at ``point``.

    Returns
    -------
    gradient : FloatArray
        Gradient vector, shape ``(n_variables,)``.
    hessian : FloatArray
        Symmetric Hessian, shape ``(n_variables, n_variables)``.

    Raises
    ------
    ValueError
        If an input or callback output is invalid, the stencil is outside the supported
        numeric domain, or a derivative is not finite. The module docstring states the domain.
    """

    gradient, hessian = _second_order_sweep(
        function, point, relative_step, typical_x, bounds, value_at_point
    )
    nonfinite = np.flatnonzero(~np.isfinite(gradient))
    if nonfinite.size:
        raise ValueError(
            "finite-difference derivative of output 0 with respect to design variable "
            f"{int(nonfinite[0])} is not finite; its difference quotient leaves the float64 range."
        )
    _require_finite_hessian(hessian)
    return gradient, hessian


def _second_order_sweep(
    function: Callable[[FloatArray], float],
    point: ArrayLike,
    relative_step: float | FloatArray,
    typical_x: float | FloatArray,
    bounds: Bounds | None,
    value_at_point: float | None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate one bounded Hessian stencil and assemble the gradient and the Hessian.

    The function evaluates the diagonal probes of every coordinate and the mixed probes of every
    coordinate pair. The diagonal probe values give the first derivative with the weights w and
    the second derivative with the weights v. The mixed probe values give the mixed entries. Each
    sum is divided by the steps after the summation.

    The function evaluates each distinct probe design once. A one-sided stencil has a nonzero
    mixed weight at its offset zero, so its mixed probes along another coordinate repeat that
    coordinate's diagonal probes, or the point itself. The repeated design reuses the known
    value. For a deterministic function the Hessian is unchanged.

    Parameters
    ----------
    function : Callable[[FloatArray], float]
        Finite scalar objective callback.
    point : object
        Design point inside ``bounds``.
    relative_step, typical_x : float | FloatArray
        Step controls, one scalar or one value per variable.
    bounds : Bounds | None
        Optional callback domain.
    value_at_point : float | None
        Known ``function(point)``, or None to evaluate it.

    Returns
    -------
    gradient, hessian : FloatArray
        Unchecked gradient, shape ``(n,)``, and symmetric Hessian, shape ``(n, n)``. Entries
        can be infinite after overflow; the public functions check them.

    Raises
    ------
    ValueError
        An input or callback output is invalid, or a stencil is outside the supported domain.
    """
    evaluation_point = as_float_array(point, name="point").reshape(-1)
    steps, typical = _coordinate_controls(relative_step, typical_x, evaluation_point.size)
    if not np.all(np.isfinite(evaluation_point)):
        raise ValueError("point must contain finite values.")
    _validate_domain(evaluation_point, bounds)
    stencils = [
        _stencil(evaluation_point, i, float(steps[i]), float(typical[i]), bounds)
        for i in range(evaluation_point.size)
    ]
    size = evaluation_point.size
    gradient = np.zeros(size)
    hessian = np.zeros((size, size))
    center_value = _finite_scalar(
        function(evaluation_point) if value_at_point is None else value_at_point
    )
    # Values of the designs evaluated so far, keyed by their float64 bytes. Adding 0.0 maps -0.0
    # to 0.0, so equal coordinates give equal keys.
    known_values: dict[bytes, float] = {
        np.ascontiguousarray(evaluation_point + 0.0, dtype=np.float64).tobytes(): center_value
    }

    def probe(trial: FloatArray) -> float:
        """Evaluate one distinct probe once; clipping removes a last-bit rounding past a bound.

        Parameters
        ----------
        trial : FloatArray
            Finite design vector with shape (n_variables,) from the current difference stencil.

        Returns
        -------
        float
            Finite scalar callback value. A cached value serves an identical clipped design.
        """
        design = trial if bounds is None else bounds.clip(trial)[0]
        key = np.ascontiguousarray(design + 0.0, dtype=np.float64).tobytes()
        if key not in known_values:
            known_values[key] = _finite_scalar(function(design))
        return known_values[key]

    # Overflow gives a derivative that is not finite; the public functions report it.
    with np.errstate(over="ignore", invalid="ignore"):
        for i, (offsets, first, second, step) in enumerate(stencils):
            if step == 0.0:
                # A fixed coordinate keeps a zero row and column.
                continue
            first_sum = 0.0
            second_sum = 0.0
            for offset, weight, curvature_weight in zip(offsets, first, second, strict=True):
                # The probe at offset 0 is the point itself; its difference is zero.
                if offset != 0.0:
                    trial = evaluation_point.copy()
                    trial[i] += offset
                    difference = probe(trial) - center_value
                    first_sum += weight * difference
                    second_sum += curvature_weight * difference
            gradient[i] = first_sum / step
            hessian[i, i] = (second_sum / step) / step
            for j in range(i + 1, size):
                other_offsets, other_first, _, other_step = stencils[j]
                if other_step == 0.0:
                    continue
                mixed_sum = 0.0
                for offset, weight in zip(offsets, first, strict=True):
                    for other_offset, other_weight in zip(other_offsets, other_first, strict=True):
                        if weight * other_weight != 0.0:
                            trial = evaluation_point.copy()
                            trial[i] += offset
                            trial[j] += other_offset
                            mixed_sum += weight * other_weight * (probe(trial) - center_value)
                # Divide by the smaller step first, so a large step cannot remove the entry.
                smaller, larger = sorted((step, other_step))
                hessian[i, j] = (mixed_sum / smaller) / larger
                hessian[j, i] = hessian[i, j]
    return gradient, hessian


def _require_finite_hessian(hessian: FloatArray) -> None:
    """Raise ValueError that names the first Hessian entry that is not finite.

    Parameters
    ----------
    hessian : FloatArray
        Assembled Hessian, shape ``(n, n)``.

    Returns
    -------
    None
        The function returns normally when every entry is finite; otherwise it raises ValueError.

    Raises
    ------
    ValueError
        An entry is NaN or infinite after its difference quotient left the float64 range.
    """
    nonfinite = np.argwhere(~np.isfinite(hessian))
    if nonfinite.size:
        row, column = (int(position) for position in nonfinite[0])
        raise ValueError(
            f"finite-difference Hessian entry ({row}, {column}) is not finite; "
            "its difference quotient leaves the float64 range."
        )


def _validate_domain(point: FloatArray, bounds: Bounds | None) -> None:
    """Reject incompatible derivative domains before callback evaluation.

    The function requires matching point and bound dimensions and a point inside the bounds.
    It validates the domain before constructing callback probes.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    bounds : Bounds | None
        Design bounds, or None for no bounds.

    Returns
    -------
    None
        The function returns normally when the optional bounds contain the point and match its
        dimension.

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

    The function flattens real finite callback outputs and requires the established output width.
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

    The function requires one finite real callback value.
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


def _validated_curvature_tolerance(value: float) -> float:
    """Return the BFGS curvature tolerance after checking its domain.

    The threshold ``t * norm(s) * norm(y)`` must be a nonnegative finite curvature. A negative
    t would accept negative secant curvature, which makes the updated matrix indefinite.

    Parameters
    ----------
    value : float
        Candidate relative curvature threshold.

    Returns
    -------
    float
        The validated threshold.

    Raises
    ------
    TypeError, ValueError
        The value is not one real number (``_as_real_scalar``). ValueError also when it is
        negative or not finite.
    """
    tolerance = _as_real_scalar(value, name="curvature_tolerance")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("curvature_tolerance must be finite and nonnegative.")
    return tolerance


def bfgs_inverse_update(
    inverse_hessian: object,
    step: object,
    gradient_change: object,
    *,
    curvature_tolerance: float = 1e-12,
) -> tuple[FloatArray, bool]:
    """Apply a guarded BFGS inverse-Hessian update.

    The function updates the inverse Hessian from a displacement and gradient change when
    curvature and arithmetic checks pass. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) formula
    satisfies the inverse secant relation for that step. When a guard fails, the function returns
    an unchanged matrix copy and False.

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
        Finite nonnegative relative secant-curvature threshold t; default ``1e-12``. The update
        requires ``s.T @ y > t * norm(s) * norm(y)`` for displacement s and gradient change y.
        This relative guard rejects insufficient positive curvature
        and nearly orthogonal secant data.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetric updated inverse Hessian and an application flag. When
        curvature or finiteness checks fail, the returned matrix is an
        unchanged copy and the flag is ``False``.

    Raises
    ------
    ValueError
        ``curvature_tolerance`` is negative or not finite.

    Notes
    -----
    Rounding makes the computed update slightly unsymmetric, so the function returns
    ``0.5 * H + 0.5 * H.T``. Halving before the addition keeps every finite entry finite;
    ``0.5 * (H + H.T)`` can overflow at entries near the float64 maximum. The finiteness test
    follows the symmetrization, so ``True`` always comes with a finite matrix. An update that
    leaves the float64 range is skipped like an update with too little curvature, and the run
    keeps a finite positive definite matrix.
    """

    curvature_tolerance = _validated_curvature_tolerance(curvature_tolerance)
    matrix = as_float_array(inverse_hessian, name="inverse_hessian")
    step_vector = as_float_array(step, name="step").reshape(-1)
    gradient_difference = as_float_array(gradient_change, name="gradient_change").reshape(-1)
    curvature = float(gradient_difference @ step_vector)
    scale = np.linalg.norm(gradient_difference) * np.linalg.norm(step_vector)
    if not np.isfinite(curvature) or curvature <= curvature_tolerance * scale:
        return matrix.copy(), False
    inverse_curvature = 1.0 / curvature
    identity = np.eye(step_vector.size)
    # Overflow gives a matrix that is not finite; the check below skips the update.
    with np.errstate(over="ignore", invalid="ignore"):
        left = identity - inverse_curvature * np.outer(step_vector, gradient_difference)
        updated = left @ matrix @ left.T + inverse_curvature * np.outer(step_vector, step_vector)
        symmetric = 0.5 * updated + 0.5 * updated.T
    if not np.all(np.isfinite(symmetric)):
        return matrix.copy(), False
    return symmetric, True


@dataclass(frozen=True, slots=True, kw_only=True)
class BfgsUpdateRecord:
    """Describe one Powell-damped BFGS update of a Hessian approximation.

    :func:`damped_bfgs_hessian_update` returns this record with the updated matrix. Sequential
    quadratic programming (SQP) keeps it in each iteration record, so a reader can see when a
    step had too little curvature and how strongly the update was damped.

    Attributes
    ----------
    skipped : bool
        True when the update was not applied: the design change is zero, or the model curvature
        ``s.T @ B @ s`` is not positive. The matrix is then returned unchanged.
    damping : float
        Powell damping factor theta in ``(0, 1]``. One means the plain BFGS update; a smaller
        value means that the step had less than ``0.2`` times the model curvature. One for a
        skipped update.
    curvature : float
        Secant curvature ``s.T @ y`` of the step, before damping.
    model_curvature : float
        Model curvature ``s.T @ B @ s`` of the current matrix along the step.
    """

    skipped: bool
    damping: float
    curvature: float
    model_curvature: float


def damped_bfgs_hessian_update(
    hessian: object,
    step: object,
    gradient_change: object,
) -> tuple[FloatArray, BfgsUpdateRecord]:
    """Apply one Powell-damped BFGS update to a direct Hessian approximation.

    The function updates the symmetric positive definite matrix B with the design change s and the
    gradient change y of one step. It returns the updated matrix and a
    :class:`BfgsUpdateRecord`. If s is zero, or ``s.T @ B @ s`` is not positive, it returns an
    unchanged copy with ``skipped=True``. Otherwise it always applies the update: a step with too
    little or negative curvature is damped, not skipped. BFGS means
    Broyden-Fletcher-Goldfarb-Shanno. Sequential quadratic programming uses this update.

    Parameters
    ----------
    hessian : object
        Current Hessian approximation B, a symmetric positive definite real matrix of shape
        ``(n, n)``.
    step : object
        Design change ``s = x_next - x_current``, n real values.
    gradient_change : object
        Gradient change y of the approximated function, n real values. For a Lagrangian
        Hessian, use ``y = grad_L(x_next, lambda_next) - grad_L(x_current, lambda_next)``: both
        gradients with the newest multipliers.

    Returns
    -------
    tuple[FloatArray, BfgsUpdateRecord]
        Updated symmetric positive definite matrix of shape ``(n, n)`` (an unchanged copy when
        skipped), and the update record.

    Raises
    ------
    FloatingPointError
        The updated matrix is not finite.

    Notes
    -----
    The secant condition ``B_new @ s = y`` asks the new matrix to map the design change to the
    gradient change, which estimates curvature from two designs. The BFGS rank-two update
    ``B - (B s)(B s).T / (s.T B s) + y y.T / (s.T y)`` satisfies it and keeps B positive
    definite when ``s.T @ y > 0``. A Lagrangian has negative curvature along some directions of
    a nonconvex problem, so ``s.T @ y`` can be zero or negative. Powell damping replaces y with
    ``r = theta * y + (1 - theta) * B s``. Here ``theta = 1`` when ``s.T y >= 0.2 * s.T B s``,
    and ``theta = 0.8 * s.T B s / (s.T B s - s.T y)`` otherwise.
    Then ``s.T @ r >= 0.2 * s.T B s > 0``, so the update stays positive definite. Also
    ``r = y`` (the plain BFGS update) whenever the curvature is sufficient. The damped matrix
    satisfies ``B_new @ s = r`` instead of ``B_new @ s = y``. This is the tradeoff: a positive
    definite model that still uses the information of a negative-curvature step, at the cost
    of an inexact secant condition on such steps. Skipping such a step would leave the model
    stale. The function returns ``0.5 * B + 0.5 * B.T``. The formulas use plain floating-point
    arithmetic (Nocedal and Wright, Numerical Optimization, Procedure 18.2; Powell, 1978).

    Examples
    --------
    >>> import numpy as np
    >>> matrix, record = damped_bfgs_hessian_update(np.eye(2), [1.0, 0.0], [-1.0, 0.0])
    >>> np.allclose(matrix, np.diag([0.2, 1.0]))
    True
    >>> record.skipped, round(record.damping, 6)
    (False, 0.4)
    """

    matrix = as_float_array(hessian, name="hessian")
    step_vector = as_float_array(step, name="step").reshape(-1)
    gradient_difference = as_float_array(gradient_change, name="gradient_change").reshape(-1)
    # Plain arithmetic: values outside the float64 range give a nonfinite matrix, which the
    # check at the end reports.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        hessian_step = matrix @ step_vector
        model_curvature = float(step_vector @ hessian_step)
        curvature = float(step_vector @ gradient_difference)
    if not np.any(step_vector) or not model_curvature > 0.0:
        return matrix.copy(), BfgsUpdateRecord(
            skipped=True, damping=1.0, curvature=curvature, model_curvature=model_curvature
        )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Damp the gradient change so that the updated curvature s.T @ r stays positive.
        damping = 1.0
        if curvature < 0.2 * model_curvature:
            damping = 0.8 * model_curvature / (model_curvature - curvature)
        damped_change = damping * gradient_difference + (1.0 - damping) * hessian_step

        # Apply the rank-two BFGS update with the damped gradient change.
        updated = (
            matrix
            - np.outer(hessian_step, hessian_step) / model_curvature
            + np.outer(damped_change, damped_change) / float(step_vector @ damped_change)
        )
        symmetric = 0.5 * updated + 0.5 * updated.T
    if not np.all(np.isfinite(symmetric)):
        raise FloatingPointError(
            "The damped BFGS update produced a nonfinite Hessian approximation."
        )
    return symmetric, BfgsUpdateRecord(
        skipped=False, damping=damping, curvature=curvature, model_curvature=model_curvature
    )


def is_negligible_step(step: object, reference: object) -> tuple[bool, float, FloatArray]:
    """Classify a step as negligible when no coordinate moves beyond its rounding scale.

    The function returns True when every step coordinate is within its own tolerance. For
    coordinate i the tolerance is ``10 * spacing(max_j |reference[j, i]|)``, where ``spacing(a)``
    is the gap from ``a`` to the next larger float64 value. An empty reference uses
    ``10 * spacing(0)``. SLP and SQP pass the current and the candidate design as the two
    reference rows.

    A step that the floating-point design can represent is real motion, however small. Only a
    step within a few units in the last place of the coordinate cannot change the stored
    design, so only such a step is negligible. Each coordinate keeps its own scale, so a large
    coordinate cannot hide the motion of a small one.

    Parameters
    ----------
    step : object
        Candidate design displacement or line-search step, shape ``(n_variables,)``.
    reference : object
        Reference designs that set the rounding scale: one ``(n_variables,)`` vector or
        ``(n_reference, n_variables)`` rows.

    Returns
    -------
    tuple[bool, float, FloatArray]
        Negligibility decision, Euclidean step norm, and the per-coordinate tolerance with
        shape ``(n_variables,)``, in that order.

    Raises
    ------
    ValueError
        The reference rows do not have one column per step coordinate.
    """

    delta = as_float_array(step, name="step").reshape(-1)
    rows = as_float_array(reference, name="reference")
    if rows.ndim == 1 and rows.size == delta.size:
        rows = rows.reshape(1, -1)
    elif rows.size == 0:
        rows = np.zeros((0, delta.size))
    if rows.ndim != 2 or rows.shape[1] != delta.size:
        raise ValueError("reference must hold rows with one value per step coordinate.")
    scale = np.max(np.abs(rows), axis=0, initial=0.0)
    tolerance = 10.0 * np.spacing(scale)
    norm = float(np.linalg.norm(delta))
    return bool(np.all(np.abs(delta) <= tolerance)), norm, tolerance
