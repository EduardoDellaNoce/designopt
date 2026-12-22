# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Finite-difference derivatives inside bounds and quasi-Newton updates of Hessian approximations.

Finite differences. A finite difference estimates a derivative from callback values at
probe designs near the point. A stencil is the set of probe offsets, in units of the step
h, and their weights for one derivative. The weights differentiate the polynomial through
the probe values. The three-point first-derivative weights w satisfy ``sum(w) = 0``,
``sum(w * o) = 1``, and ``sum(w * o**2) = 0`` for the offsets o. The second-derivative
weights v satisfy ``sum(v) = 0``, ``sum(v * o) = 0``, and ``sum(v * o**2) = 2``. These
moment equations make the weights exact for every quadratic polynomial.

- An interior coordinate uses the central offsets (-1, 0, 1).
- Near a bound, the one-sided offsets (0, 1, 2) or (-2, -1, 0) keep every probe inside the
  box, and h shrinks to fit the available span.
- The two-point stencil, (0, 1) or (-1, 0), needs one probe per coordinate instead of two.
- A fixed coordinate (equal bounds) cannot move, so its derivative is zero.

The method assumes that the callback is smooth at the probe scale. Coordinate i uses the
relative step ``h_i = relative_step_i * max(abs(x_i), typical_x_i)``, or, in
:class:`DerivativePolicy`, optionally an absolute step. ``typical_x`` sets the scale near
``x_i = 0``, where ``abs(x_i)`` gives none (Dennis and Schnabel). A smaller step reduces the
truncation error of the formula, but the difference quotient amplifies the rounding error
of the callback values, and any callback noise, by 1 / h. So a smaller step is not always
more accurate. The two errors balance at these steps, with eps the float64 machine
epsilon:

============================  ================  ==============  ==================
Formula                       Truncation error  Rounding error  Balance
============================  ================  ==============  ==================
two-point first               O(h)              O(eps / h)      h = eps**(1/2)
three-point first             O(h**2)           O(eps / h)      h = eps**(1/3)
central three-point second    O(h**2)           O(eps / h**2)   h = eps**(1/4)
one-sided three-point second  O(h)              O(eps / h**2)   h = eps**(1/3)
============================  ================  ==============  ==================

The step constants :data:`DEFAULT_GRADIENT_STEP`, :data:`TWO_POINT_GRADIENT_STEP`, and
:data:`DEFAULT_HESSIAN_STEP` follow this table. No step adapts to the noise level of a
callback.

Arithmetic and supported domain. The weighted sum of value differences,
``sum(w * (f - f0))`` with f0 the value at the point, is divided by h after the summation:
once for a first derivative, twice for a second derivative, and for a mixed entry first by
the smaller and then by the larger of the two steps. No h**2 is formed, so a step whose
square is not a normal float64 number stays usable. The sums are not rescaled when they
leave the float64 range. The functions support ordinary engineering magnitudes in double
precision. A stencil raises ValueError that names the step control and the design variable
in two cases:

- its distinct finite probes do not fit inside the bounds, for example in a box one
  float64 spacing wide;
- float64 rounding moves a probe from its nominal offset o by more than
  ``max(1e-6 * abs(o), 32 * spacing(max abs(o)))`` in units of h, for example for a step
  near the rounding scale of the coordinate. The nominal weights then do not describe the
  evaluated points.

A derivative that is not finite raises ValueError that names its entry.

Hessian-vector products. The derivative of the gradient along a vector v is H v,
where H is the Hessian. Differencing gradients along v estimates this product without
forming H. Near bounds, a common step must fit every moving coordinate. Clipping each
coordinate separately would differentiate along a different direction. At a corner
neither v nor -v may enter the box. An analytic product can still give the curvature.

Quasi-Newton updates. A quasi-Newton method approximates the Hessian, or its inverse, and
updates the approximation from the step s and the gradient change y of each iteration. The
Broyden-Fletcher-Goldfarb-Shanno (BFGS) update satisfies the secant condition
``B_new @ s = y``, or ``H_new @ y = s`` for the inverse H, so the new matrix maps the step
to the observed gradient change. It keeps the matrix positive definite when the curvature
``s @ y`` is positive.

- :func:`bfgs_inverse_update` and :func:`dfp_inverse_update` skip pairs with too little curvature.
  The Davidon-Fletcher-Powell (DFP) update removes the old response to y before adding the
  observed step s. With ``v = H @ y``, it gives
  ``H_new = H - outer(v, v) / (y @ v) + outer(s, s) / (y @ s)``.
  The first two terms together map y to zero. The last term maps y to s.
  For symmetric positive definite H, the first two terms also equal ``P @ H @ P.T``, with
  ``P = I - outer(v, y) / (y @ v)``. This product is positive semidefinite with null space
  spanned by y. Positive curvature makes the sum positive definite.
- :func:`damped_bfgs_hessian_update` instead applies Powell damping. The direct BFGS update
  is ``B - (B s)(B s).T / (s.T B s) + y y.T / (s.T y)``. Damping replaces y in it with
  ``r = theta * y + (1 - theta) * B s``, with ``theta = 1`` when
  ``s.T y >= 0.2 * s.T B s``, and ``theta = 0.8 * s.T B s / (s.T B s - s.T y)`` otherwise.
  Then ``s.T @ r >= 0.2 * s.T B s > 0``, so the update stays positive definite, and
  ``r = y`` whenever the curvature is sufficient. A Lagrangian of a nonconvex problem has
  negative curvature along some directions. Damping still uses the information of such a
  step, at the cost of the inexact secant condition ``B_new @ s = r``. Skipping the step
  would leave the model stale (Nocedal and Wright, Numerical Optimization, Procedure 18.2;
  Powell, 1978).

Examples
--------
A design at the upper bound gets a one-sided stencil, which is exact for a quadratic:

>>> import numpy as np
>>> from designoptpy.point import Bounds
>>> bounds = Bounds(lower=np.zeros(2), upper=np.ones(2))
>>> gradient = finite_difference_gradient(lambda x: float(x @ x), [1.0, 0.5], bounds=bounds)
>>> bool(np.allclose(gradient, [2.0, 1.0]))
True
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import numdiff
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array, expand_row
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import Bounds, _as_real_scalar

DEFAULT_GRADIENT_STEP = float(np.cbrt(np.finfo(np.float64).eps))
"""Default relative step of first derivatives, ``cbrt(eps)``, about ``6.1e-6``.

It balances the errors of the three-point first difference (see the module docstring); the
relative error is then about ``eps**(2/3)``, near ``4e-11``.
"""

TWO_POINT_GRADIENT_STEP = float(np.sqrt(np.finfo(np.float64).eps))
"""Matching relative step of the two-point first difference, ``sqrt(eps)``, about ``1.5e-8``.

It balances the errors of the two-point first difference; the relative error is then about
``1e-8``.
"""

FirstDerivativeStencil = Literal["three-point", "two-point"]
"""First-derivative stencil of the gradient and Jacobian functions."""

HessianVectorFunction = Callable[[FloatArray, FloatArray], FloatArray]
"""Analytic product ``(point, vector) -> Hessian(point) @ vector`` of the solver scalar.

The inputs are copies of shape (n_variables,). Return a finite vector of that shape.
"""

InverseUpdateForm = Literal["product", "rank-two"]
"""Arithmetic form of the inverse-Hessian updates, ``"product"`` or ``"rank-two"``."""

BfgsSkipReason = Literal["no-change", "curvature", "nonfinite"]
"""Reason why a BFGS inverse update was skipped; see ``BfgsInverseUpdateRecord.skip_reason``."""

DEFAULT_HESSIAN_STEP = 1e-4
"""Default relative step of second derivatives, ``1e-4``.

It is near the balance ``eps**(1/4)``, about ``1.2e-4``, of the central three-point second
difference; the relative error is then about ``1e-8``.
"""


def _stencil_table(
    offsets: list[float], first: list[float], second: list[float]
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return one read-only nominal stencil: offsets, weights, and offset tolerances.

    The tolerance of offset o is the largest accepted rounding shift (see the module
    docstring). It depends only on the nominal offsets, so the table stores it once.

    Parameters
    ----------
    offsets : list[float]
        Nominal probe offsets in units of h, in ascending order.
    first, second : list[float]
        Nominal first- and second-derivative weights, one per offset. The second list is empty
        for a two-point stencil.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Read-only offsets, first weights, second weights, and tolerances.
    """
    nominal = np.array(offsets)
    tolerance = np.maximum(1e-6 * np.abs(nominal), 32.0 * np.spacing(np.max(np.abs(nominal))))
    table = (nominal, np.array(first), np.array(second), tolerance)
    for array in table:
        array.setflags(write=False)
    return table


# Nominal three-point stencils: offsets in units of h, and the unit weights that satisfy the
# moment equations of the module docstring. A derivative is sum(w * (f - f0)) / h or
# sum(v * (f - f0)) / h / h, where f0 is the value at the point.
_CENTRAL_STENCIL = _stencil_table([-1.0, 0.0, 1.0], [-0.5, 0.0, 0.5], [1.0, -2.0, 1.0])
_FORWARD_STENCIL = _stencil_table([0.0, 1.0, 2.0], [-1.5, 2.0, -0.5], [1.0, -2.0, 1.0])
_BACKWARD_STENCIL = _stencil_table([-2.0, -1.0, 0.0], [0.5, -2.0, 1.5], [1.0, -2.0, 1.0])
# Two-point first differences: one probe beside the point, weights (-1, 1). They have no
# second-derivative weights, so they serve only the gradient and Jacobian functions.
_FORWARD_TWO_POINT_STENCIL = _stencil_table([0.0, 1.0], [-1.0, 1.0], [])
_BACKWARD_TWO_POINT_STENCIL = _stencil_table([-1.0, 0.0], [-1.0, 1.0], [])


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DerivativePolicy(ImmutableArrayRecord):
    """Finite-difference steps and stencils of the constrained point solvers.

    Sequential linear programming (SLP), sequential quadratic programming (SQP), the method of
    moving asymptotes (MMA), and the penalty method take this policy in their options, and so
    does the stationarity check of the SciPy adapters. The solvers differentiate the
    objective, the constraint residuals, and the SQP Hessian with it. The module docstring
    explains the stencils and the choice of step.

    Attributes
    ----------
    gradient_step, jacobian_step : float, default=cbrt(eps)
        Positive finite scalar steps of the objective gradient and the constraint Jacobian. The
        default, :data:`DEFAULT_GRADIENT_STEP`, fits the three-point stencil. Match the step to
        another stencil.
    hessian_step : float, default=1e-4
        Positive finite scalar step of the numerical SQP Hessian (:data:`DEFAULT_HESSIAN_STEP`).
        The gradient default would give a second-difference rounding error near ``6e-6``.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Stencil of the finite-difference gradients and Jacobians of each SLP, SQP, and MMA
        iteration. ``"two-point"`` uses one one-sided probe per free coordinate instead of two,
        so a derivative costs about half the rows. Tradeoff: the
        truncation error grows from O(h**2) to O(h). Set the steps to
        :data:`TWO_POINT_GRADIENT_STEP` for a relative error near ``1e-8``; the default step
        gives about ``6e-6``. The stationarity tests then use the less accurate derivative, so
        iterates, counts, and statuses near a tolerance can change. The final stationarity
        check keeps the three-point stencil.
    gradient_relative_points, jacobian_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal stencils. At least two distinct integers select a general stencil of
        :func:`designoptpy.core.numdiff.gradient` for the gradient or the Jacobian of each SLP, SQP,
        and MMA iteration, with the policy step, step mode, ``typical_x``, row cap, the problem
        bounds, and the known value at the design. Near a bound the stencil shifts and its step
        shrinks. The final stationarity check keeps the three-point stencil. Tradeoff: a wider
        stencil costs more rows per derivative, and its step should match it; for example the
        five-point central stencil ``(-2, -1, 0, 1, 2)`` balances its errors near ``eps**(1/5)``.
    hessian_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal Hessian stencil. At least three distinct integers select a general
        stencil of :func:`designoptpy.core.numdiff.hessian` for the numerical SQP Hessian, with
        ``hessian_step``, the step mode, ``typical_x``, the row cap, the problem bounds, and the
        known center value when ``SqpOptions.reuse_observations`` is True. Tradeoff: a stencil of k
        offsets costs about ``(k - 1)**2`` rows per coordinate pair.
    typical_x : float | FloatArray, default=1.0
        Positive finite typical magnitude of the design coordinates, one scalar or one value
        per design variable. The default gives the step scale ``max(abs(x_i), 1)``. Only relative
        steps use it. With finite bounds, relative steps, and
        ``typical_x_i >= max(abs(lower_i), abs(upper_i))``, coordinate i uses the constant step
        ``step * typical_x_i`` at every design inside the bounds.
    use_relative_step_size : bool, default=True
        True scales each step by ``max(abs(x_i), typical_x_i)``. False uses the absolute step
        ``step`` at every design, for every derivative of the policy, nominal or general;
        ``typical_x`` is then unused. Tradeoff: an absolute step can round away at a large
        coordinate; the stencil check then raises ValueError.
    evaluation_batch_size : int | None, default=1
        Largest number of probe rows in one callback call, at least 1; 1 sends one probe design
        per call. None sends all probe designs of one sweep in one call: the objective
        gradient, the constraint Jacobian, the SQP Hessian, and the final stationarity check
        then each make one call per sweep and callback, instead of up to two calls per free
        coordinate (about ``2 * n**2`` for a Hessian). An integer k >= 2 cuts each sweep into
        consecutive calls of at most k rows. The derivative is the same for a callback that
        treats its rows independently. Tradeoffs: those of the batch form of
        :func:`finite_difference_jacobian` (a budget stop still reports MAX_EVALUATIONS), and
        lower batch counts. A callback that accepts only one design per call needs 1.
    two_probe_mixed_derivatives : bool, default=False
        False estimates each mixed entry of the SQP Hessian with four corner probes per pair of
        central coordinates. True uses the two-probe mixed formula of
        :func:`finite_difference_hessian`, which states its cost and accuracy tradeoff.
        Iterates, iteration counts, and statuses can then change.

    Raises
    ------
    TypeError
        ``use_relative_step_size`` or ``two_probe_mixed_derivatives`` is not a bool,
        ``evaluation_batch_size`` is not None or an integer, or a stencil offset is a bool or
        not an integer.
    ValueError
        A step is a bool, not real, not finite, not positive, or not a scalar; ``typical_x`` is
        not positive and finite; the stencil name is unknown; ``evaluation_batch_size`` is
        below 1; offsets repeat or are too few; or general offsets are combined with
        ``first_derivative_stencil="two-point"`` or ``two_probe_mixed_derivatives=True``.
    """

    gradient_step: float = DEFAULT_GRADIENT_STEP
    jacobian_step: float = DEFAULT_GRADIENT_STEP
    hessian_step: float = DEFAULT_HESSIAN_STEP
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    jacobian_relative_points: tuple[int, ...] | None = None
    hessian_relative_points: tuple[int, ...] | None = None
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    evaluation_batch_size: int | None = 1
    two_probe_mixed_derivatives: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""

        for name in ("gradient_step", "jacobian_step", "hessian_step"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a positive finite real scalar")
            array = as_float_array(value, name=name, ndim=0)
            if not np.isfinite(array) or array <= 0.0:
                raise ValueError(f"{name} must be a positive finite real scalar")
            object.__setattr__(self, name, float(array))
        for name in ("use_relative_step_size", "two_probe_mixed_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        object.__setattr__(
            self, "typical_x", _positive_coordinate_control(self.typical_x, "typical_x")
        )
        for name, minimum in (
            ("gradient_relative_points", 2),
            ("jacobian_relative_points", 2),
            ("hessian_relative_points", 3),
        ):
            object.__setattr__(self, name, _relative_points(getattr(self, name), name, minimum))
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        for name in ("gradient_relative_points", "jacobian_relative_points"):
            if getattr(self, name) is not None and self.first_derivative_stencil == "two-point":
                raise ValueError(f'{name} conflicts with first_derivative_stencil="two-point".')
        if self.hessian_relative_points is not None and self.two_probe_mixed_derivatives:
            raise ValueError(
                "hessian_relative_points conflicts with two_probe_mixed_derivatives=True."
            )
        ImmutableArrayRecord.__post_init__(self)


def _positive_coordinate_control(value: object, name: str) -> float | FloatArray:
    """Validate a positive finite scalar, or a vector with one value per design variable.

    The options record does not know the problem dimension, so the derivative functions check
    the vector length later.

    Parameters
    ----------
    value : object
        Candidate real scalar or one-dimensional array.
    name : str
        Field name for the error messages.

    Returns
    -------
    float | FloatArray
        The scalar as ``float``, or the vector as a float64 array.

    Raises
    ------
    ValueError
        The value is a bool or complex, has more than one axis, is empty, or holds an entry
        that is not finite and positive.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite real scalar or vector.")
    array = as_float_array(value, name=name)
    if array.ndim > 1 or array.size == 0:
        raise ValueError(f"{name} must be a positive finite real scalar or vector.")
    if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must be finite and positive.")
    return float(array) if array.ndim == 0 else array


def _relative_points(value: object, name: str, minimum: int) -> tuple[int, ...] | None:
    """Validate the integer offsets of a general finite-difference stencil.

    Only distinct offsets give a solvable system of moment equations: a first derivative needs
    two, a second derivative three. :mod:`designoptpy.core.numdiff` checks the weights later.

    Parameters
    ----------
    value : object
        None, or a sequence of Python or NumPy integers.
    name : str
        Field name for the error messages.
    minimum : int
        Smallest number of offsets.

    Returns
    -------
    tuple[int, ...] | None
        The offsets as built-in integers in the supplied order, or None.

    Raises
    ------
    TypeError
        The value is not a sequence, or an offset is a bool or not an integer.
    ValueError
        The offsets repeat, or there are fewer than ``minimum``.
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be None or a sequence of integers.")
    offsets = tuple(validate_integer(item, name) for item in value)
    if len(set(offsets)) != len(offsets):
        raise ValueError(f"{name} must hold distinct integers.")
    if len(offsets) < minimum:
        raise ValueError(f"{name} must hold at least {minimum} distinct integers.")
    return offsets


def _evaluation_batch_size(value: object) -> int | None:
    """Validate the row cap per callback call: None, or an integer of at least 1.

    Raises
    ------
    TypeError
        The value is a bool, a float, or another non-integer.
    ValueError
        The value is below 1.
    """
    return None if value is None else validate_integer(value, "evaluation_batch_size", minimum=1)


def _coordinate_controls(
    relative_step: float | FloatArray, typical_x: float | FloatArray, size: int
) -> tuple[FloatArray, FloatArray]:
    """Expand and validate the relative steps and typical magnitudes of every coordinate.

    Parameters
    ----------
    relative_step, typical_x : float | FloatArray
        Scalar controls, or vectors of shape (size,).
    size : int
        Number of design variables.

    Returns
    -------
    steps, typical : FloatArray
        Validated controls, each of shape (size,).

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
    base_step: float,
    typical_x: float,
    bounds: Bounds | None,
    *,
    two_point: bool = False,
    use_relative_step_size: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Return the probe offsets, nominal unit weights, and step of one design coordinate.

    The module docstring gives the stencils, the step rule, and the domain checks. Near a
    bound, h shrinks to at most half the available span. When neither side holds the central
    stencil, as in an interval narrower than 2 h, the function uses the side with more room,
    and the upper side on a tie, so that a design at a bound still gets a positive step. The
    two-point stencil uses (0, 1) when h fits above the point, else (-1, 0) when it fits
    below; otherwise h shrinks to the side with more room, the upper side on a tie.

    Parameters
    ----------
    point : FloatArray
        Finite design vector inside ``bounds``, shape (n_variables,).
    index : int
        Coordinate to differentiate, in ``[0, n_variables)``.
    base_step : float
        Validated positive finite step control of this coordinate: relative, or absolute with
        ``use_relative_step_size=False``.
    typical_x : float
        Validated positive finite typical magnitude of this coordinate.
    bounds : Bounds | None
        Design bounds that every probe must respect, or None.
    two_point : bool
        True returns a two-point first-difference stencil; False (default) a three-point one.
    use_relative_step_size : bool
        True (default) scales ``base_step`` by ``max(abs(x_i), typical_x)``. The error messages
        name ``relative_step`` or ``absolute step`` accordingly.

    Returns
    -------
    offsets : FloatArray
        Probe offsets from ``point[index]`` after float64 rounding of the probes, shape (3,) or
        (2,). A fixed coordinate gives one zero offset, shape (1,).
    first_weights : FloatArray
        Read-only nominal weights w: ``sum(w * (f - f0)) / h`` is the first derivative.
    second_weights : FloatArray
        Read-only nominal weights v: ``sum(v * (f - f0)) / h / h`` is the second derivative.
        Empty for a two-point stencil.
    step : float
        The step h: positive, or zero for a fixed coordinate.

    Raises
    ------
    ValueError
        The point lies outside the bounds, the distinct finite probes do not fit, or rounding
        moves a probe from its nominal offset.
    """
    step = (
        base_step * max(abs(float(point[index])), typical_x)
        if use_relative_step_size
        else base_step
    )
    control = (
        f"relative_step={base_step:.3g}"
        if use_relative_step_size
        else f"absolute step={base_step:.3g}"
    )
    lower = -np.inf if bounds is None else float(bounds.lower[index] - point[index])
    upper = np.inf if bounds is None else float(bounds.upper[index] - point[index])
    if lower > 0.0 or upper < 0.0:
        raise ValueError("point must lie inside bounds.")
    if lower == upper:
        return np.zeros(1), np.zeros(1), np.zeros(1), 0.0
    if two_point:
        # One probe at h beside the point; the upper side first, then the side with more room.
        if upper >= step or upper >= -lower:
            step = min(step, upper)
            nominal, first, second, tolerance = _FORWARD_TWO_POINT_STENCIL
        else:
            step = min(step, -lower)
            nominal, first, second, tolerance = _BACKWARD_TWO_POINT_STENCIL
    # Central probes need h on both sides; else half the span keeps one-sided probes in the box.
    elif lower <= -step and upper >= step:
        nominal, first, second, tolerance = _CENTRAL_STENCIL
    elif upper >= -lower:
        step = min(step, upper / 2.0)
        nominal, first, second, tolerance = _FORWARD_STENCIL
    else:
        step = min(step, -lower / 2.0)
        nominal, first, second, tolerance = _BACKWARD_STENCIL
    probes = point[index] + nominal * step
    # Local domain check: a box narrower than the stencil cannot hold distinct probes. The
    # nominal offsets ascend and h is positive, so the rounded probes never decrease; they are
    # distinct exactly when they increase strictly. A NaN probe fails the comparison too.
    if not np.all(np.isfinite(probes)) or not np.all(probes[1:] > probes[:-1]):
        count = "two" if two_point else "three"
        raise ValueError(
            f"{control} cannot place {count} distinct finite probes for "
            f"design variable {index} at {float(point[index]):.17g} inside its bounds. A box or "
            "step narrower than the float64 spacing, or a probe beyond the float64 range, is "
            "outside the supported domain."
        )
    # Local domain check: the nominal weights apply only at the nominal probe offsets.
    represented = (probes - point[index]) / step
    if not np.all(np.isfinite(represented)) or np.any(np.abs(represented - nominal) > tolerance):
        raise ValueError(
            f"{control} gives step h={step:.3g} for design variable "
            f"{index} at {float(point[index]):.17g}; float64 rounding changes a probe offset by "
            "more than a relative 1e-6, so the nominal weights do not apply. Choose a larger "
            "representable step or rescale the coordinate."
        )
    return probes - point[index], first, second, float(step)


def _probe_design(
    point: FloatArray, moves: tuple[tuple[int, float], ...], bounds: Bounds | None
) -> FloatArray:
    """Return a copy of ``point`` with each listed coordinate moved by its offset.

    The probe equals ``bounds.clip`` of the whole moved design, bit for bit, at a constant cost
    per probe. The caller passes ``point`` after one ``bounds.clip``, so the unmoved
    coordinates already hold their clipped values. The function clips each moved coordinate
    with the comparisons of ``numpy.clip``: a value equal to a bound becomes the bound, so
    ``-0.0`` at the bound ``0.0`` becomes ``0.0``. The clip also removes a last-bit rounding of
    ``x_i + offset`` past a bound.

    Parameters
    ----------
    point : FloatArray
        Design vector after ``bounds.clip``, shape (n_variables,).
    moves : tuple[tuple[int, float], ...]
        Pairs (coordinate, offset); a mixed Hessian probe moves two coordinates.
    bounds : Bounds | None
        Design bounds, or None for no clipping.

    Returns
    -------
    FloatArray
        Probe design, shape (n_variables,).
    """
    design = point.copy()
    for index, offset in moves:
        value = design[index] + offset
        if bounds is not None:
            # The comparisons of numpy.clip: a tie keeps the bound, also its zero sign.
            lower, upper = bounds.lower[index], bounds.upper[index]
            value = value if value > lower else lower
            value = value if value < upper else upper
        design[index] = value
    return design


def _batch_values(
    function: Callable[[FloatArray], ArrayLike], rows: FloatArray, width: int | None
) -> FloatArray:
    """Evaluate all design rows in one callback call and require one finite output row per design.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Batch callback: design rows, shape (n_rows, n_variables), to outputs of shape
        (n_rows, n_outputs), or (n_rows,) for one output.
    rows : FloatArray
        Design rows, shape (n_rows, n_variables), with at least one row.
    width : int | None
        Required output width, or None to accept the width of this call.

    Returns
    -------
    FloatArray
        Finite outputs, shape (n_rows, n_outputs).

    Raises
    ------
    ValueError
        The callback returns another number of rows, another width, or a value that is not
        finite.
    """
    values = as_float_array(function(rows), name="function")
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[0] != rows.shape[0]:
        raise ValueError("function must return one output row per design row in batched mode.")
    if not np.all(np.isfinite(values)) or (width is not None and values.shape[1] != width):
        raise ValueError("function must return finite outputs with a stable width.")
    return values


def _sweep_callback(
    single: Callable[[FloatArray], ArrayLike] | Callable[[FloatArray], float],
    rows: Callable[[FloatArray], ArrayLike] | None,
    evaluation_batch_size: int | None,
) -> tuple[Callable[[FloatArray], ArrayLike] | Callable[[FloatArray], float], bool]:
    """Select the callback form of a nominal sweep for the row cap ``evaluation_batch_size``.

    The nominal sweeps know two forms: one design per call (``batched=False``) and all designs
    in one call (``batched=True``). This function maps the cap onto them.

    Parameters
    ----------
    single : Callable[[FloatArray], ArrayLike] | Callable[[FloatArray], float]
        Callback of one design vector, for example ``ObjectiveEvaluator.scalar``.
    rows : Callable[[FloatArray], ArrayLike] | None
        Callback of design rows, for example ``ObjectiveEvaluator.values``. It can be None only
        with ``evaluation_batch_size=1``.
    evaluation_batch_size : int | None
        1 evaluates one design per call through ``single``. None sends the whole sweep to
        ``rows`` in one call. An integer k >= 2 cuts the sweep into consecutive calls of at
        most k rows of ``rows``.

    Returns
    -------
    callback : Callable
        The callback to pass to the sweep.
    batched : bool
        The ``batched`` flag of the sweep.

    Raises
    ------
    ValueError
        ``rows`` is None while the cap is not 1.
    """
    if evaluation_batch_size == 1:
        return single, False
    if rows is None:
        raise ValueError("a row evaluator is required unless evaluation_batch_size is 1.")
    if evaluation_batch_size is None:
        return rows, True
    return _chunked_rows(rows, evaluation_batch_size), True


def _chunked_rows(
    function: Callable[[FloatArray], ArrayLike], size: int
) -> Callable[[FloatArray], FloatArray]:
    """Return a row callback that evaluates its rows in consecutive calls of at most ``size`` rows.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Callback of design rows that returns one output row per design.
    size : int
        Positive largest number of rows in one call of ``function``.

    Returns
    -------
    Callable[[FloatArray], FloatArray]
        Callback of design rows that returns the stacked finite outputs, shape
        (n_rows, n_outputs). Each chunk is a separate call, so an evaluation budget admits or
        denies each one on its own.
    """

    def evaluate(designs: FloatArray) -> FloatArray:
        """Evaluate the rows in chunks and stack the outputs; see :func:`_batch_values`."""
        parts: list[FloatArray] = []
        for start in range(0, designs.shape[0], size):
            width = parts[0].shape[1] if parts else None
            parts.append(_batch_values(function, designs[start : start + size], width))
        return np.vstack(parts)

    return evaluate


def _general_stencil_derivative(
    rows: Callable[[FloatArray], ArrayLike],
    point: FloatArray,
    *,
    order: Literal[1, 2],
    relative_points: tuple[int, ...],
    base_step: float | FloatArray,
    typical_x: float | FloatArray,
    use_relative_step_size: bool,
    bounds: Bounds | None,
    value_at_point: ArrayLike | None,
    output_width: int,
    evaluation_batch_size: int | None,
    retain_record: bool,
) -> DerivativeResult:
    """Differentiate a solver callback with a general stencil of the core finite differences.

    The function runs :func:`designoptpy.core.numdiff.gradient` (``order=1``) or
    :func:`designoptpy.core.numdiff.hessian` (``order=2``) at the single design ``point``. The
    solver passes its counted row evaluator, so every row counts in the evaluation budget. The
    known value at ``point`` is the ``base_value`` of the core function, so a stencil that uses
    offset zero needs no row there. A core plan without rows (no free coordinate) still makes
    one zero-row call to declare the output width. The function answers that call itself, so a
    design without a free coordinate costs no callback call and no budget.

    Parameters
    ----------
    rows : Callable[[FloatArray], ArrayLike]
        Counted callback of design rows, one output row per design.
    point : FloatArray
        Design vector inside ``bounds``, shape (n_variables,).
    order : {1, 2}
        1 for a gradient or Jacobian, 2 for a Hessian.
    relative_points : tuple[int, ...]
        Distinct integer stencil offsets.
    base_step : float | FloatArray
        Positive finite step, one scalar or one value per variable: relative, or absolute with
        ``use_relative_step_size=False``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the relative steps.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    bounds : Bounds | None
        Callback domain; the stencils shift and shrink inside it.
    value_at_point : ArrayLike | None
        Known callback output at ``point``, or None.
    output_width : int
        Number of callback outputs, the width of the answer to a zero-row call.
    evaluation_batch_size : int | None
        Largest number of rows in one callback call, or None for one call.
    retain_record : bool
        True keeps the evaluation trace in the result.

    Returns
    -------
    DerivativeResult
        Core result of the single design. Its trace is empty without ``retain_record``. Its
        ``batch_metadata`` is empty, because the solver callbacks supply no call metadata.

    Raises
    ------
    ValueError
        The core function rejects the stencil, the steps, or the outputs.
    """

    def answer(designs: FloatArray) -> object:
        """Evaluate the rows; answer a zero-row call with an empty ``(0, output_width)`` array."""
        if designs.shape[0] == 0:
            return np.empty((0, output_width))
        return rows(designs)

    differentiate = numdiff.gradient if order == 1 else numdiff.hessian
    result = differentiate(
        answer,
        point[None, :],
        step_size=base_step,
        use_relative_step_size=use_relative_step_size,
        typical_x=typical_x,
        relative_points=relative_points,
        lower_bound=None if bounds is None else bounds.lower,
        upper_bound=None if bounds is None else bounds.upper,
        retain_evaluation_trace=retain_record,
        evaluation_batch_size=evaluation_batch_size,
        base_value=value_at_point,
    )
    if not isinstance(result, DerivativeResult):
        raise ValueError("solver callbacks must return one output group.")
    # The core keeps one None entry per call; a solver record keeps no call metadata.
    return replace(result, batch_metadata=())


def finite_difference_gradient(
    function: Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_GRADIENT_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
    batched: bool = False,
    stencil: FirstDerivativeStencil = "three-point",
) -> FloatArray:
    """Estimate the gradient of a scalar function by finite differences inside the bounds.

    The module docstring explains the stencils, the step, and the supported domain. The
    function evaluates ``function`` once at ``point``, unless ``value_at_point`` is given, then
    twice per free coordinate, or once with ``stencil="two-point"``. For an absolute step, a
    general stencil, a row budget, or a cap on the rows per call, use
    :func:`designoptpy.core.numdiff.gradient`.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar function of one design vector. With ``batched=True``, a function that
        maps design rows, shape (n_rows, n_variables), to one finite value per row, shape
        (n_rows,).
    point : ArrayLike
        Design vector, inside ``bounds``.
    relative_step : float | FloatArray
        Positive finite relative step, one scalar or one value per variable; default
        :data:`DEFAULT_GRADIENT_STEP`. Near a bound the step shrinks to fit the one-sided
        probes.
    typical_x : float | FloatArray
        Positive finite typical magnitude, one scalar or one value per variable; default 1.0.
        It sets the step scale where ``abs(point[i])`` is smaller.
    bounds : Bounds | None
        Domain of the function. Every probe stays inside it. None means no bounds.
    value_at_point : float | None
        Finite ``function(point)`` when the caller already has it, for example the current
        objective value of a solver. The function then does not call ``function`` at ``point``.
        A value that differs from ``function(point)`` gives a wrong derivative.
    batched : bool
        False (default) calls ``function`` once per design vector. True calls it once with all
        designs as rows; :func:`finite_difference_jacobian` states the tradeoffs.
    stencil : {"three-point", "two-point"}
        Default ``"three-point"``. ``"two-point"`` uses ``(f(x + h e_i) - f(x)) / h``, or
        ``(f(x) - f(x - h e_i)) / h`` for a coordinate without room above: one probe per
        coordinate instead of two. Tradeoff: the truncation error grows from O(h**2) to O(h).
        With its matching step :data:`TWO_POINT_GRADIENT_STEP` the relative error is near
        ``1e-8``, against about ``4e-11`` for the three-point stencil at its default step. With
        the default step, the two-point error is near ``6e-6``.

    Returns
    -------
    FloatArray
        Gradient, shape (n_variables,).

    Raises
    ------
    TypeError
        ``batched`` is not a bool.
    ValueError
        An input or a callback output is invalid, ``stencil`` is not a listed name, a stencil
        is outside the supported domain, or a derivative is not finite.
    """

    gradient, _ = _gradient_sweep(
        function,
        point,
        base_step=relative_step,
        typical_x=typical_x,
        bounds=bounds,
        value_at_point=value_at_point,
        batched=batched,
        stencil=stencil,
        use_relative_step_size=True,
        retain_record=False,
    )
    return gradient


def _gradient_sweep(
    function: Callable[[FloatArray], float] | Callable[[FloatArray], ArrayLike],
    point: ArrayLike,
    *,
    base_step: float | FloatArray,
    typical_x: float | FloatArray,
    bounds: Bounds | None,
    value_at_point: float | None,
    batched: bool,
    stencil: FirstDerivativeStencil,
    use_relative_step_size: bool,
    retain_record: bool,
) -> tuple[FloatArray, DerivativeResult | None]:
    """Run the gradient sweep of :func:`finite_difference_gradient` with a choice of step mode.

    The function wraps the scalar function as a one-output function and runs
    :func:`_jacobian_sweep`. The solvers call it directly, because the public function keeps
    the relative ``relative_step`` keyword.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Scalar function of one design vector, or with ``batched`` of design rows.
    point : ArrayLike
        Design vector inside ``bounds``.
    base_step : float | FloatArray
        Positive finite step, one scalar or one value per variable: relative, or absolute with
        ``use_relative_step_size=False``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the relative steps.
    bounds : Bounds | None
        Domain of the function, or None.
    value_at_point : float | None
        Known value at ``point``, or None to evaluate it.
    batched : bool
        True sends all designs of the sweep in one call.
    stencil : {"three-point", "two-point"}
        Nominal first-derivative stencil.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    retain_record : bool
        True also returns the record of the sweep.

    Returns
    -------
    gradient : FloatArray
        Finite gradient, shape (n_variables,).
    record : DerivativeResult | None
        Record of the sweep (see :func:`_jacobian_sweep`), or None without ``retain_record``.

    Raises
    ------
    TypeError, ValueError
        As :func:`finite_difference_gradient`.
    """
    evaluation_point = as_float_array(point, name="point").reshape(-1)
    # Both forms give the Jacobian one output row: one scalar per design, or one per design row.
    scalar_output: Callable[[FloatArray], ArrayLike] = (
        (lambda rows: _finite_vector(function(rows), rows.shape[0]))
        if batched is True
        else (lambda value: np.atleast_1d(_finite_scalar(function(value))))
    )
    jacobian, record = _jacobian_sweep(
        scalar_output,
        evaluation_point,
        base_step=base_step,
        typical_x=typical_x,
        bounds=bounds,
        value_at_point=None
        if value_at_point is None
        else np.atleast_1d(_finite_scalar(value_at_point)),
        batched=batched,
        stencil=stencil,
        use_relative_step_size=use_relative_step_size,
        retain_record=retain_record,
    )
    return np.asarray(jacobian[0], dtype=np.float64), record


def finite_difference_jacobian(
    function: Callable[[FloatArray], ArrayLike],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_GRADIENT_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: object | None = None,
    batched: bool = False,
    stencil: FirstDerivativeStencil = "three-point",
) -> FloatArray:
    """Estimate a Jacobian by finite differences inside the bounds, with the outputs in rows.

    The module docstring explains the stencils, the step, and the supported domain. The
    function evaluates ``function`` once at ``point``, unless ``value_at_point`` is given, then
    twice per free coordinate, or once with ``stencil="two-point"``. Column i is
    ``sum(w * (f - f0)) / h_i``. A one-sided stencil also has a probe at ``point``; it reuses
    the value there. For an absolute step, a general stencil, a row budget, or a cap on the
    rows per call, use :func:`designoptpy.core.numdiff.gradient`.

    The function builds the probe designs of every coordinate, evaluates them, and then forms
    the weighted sums. By default, it calls ``function`` once per design vector, in the order
    of the coordinates. With ``batched=True`` it calls ``function`` once with all designs as
    the rows of one matrix: the point first when ``value_at_point`` is None, then the probes in
    the same order. The weights and the order of the sums are the same in both forms, so the
    batch form gives the same derivative for a callback that treats its rows independently,
    with one call instead of up to ``2 * n_variables + 1``. A vectorized or parallel model can
    then evaluate the probes together. Tradeoffs of the batch form:

    - A callback whose batch arithmetic differs at rounding level gives other last bits, and
      the difference quotient amplifies them by 1 / h.
    - An evaluation budget admits or denies the whole batch, so a run near its row limit stops
      before it spends the remaining rows.
    - A callback that accepts only one design per call fails.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Scalar or vector function of one design vector. With ``batched=True``, a function that
        maps design rows, shape (n_rows, n_variables), to one output row per design, shape
        (n_rows, n_outputs), or (n_rows,) for one output. The function copies each output
        before the next call, so the callback can return one reused output array.
    point : ArrayLike
        Design vector, inside ``bounds``.
    relative_step : float | FloatArray
        As in :func:`finite_difference_gradient`.
    typical_x : float | FloatArray
        As in :func:`finite_difference_gradient`.
    bounds : Bounds | None
        Domain of the function. Every probe stays inside it. None means no bounds.
    value_at_point : object | None
        ``function(point)`` when the caller already has it. The function then does not call
        ``function`` at ``point``. A value that differs from ``function(point)`` gives a wrong
        derivative.
    batched : bool
        False (default) calls ``function`` once per design vector. True calls it once with all
        designs as rows. Without any design to evaluate, it makes no call.
    stencil : {"three-point", "two-point"}
        As in :func:`finite_difference_gradient`.

    Returns
    -------
    FloatArray
        Jacobian, shape (n_outputs, n_variables), with the outputs flattened.

    Raises
    ------
    TypeError
        ``batched`` is not a bool.
    ValueError
        An input or a callback output is invalid, ``stencil`` is not a listed name, a stencil
        is outside the supported domain, or a derivative is not finite.
    """

    jacobian, _ = _jacobian_sweep(
        function,
        point,
        base_step=relative_step,
        typical_x=typical_x,
        bounds=bounds,
        value_at_point=value_at_point,
        batched=batched,
        stencil=stencil,
        use_relative_step_size=True,
        retain_record=False,
    )
    return jacobian


def _jacobian_sweep(
    function: Callable[[FloatArray], ArrayLike],
    point: ArrayLike,
    *,
    base_step: float | FloatArray,
    typical_x: float | FloatArray,
    bounds: Bounds | None,
    value_at_point: object | None,
    batched: bool,
    stencil: FirstDerivativeStencil,
    use_relative_step_size: bool,
    retain_record: bool,
) -> tuple[FloatArray, DerivativeResult | None]:
    """Run the Jacobian sweep of :func:`finite_difference_jacobian` with a choice of step mode.

    With ``use_relative_step_size=False``, coordinate i uses the absolute step
    ``base_step[i]``. With ``retain_record``, the function also returns the record of the
    sweep, a :class:`designoptpy.core.numdiff.DerivativeResult`:

    - ``values``: the Jacobian, shape (1, n_outputs, n_variables);
    - ``evaluation_points`` and ``function_values``: the evaluated designs and their outputs,
      in call order (a known ``value_at_point`` adds no row);
    - ``relative_points``: the nominal offsets, ``(-1, 0, 1)`` or ``(0, 1)``;
    - ``step_sizes``: the requested physical steps, shape (1, n_variables), before they shift
      or shrink at a bound;
    - ``evaluations``: the number of evaluated designs; ``batch_metadata`` is empty.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Function of one design vector, or with ``batched`` of design rows.
    point : ArrayLike
        Design vector inside ``bounds``.
    base_step : float | FloatArray
        Positive finite step, one scalar or one value per variable: relative, or absolute with
        ``use_relative_step_size=False``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the relative steps.
    bounds : Bounds | None
        Domain of the function, or None.
    value_at_point : object | None
        Known output at ``point``, or None to evaluate it.
    batched : bool
        True sends all designs in one call.
    stencil : {"three-point", "two-point"}
        Nominal first-derivative stencil.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    retain_record : bool
        True also returns the record of the sweep.

    Returns
    -------
    jacobian : FloatArray
        Finite Jacobian, shape (n_outputs, n_variables).
    record : DerivativeResult | None
        Record of the sweep, or None without ``retain_record``.

    Raises
    ------
    TypeError, ValueError
        As :func:`finite_difference_jacobian`.
    """
    if not isinstance(batched, bool):
        raise TypeError("batched must be a boolean.")
    stencil = parse_choice(stencil, ("three-point", "two-point"), name="stencil")
    evaluation_point = as_float_array(point, name="point").reshape(-1)
    steps, typical = _coordinate_controls(base_step, typical_x, evaluation_point.size)
    if not np.all(np.isfinite(evaluation_point)):
        raise ValueError("point must contain finite values.")
    _validate_domain(evaluation_point, bounds)
    stencils = [
        _stencil(
            evaluation_point,
            index,
            float(steps[index]),
            float(typical[index]),
            bounds,
            two_point=stencil == "two-point",
            use_relative_step_size=use_relative_step_size,
        )
        for index in range(evaluation_point.size)
    ]

    # Step 1: build one probe design per nonzero weight. A fixed coordinate has no probe and
    # keeps a zero derivative. The probe at offset 0 is the point itself; its difference from
    # the base value is zero, so it needs no evaluation. Each probe is a clipped design, so its
    # unmoved coordinates come from the clipped point.
    clipped_point = evaluation_point if bounds is None else bounds.clip(evaluation_point)[0]
    probes: list[tuple[int, float, FloatArray]] = []
    for index, (offsets, weights, _, step) in enumerate(stencils):
        if step == 0.0:
            continue
        for offset, weight in zip(offsets, weights, strict=True):
            if weight != 0.0 and offset != 0.0:
                probes.append(
                    (index, weight, _probe_design(clipped_point, ((index, offset),), bounds))
                )

    # Step 2: evaluate the base value and the probes, one call per design or one call for all.
    # Step 3 reads the values after all calls. A callback can return one reused output buffer,
    # so each kept value is a copy taken before the next call.
    if batched:
        known = None if value_at_point is None else _finite_vector(value_at_point).copy()
        rows = [design for _, _, design in probes]
        if known is None:
            rows.insert(0, evaluation_point)
        outputs = (
            _batch_values(function, np.vstack(rows), None if known is None else known.size)
            if rows
            else np.empty((0, 0))
        )
        initial = outputs[0] if known is None else known
        values = list(outputs[1:] if known is None else outputs)
    else:
        initial = _finite_vector(
            function(evaluation_point) if value_at_point is None else value_at_point
        ).copy()
        values = [_finite_vector(function(design), initial.size).copy() for _, _, design in probes]
        rows = [design for _, _, design in probes]
        if value_at_point is None:
            rows.insert(0, evaluation_point)

    # Step 3: form sum(w * (f - f0)) per column, then divide by h after the summation, so no
    # product of steps is formed. Overflow gives a derivative that is not finite; the check
    # below reports it.
    weighted_sums = np.zeros((initial.size, evaluation_point.size), dtype=np.float64)
    jacobian = np.zeros_like(weighted_sums)
    with np.errstate(over="ignore", invalid="ignore"):
        for (index, weight, _), probe_values in zip(probes, values, strict=True):
            weighted_sums[:, index] += weight * (probe_values - initial)
        for index, (_, _, _, step) in enumerate(stencils):
            if step != 0.0:
                jacobian[:, index] = weighted_sums[:, index] / step
    nonfinite = np.argwhere(~np.isfinite(jacobian))
    if nonfinite.size:
        output, variable = (int(position) for position in nonfinite[0])
        raise ValueError(
            f"finite-difference derivative of output {output} with respect to design variable "
            f"{variable} is not finite; its difference quotient leaves the float64 range."
        )
    if not retain_record:
        return jacobian, None
    # The evaluated designs in call order, and their outputs; the base value comes first when
    # the sweep evaluated it.
    evaluated = [initial, *values] if value_at_point is None else values
    record = DerivativeResult(
        jacobian[None, :, :],
        np.vstack(rows) if rows else np.empty((0, evaluation_point.size)),
        np.vstack(evaluated) if evaluated else np.empty((0, initial.size)),
        np.array([0.0, 1.0]) if stencil == "two-point" else np.array([-1.0, 0.0, 1.0]),
        _requested_steps(evaluation_point, steps, typical, use_relative_step_size)[None, :],
        evaluations=len(rows),
    )
    return jacobian, record


def _requested_steps(
    point: FloatArray, steps: FloatArray, typical: FloatArray, use_relative_step_size: bool
) -> FloatArray:
    """Return the requested physical step of every coordinate, before bound fitting.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    steps, typical : FloatArray
        Validated step controls and typical magnitudes, shape (n_variables,).
    use_relative_step_size : bool
        True gives ``steps * max(abs(point), typical)``; False gives ``steps``.

    Returns
    -------
    FloatArray
        Requested steps, shape (n_variables,), with the arithmetic of :func:`_stencil`.
    """
    if use_relative_step_size:
        return np.asarray(steps * np.maximum(np.abs(point), typical), dtype=np.float64)
    return np.array(steps, dtype=np.float64)


def finite_difference_hessian(
    function: Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_HESSIAN_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
    batched: bool = False,
    two_probe_mixed: bool = False,
) -> FloatArray:
    """Estimate the symmetric Hessian of a scalar function by finite differences inside the bounds.

    The module docstring explains the stencils, the step, and the supported domain. A diagonal
    entry is ``sum(v * (f - f0)) / h_i / h_i``. A mixed entry uses the products of the
    first-derivative weights of both coordinates:
    ``sum(w_i * w_j * (f - f0)) / min(h_i, h_j) / max(h_i, h_j)``. The division by the smaller
    step first keeps a large step from removing the entry by underflow. The function evaluates
    ``function`` once at ``point``, unless ``value_at_point`` is given, and once at each
    distinct probe design. For an absolute step, a general stencil, a row budget, or a cap on
    the rows per call, use :func:`designoptpy.core.numdiff.hessian`.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar function of one design vector. With ``batched=True``, a function that
        maps design rows, shape (n_rows, n_variables), to one finite value per row, shape
        (n_rows,).
    point : ArrayLike
        Design vector, inside ``bounds``.
    relative_step : float | FloatArray
        Positive finite relative step, one scalar or one value per variable; default
        :data:`DEFAULT_HESSIAN_STEP`. Near a bound the step shrinks to fit the one-sided
        probes.
    typical_x : float | FloatArray
        As in :func:`finite_difference_gradient`.
    bounds : Bounds | None
        Domain of the function. Every probe stays inside it. None means no bounds.
    value_at_point : float | None
        Finite ``function(point)`` when the caller already has it, for example the current
        objective value of a solver. The function then does not call ``function`` at ``point``.
        A value that differs from ``function(point)`` gives a wrong Hessian.
    batched : bool
        False (default) calls ``function`` once per distinct design vector. True calls it once
        with all distinct designs as rows; :func:`finite_difference_jacobian` states the
        tradeoffs.
    two_probe_mixed : bool
        False (default) uses the product stencil: four corner probes
        ``x +/- h_i e_i +/- h_j e_j`` per pair of central coordinates. True uses the two-probe
        mixed formula for such a pair,
        ``[d(+i+j) + d(-i-j) - d(+i) - d(-i) - d(+j) - d(-j)] / (2 h_i h_j)`` with
        ``d(a) = f(x + a) - f(x)``. It reuses the four diagonal probes and evaluates only the
        two corners ``x + h_i e_i + h_j e_j`` and ``x - h_i e_i - h_j e_j``, so an interior
        Hessian costs ``n**2 + n`` rows instead of ``2 n**2``. A pair with a one-sided stencil
        keeps the product stencil. Tradeoff: both formulas are exact for quadratics, with
        truncation error O(h**2), but the two-probe formula adds ``h_i h_j f_iijj / 4`` to the
        truncation error, and its worst-case rounding error is about three times larger (six
        differences with weight 1/2 instead of four with weight 1/4).

    Returns
    -------
    FloatArray
        Symmetric Hessian, shape (n_variables, n_variables).

    Raises
    ------
    TypeError
        ``batched`` or ``two_probe_mixed`` is not a bool.
    ValueError
        An input or a callback output is invalid, a stencil is outside the supported domain,
        or a derivative is not finite.
    """

    _, hessian, _ = _second_order_sweep(
        function,
        point,
        relative_step,
        typical_x,
        bounds,
        value_at_point,
        batched=batched,
        two_probe_mixed=two_probe_mixed,
        use_relative_step_size=True,
        retain_record=False,
    )
    _require_finite_hessian(hessian)
    return hessian


def finite_difference_gradient_and_hessian(
    function: Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray],
    point: ArrayLike,
    *,
    relative_step: float | FloatArray = DEFAULT_HESSIAN_STEP,
    typical_x: float | FloatArray = 1.0,
    bounds: Bounds | None = None,
    value_at_point: float | None = None,
    batched: bool = False,
    two_probe_mixed: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Estimate the gradient and the Hessian from the probes of one Hessian stencil.

    The diagonal probes of the Hessian stencil are the probes of a gradient stencil with the
    same step, so the first-derivative weights give the gradient at no extra callback cost.
    The gradient equals :func:`finite_difference_gradient` with the same ``relative_step``,
    ``typical_x``, and ``bounds``, up to rounding. The probes, the batch form, and the
    two-probe mixed formula are those of :func:`finite_difference_hessian`; the mixed formula
    does not change the gradient. Tradeoff: the gradient uses the Hessian step, so its
    truncation error is larger than with the gradient default. For absolute steps and general
    stencils, use :func:`designoptpy.core.numdiff.hessian` and its ``gradient_values``.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        As in :func:`finite_difference_hessian`.
    point : ArrayLike
        Design vector, inside ``bounds``.
    relative_step : float | FloatArray
        Positive finite relative step of both derivatives, one scalar or one value per
        variable; default :data:`DEFAULT_HESSIAN_STEP`.
    typical_x : float | FloatArray
        As in :func:`finite_difference_gradient`.
    bounds : Bounds | None
        Domain of the function. Every probe stays inside it. None means no bounds.
    value_at_point : float | None
        Finite ``function(point)`` when the caller already has it. The function then does not
        call ``function`` at ``point``.
    batched : bool
        As in :func:`finite_difference_hessian`.
    two_probe_mixed : bool
        As in :func:`finite_difference_hessian`.

    Returns
    -------
    gradient : FloatArray
        Gradient, shape (n_variables,).
    hessian : FloatArray
        Symmetric Hessian, shape (n_variables, n_variables).

    Raises
    ------
    TypeError, ValueError
        As :func:`finite_difference_hessian`.
    """

    gradient, hessian, _ = _second_order_sweep(
        function,
        point,
        relative_step,
        typical_x,
        bounds,
        value_at_point,
        batched=batched,
        two_probe_mixed=two_probe_mixed,
        use_relative_step_size=True,
        retain_record=False,
    )
    _require_finite_gradient(gradient)
    _require_finite_hessian(hessian)
    return gradient, hessian


def _second_order_sweep(
    function: Callable[[FloatArray], float] | Callable[[FloatArray], ArrayLike],
    point: ArrayLike,
    base_step: float | FloatArray,
    typical_x: float | FloatArray,
    bounds: Bounds | None,
    value_at_point: float | None,
    *,
    batched: bool,
    two_probe_mixed: bool,
    use_relative_step_size: bool,
    retain_record: bool,
) -> tuple[FloatArray, FloatArray, DerivativeResult | None]:
    """Evaluate one Hessian stencil and assemble the gradient and the Hessian.

    The function builds the distinct probe designs, evaluates them, and forms the weighted
    sums. The diagonal probes give the first derivative with the weights w and the second
    derivative with the weights v; the mixed probes give the mixed entries. A one-sided stencil
    has a nonzero weight at offset zero, so its mixed probes can repeat a diagonal probe or the
    point itself. Each distinct design is evaluated once, and a repeat reuses the value. The
    scalar form makes one call per design, in coordinate order: the diagonal probes of
    coordinate i, then the mixed probes of the pairs (i, j) with j > i. The batch form sends
    the same designs in the same order as the rows of one call.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar function; with ``batched``, a function of design rows.
    point : ArrayLike
        Design vector inside ``bounds``.
    base_step, typical_x : float | FloatArray
        Step controls, one scalar or one value per variable. ``base_step`` is relative, or
        absolute with ``use_relative_step_size=False``.
    bounds : Bounds | None
        Domain of the function, or None.
    value_at_point : float | None
        Known ``function(point)``, or None to evaluate it.
    batched : bool
        True evaluates all distinct designs in one call.
    two_probe_mixed : bool
        True uses the two-probe mixed formula for pairs of central coordinates.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    retain_record : bool
        True also returns the record of the sweep.

    Returns
    -------
    gradient, hessian : FloatArray
        Unchecked gradient, shape (n,), and symmetric Hessian, shape (n, n). Entries can be
        infinite after overflow; the callers check them.
    record : DerivativeResult | None
        With ``retain_record``, the record of the sweep, with the fields of
        :func:`_jacobian_sweep`: ``values`` holds the Hessian, shape (1, 1, n, n), and
        ``gradient_values`` the gradient, shape (1, 1, n). ``relative_points`` is
        ``(-1, 0, 1)``, also for the two-probe mixed formula. None without ``retain_record``.

    Raises
    ------
    TypeError
        ``batched`` or ``two_probe_mixed`` is not a bool.
    ValueError
        An input or a callback output is invalid, or a stencil is outside the supported domain.

    Notes
    -----
    The two-probe mixed formula follows from the Taylor series of f around x:
    ``d(+i+j) + d(-i-j) - d(+i) - d(-i) - d(+j) - d(-j) = 2 h_i h_j f_ij + O(h**4)``. The
    quadratic terms ``h_i**2 f_ii`` and ``h_j**2 f_jj`` cancel, and the odd terms cancel
    between each probe and its mirror. The weights 1/2 and -1/2 on these six differences then
    give the mixed entry with the same division by the steps as the product stencil.
    """
    if not isinstance(batched, bool):
        raise TypeError("batched must be a boolean.")
    if not isinstance(two_probe_mixed, bool):
        raise TypeError("two_probe_mixed must be a boolean.")
    evaluation_point = as_float_array(point, name="point").reshape(-1)
    steps, typical = _coordinate_controls(base_step, typical_x, evaluation_point.size)
    if not np.all(np.isfinite(evaluation_point)):
        raise ValueError("point must contain finite values.")
    _validate_domain(evaluation_point, bounds)
    stencils = [
        _stencil(
            evaluation_point,
            i,
            float(steps[i]),
            float(typical[i]),
            bounds,
            use_relative_step_size=use_relative_step_size,
        )
        for i in range(evaluation_point.size)
    ]
    size = evaluation_point.size
    # Only the central stencil has probes on both sides of the point.
    central = [offsets.size == 3 and offsets[0] < 0.0 < offsets[2] for offsets, *_ in stencils]

    # Step 1: build the distinct probe designs. Each design is keyed by its float64 bytes; adding
    # 0.0 maps -0.0 to 0.0, so equal coordinates give equal keys. The point itself has the
    # position -1. Each term holds the position of its design and its weights.
    # Each probe is a clipped design, so its unmoved coordinates come from the clipped point.
    clipped_point = evaluation_point if bounds is None else bounds.clip(evaluation_point)[0]
    designs: list[FloatArray] = []
    positions: dict[bytes, int] = {
        np.ascontiguousarray(evaluation_point + 0.0, dtype=np.float64).tobytes(): -1
    }

    def position_of(moves: tuple[tuple[int, float], ...]) -> int:
        """Return the index of one probe design, -1 for the point itself; add a new design."""
        design = _probe_design(clipped_point, moves, bounds)
        key = np.ascontiguousarray(design + 0.0, dtype=np.float64).tobytes()
        if key not in positions:
            positions[key] = len(designs)
            designs.append(design)
        return positions[key]

    diagonal_terms: list[list[tuple[int, float, float]]] = [[] for _ in range(size)]
    mixed_terms: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for i, (offsets, first, second, step) in enumerate(stencils):
        if step == 0.0:
            # A fixed coordinate keeps a zero row and column.
            continue
        for offset, weight, curvature_weight in zip(offsets, first, second, strict=True):
            # The probe at offset 0 is the point itself; its difference is zero.
            if offset != 0.0:
                diagonal_terms[i].append((position_of(((i, offset),)), weight, curvature_weight))
        for j in range(i + 1, size):
            other_offsets, other_first, _, other_step = stencils[j]
            if other_step == 0.0:
                continue
            terms = mixed_terms.setdefault((i, j), [])
            if two_probe_mixed and central[i] and central[j]:
                # Two corners and the four diagonal probes: offsets[0] is -h and offsets[2] is +h.
                terms.append((position_of(((i, offsets[2]), (j, other_offsets[2]))), 0.5))
                terms.append((position_of(((i, offsets[0]), (j, other_offsets[0]))), 0.5))
                for coordinate, axial in ((i, offsets), (j, other_offsets)):
                    for offset in (axial[0], axial[2]):
                        terms.append((position_of(((coordinate, offset),)), -0.5))
                continue
            for offset, weight in zip(offsets, first, strict=True):
                for other_offset, other_weight in zip(other_offsets, other_first, strict=True):
                    if weight * other_weight != 0.0:
                        position = position_of(((i, offset), (j, other_offset)))
                        terms.append((position, weight * other_weight))

    # Step 2: evaluate the point and the distinct designs, one call per design or one call for
    # all designs.
    if batched:
        rows = list(designs) if value_at_point is not None else [evaluation_point, *designs]
        outputs = _finite_vector(function(np.vstack(rows)), len(rows)) if rows else np.empty(0)
        center_value = (
            float(outputs[0]) if value_at_point is None else _finite_scalar(value_at_point)
        )
        design_values = [float(value) for value in outputs[len(rows) - len(designs) :]]
    else:
        center_value = _finite_scalar(
            function(evaluation_point) if value_at_point is None else value_at_point
        )
        design_values = [_finite_scalar(function(design)) for design in designs]

    def difference(position: int) -> float:
        """Return ``f(design) - f0`` for a design index; the point itself (-1) gives zero."""
        return (center_value if position < 0 else design_values[position]) - center_value

    # Step 3: form the weighted sums and divide by the steps. Overflow gives a derivative that
    # is not finite; the public functions report it.
    gradient = np.zeros(size)
    hessian = np.zeros((size, size))
    with np.errstate(over="ignore", invalid="ignore"):
        for i, (_, _, _, step) in enumerate(stencils):
            if step == 0.0:
                continue
            first_sum = 0.0
            second_sum = 0.0
            for position, weight, curvature_weight in diagonal_terms[i]:
                value_difference = difference(position)
                first_sum += weight * value_difference
                second_sum += curvature_weight * value_difference
            gradient[i] = first_sum / step
            hessian[i, i] = (second_sum / step) / step
            for j in range(i + 1, size):
                other_step = stencils[j][3]
                if other_step == 0.0:
                    continue
                mixed_sum = 0.0
                for position, product in mixed_terms[(i, j)]:
                    mixed_sum += product * difference(position)
                # Divide by the smaller step first, so a large step cannot remove the entry.
                smaller, larger = sorted((step, other_step))
                hessian[i, j] = (mixed_sum / smaller) / larger
                hessian[j, i] = hessian[i, j]
    if not retain_record:
        return gradient, hessian, None
    # The evaluated designs in call order: the point when its value was unknown, then the
    # distinct probe designs.
    evaluated_rows = designs if value_at_point is not None else [evaluation_point, *designs]
    evaluated_values = (
        design_values if value_at_point is not None else [center_value, *design_values]
    )
    record = DerivativeResult(
        hessian[None, None, :, :],
        np.vstack(evaluated_rows) if evaluated_rows else np.empty((0, size)),
        np.array(evaluated_values, dtype=np.float64).reshape(-1, 1),
        np.array([-1.0, 0.0, 1.0]),
        _requested_steps(evaluation_point, steps, typical, use_relative_step_size)[None, :],
        gradient[None, None, :],
        evaluations=len(evaluated_rows),
    )
    return gradient, hessian, record


def hessian_vector_product(
    point: ArrayLike,
    vector: ArrayLike,
    *,
    hessian_vector_function: HessianVectorFunction | None = None,
    gradient: Callable[[FloatArray], FloatArray] | None = None,
    gradient_at_point: ArrayLike | None = None,
    bounds: Bounds | None = None,
    difference: Literal["one-sided", "central"] = "one-sided",
) -> FloatArray:
    """Apply the Hessian to a vector without forming the matrix.

    Parameters
    ----------
    point, vector : ArrayLike
        Finite vectors of shape (n_variables,). Set held components of ``vector`` to zero
        when solving on free coordinates.
    hessian_vector_function : HessianVectorFunction | None
        Analytic product. Supply exactly one of this callback and ``gradient``.
    gradient : Callable[[FloatArray], FloatArray] | None
        Gradient of the scalar function at one design. Return one finite value per variable.
    gradient_at_point : ArrayLike | None
        Known ``gradient(point)``, shape (n_variables,). Saves one call in a one-sided difference.
    bounds : Bounds | None
        Domain of the gradients. None allows all finite points.
    difference : {"one-sided", "central"}
        The default estimates ``(g(x + h v) - g(x)) / h`` with
        ``h = sqrt(eps) * (1 + norm(x)) / norm(v)``. The step can reverse or shrink to fit
        the box. Tradeoff: a central difference reduces truncation error with two probes.
        It falls back to one side if the full step does not fit on both sides.

    Returns
    -------
    FloatArray
        Product of shape (n_variables,). A zero vector gives zero without a callback.

    Raises
    ------
    TypeError, ValueError
        Invalid inputs or callback output, a nonfinite product, or no usable probe along
        either direction. In the last case supply ``hessian_vector_function``.
    """
    x = as_float_array(point, name="point", ndim=1)
    v = as_float_array(vector, name="vector", ndim=1)
    if not x.size or v.shape != x.shape or not np.all(np.isfinite(x) & np.isfinite(v)):
        raise ValueError("point and vector must be finite vectors of the same positive size.")
    _validate_domain(x, bounds)
    scheme = parse_choice(difference, ("one-sided", "central"), name="difference")
    if (hessian_vector_function is None) == (gradient is None):
        raise ValueError("Supply exactly one of hessian_vector_function and gradient.")
    if hessian_vector_function is not None and not callable(hessian_vector_function):
        raise TypeError("hessian_vector_function must be callable.")
    if gradient is not None and not callable(gradient):
        raise TypeError("gradient must be callable.")
    if hessian_vector_function is not None and (
        gradient_at_point is not None or scheme == "central"
    ):
        raise ValueError("gradient_at_point and central differences require gradient.")
    base = None
    if gradient_at_point is not None:
        base = as_float_array(gradient_at_point, name="gradient_at_point", ndim=1)
        if base.shape != x.shape or not np.all(np.isfinite(base)):
            raise ValueError("gradient_at_point must be a finite vector matching point.")
        base = base.copy()

    scale = float(np.max(np.abs(v)))
    if scale == 0.0:
        return np.zeros_like(v)
    if hessian_vector_function is not None:
        product = as_float_array(
            hessian_vector_function(x.copy(), v.copy()), name="hessian_vector_function", ndim=1
        )
        if product.shape != x.shape or not np.all(np.isfinite(product)):
            raise ValueError("hessian_vector_function must return a finite vector matching point.")
        return product.copy()

    assert gradient is not None
    # Scale v before taking its norm so very small and large directions remain usable.
    direction = v / scale
    # The unscaled norm can overflow even when the probe fits in the box.
    scaled_norm = float(np.hypot.reduce(TWO_POINT_GRADIENT_STEP * x))
    step = (TWO_POINT_GRADIENT_STEP + scaled_norm) / float(np.linalg.norm(direction))
    forward = backward = step
    if bounds is not None:
        with np.errstate(over="ignore"):
            forward = min(step, float(bounds.maximum_step(x, direction)[0]))
            backward = min(step, float(bounds.maximum_step(x, -direction)[0]))
    central = scheme == "central" and forward == backward == step
    length, opposite = (forward, -backward) if forward >= backward else (-backward, forward)

    def probe(distance: float) -> FloatArray | None:
        """Reject a rounded offset that no longer represents the requested direction."""
        with np.errstate(over="ignore", invalid="ignore"):
            offset = distance * direction
            trial = x + offset
            if bounds is not None:
                trial = np.clip(trial, bounds.lower, bounds.upper)
            error = np.max(np.abs((trial - x) - offset))
        if distance == 0.0 or not np.isfinite(error) or error > 1e-6 * abs(distance):
            return None
        return trial

    first = probe(length)
    # Rounding at a bound can spoil only one of the two directions.
    second = probe(opposite) if central or first is None else None
    if first is None:
        if second is None:
            raise ValueError("No usable gradient stencil. Supply hessian_vector_function.")
        first, length, second = second, opposite, None
    if second is not None:
        base = _finite_vector(gradient(second), x.size).copy()
    elif base is None:
        base = _finite_vector(gradient(x.copy()), x.size).copy()
    other = _finite_vector(gradient(first), x.size)
    with np.errstate(over="ignore", invalid="ignore"):
        product = (other - base) / (2 * length if second is not None else length) * scale
    if not np.all(np.isfinite(product)):
        raise ValueError("The Hessian-vector product is not finite.")
    return product


def _require_finite_gradient(gradient: FloatArray) -> None:
    """Raise ValueError that names the first gradient entry that is not finite."""
    nonfinite = np.flatnonzero(~np.isfinite(gradient))
    if nonfinite.size:
        raise ValueError(
            "finite-difference derivative of output 0 with respect to design variable "
            f"{int(nonfinite[0])} is not finite; its difference quotient leaves the float64 range."
        )


def _require_finite_hessian(hessian: FloatArray) -> None:
    """Raise ValueError that names the first Hessian entry that is not finite."""
    nonfinite = np.argwhere(~np.isfinite(hessian))
    if nonfinite.size:
        row, column = (int(position) for position in nonfinite[0])
        raise ValueError(
            f"finite-difference Hessian entry ({row}, {column}) is not finite; "
            "its difference quotient leaves the float64 range."
        )


def _validate_domain(point: FloatArray, bounds: Bounds | None) -> None:
    """Require bounds of the point dimension that contain the point, before any callback runs.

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
    """Flatten one callback output and require finite values of a stable width.

    Parameters
    ----------
    value : object
        Raw callback output at one probe.
    width : int | None
        Output width of an earlier probe, or None at the first probe.

    Returns
    -------
    FloatArray
        Flattened finite output, shape (width,).

    Raises
    ------
    ValueError
        The output is not finite, or its flattened size differs from ``width``.
    """
    values = as_float_array(value, name="function").reshape(-1)
    if not np.all(np.isfinite(values)) or (width is not None and values.size != width):
        raise ValueError("function must return finite outputs with a stable width.")
    return values


def _finite_scalar(value: object) -> float:
    """Require exactly one finite callback value and return it as a float.

    Raises
    ------
    ValueError
        The output is not finite or does not hold exactly one value.
    """
    values = _finite_vector(value, 1)
    return float(values[0])


def _validated_curvature_tolerance(value: float) -> float:
    """Return the curvature tolerance after checking that it is finite and nonnegative.

    A negative tolerance would accept negative curvature, which makes the updated matrix
    indefinite.

    Raises
    ------
    TypeError, ValueError
        The value is not one real number. ValueError also when it is negative or not finite.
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
    form: InverseUpdateForm = "product",
) -> tuple[FloatArray, bool]:
    """Apply a guarded BFGS update to an inverse-Hessian approximation.

    The update satisfies the inverse secant condition ``H_new @ y = s`` (see the module
    docstring). A pair with too little curvature, or an update that leaves the float64 range,
    is skipped. :func:`bfgs_inverse_update_with_record` makes the same decision and also
    returns the reason.

    Parameters
    ----------
    inverse_hessian : object
        Current symmetric inverse-Hessian approximation H, shape (n, n).
    step : object
        Design change s, n real values.
    gradient_change : object
        Gradient change y, n real values.
    curvature_tolerance : float
        Finite relative curvature threshold t >= 0; default ``1e-12``. The update requires
        ``s @ y > t * norm(s) * norm(y)``. This guard rejects too little or negative curvature
        and nearly orthogonal pairs, which would make the matrix indefinite or badly
        conditioned.
    form : {"product", "rank-two"}
        Arithmetic of the update; default ``"product"``. ``"product"`` forms
        ``(I - rho s y.T) H (I - rho y s.T) + rho s s.T`` with two dense matrix products,
        O(n**3) work. ``"rank-two"`` forms the equal expanded formula
        ``H - (u (Hy).T + (Hy) u.T) + (1 + y.T Hy / (s.T y)) u s.T`` with ``u = s / (s.T y)``:
        one matrix-vector product and three outer products, O(n**2) work. Tradeoff: the forms
        agree only in exact arithmetic. Iterates can differ in the last bits, and at extreme
        magnitudes an intermediate overflow, and so the returned flag, can differ. The product
        form is a congruence of H, so it keeps positive definiteness more robustly under
        rounding.

    Returns
    -------
    tuple[FloatArray, bool]
        The symmetrized updated matrix and True, or an unchanged copy of H and False.

    Raises
    ------
    ValueError
        ``curvature_tolerance`` is negative or not finite, or ``form`` is not a listed name.

    See Also
    --------
    bfgs_inverse_update_with_record : The same update with the skip reason and the terms.

    Notes
    -----
    Rounding makes the computed update slightly unsymmetric, so the function returns
    ``0.5 * H + 0.5 * H.T``. Halving before the addition keeps every finite entry finite;
    ``0.5 * (H + H.T)`` can overflow at entries near the float64 maximum. The finiteness test
    follows the symmetrization, so True always comes with a finite matrix. A skipped update
    keeps the previous matrix, so a run keeps a finite positive definite matrix.
    """
    matrix, record = bfgs_inverse_update_with_record(
        inverse_hessian,
        step,
        gradient_change,
        curvature_tolerance=curvature_tolerance,
        form=form,
    )
    return matrix, record.applied


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BfgsInverseUpdateRecord(ImmutableArrayRecord):
    """Decision and terms of one guarded BFGS inverse-Hessian update.

    :func:`bfgs_inverse_update_with_record` returns this record with the next matrix. With
    ``u = s / (y @ s)`` and ``c = 1 + (y @ H @ y) / (y @ s)``, the update is
    ``H_new = H + c * outer(u, s) - (outer(u, H @ y) + outer(H @ y, u))``, followed by
    symmetrization. The record calls the three parts ``first_term``, ``second_term``, and
    ``third_term``, so a reader can see which part dominates.

    Attributes
    ----------
    applied : bool
        True when the returned matrix is the updated one.
    skip_reason : BfgsSkipReason | None
        None when applied. Otherwise the first failed check, in this order:

        1. ``"no-change"``: every entry of the step s, or of the gradient change y, is zero.
           Such a pair carries no curvature information.
        2. ``"nonfinite"``: the curvature ``y @ s`` is NaN or infinite. An overflow is an
           arithmetic failure, not a curvature verdict, so this check comes first.
        3. ``"curvature"``: ``not curvature > curvature_threshold``. The negated comparison
           also skips a NaN threshold, which occurs for ``t = 0`` when the product of the
           norms overflows.
        4. ``"nonfinite"``: the symmetrized updated matrix has a NaN or infinite entry.
    curvature : float
        Secant curvature ``y @ s`` as computed, also when it is not finite.
    curvature_threshold : float
        ``curvature_tolerance * (norm(y) * norm(s))`` as computed; NaN or positive infinity
        when the product of the norms leaves the float64 range.
    first_term : FloatArray | None
        Copy of the current matrix H, shape (n, n).
    second_term : FloatArray | None
        ``c * outer(u, s)``.
    third_term : FloatArray | None
        ``outer(u, H @ y) + outer(H @ y, u)``.

    Notes
    -----
    The three terms are present only when the caller asked for them and the update arithmetic
    ran: for an applied update, or for a ``"nonfinite"`` skip of the updated matrix. Otherwise
    they are None, which means unavailable, not zero. A term can hold infinity after an
    overflow. The terms rebuild the ``"rank-two"`` update bit for bit; the ``"product"``
    update equals them only in exact arithmetic.
    """

    applied: bool
    skip_reason: BfgsSkipReason | None
    curvature: float
    curvature_threshold: float
    first_term: FloatArray | None = None
    second_term: FloatArray | None = None
    third_term: FloatArray | None = None


def bfgs_inverse_update_with_record(
    inverse_hessian: object,
    step: object,
    gradient_change: object,
    *,
    curvature_tolerance: float = 1e-12,
    form: InverseUpdateForm = "product",
    include_terms: bool = False,
) -> tuple[FloatArray, BfgsInverseUpdateRecord]:
    """Apply a guarded BFGS inverse-Hessian update and record why it was applied or skipped.

    The function makes the decision and returns the matrix of :func:`bfgs_inverse_update`. It
    also returns a :class:`BfgsInverseUpdateRecord`, which lists the checks and their order. A
    skipped update returns an unchanged copy of H. The norms and the curvature are computed
    with overflow and invalid-value warnings off, because the record reports such a failure.

    Parameters
    ----------
    inverse_hessian : object
        Current symmetric inverse-Hessian approximation H, shape (n, n).
    step : object
        Design change s, n real values.
    gradient_change : object
        Gradient change y, n real values.
    curvature_tolerance : float
        Finite relative curvature threshold t >= 0; default ``1e-12``. See
        :func:`bfgs_inverse_update`.
    form : {"product", "rank-two"}
        Arithmetic of the update; default ``"product"``. See :func:`bfgs_inverse_update`.
    include_terms : bool
        False (default) leaves the three terms None. True stores them when the update
        arithmetic ran. Tradeoff: the record then holds three more n-by-n matrices, and with
        ``form="product"`` the function computes them separately, O(n**2) extra work.

    Returns
    -------
    matrix : FloatArray
        Symmetrized updated inverse Hessian, or an unchanged copy of H.
    record : BfgsInverseUpdateRecord
        Decision, skip reason, curvature, threshold, and optional terms.

    Raises
    ------
    TypeError
        ``include_terms`` is not a bool.
    ValueError
        ``curvature_tolerance`` is negative or not finite, or ``form`` is not a listed name.

    Examples
    --------
    >>> import numpy as np
    >>> matrix, record = bfgs_inverse_update_with_record(np.eye(2), [1.0, 0.0], [-1.0, 0.0])
    >>> record.applied, record.skip_reason, record.curvature
    (False, 'curvature', -1.0)
    """
    curvature_tolerance = _validated_curvature_tolerance(curvature_tolerance)
    form = parse_choice(form, ("product", "rank-two"), name="form")
    if not isinstance(include_terms, bool):
        raise TypeError("include_terms must be a boolean.")
    matrix = as_float_array(inverse_hessian, name="inverse_hessian")
    step_vector = as_float_array(step, name="step").reshape(-1)
    gradient_difference = as_float_array(gradient_change, name="gradient_change").reshape(-1)
    # The record reports an overflow or a NaN, so the arithmetic emits no warning.
    with np.errstate(over="ignore", invalid="ignore"):
        curvature = float(gradient_difference @ step_vector)
        scale = np.linalg.norm(gradient_difference) * np.linalg.norm(step_vector)
        threshold = float(curvature_tolerance * scale)

    def skipped(reason: BfgsSkipReason) -> tuple[FloatArray, BfgsInverseUpdateRecord]:
        """Return an unchanged copy of H and the record of a skip before the update arithmetic."""
        record = BfgsInverseUpdateRecord(
            applied=False,
            skip_reason=reason,
            curvature=curvature,
            curvature_threshold=threshold,
        )
        return matrix.copy(), record

    if not np.any(step_vector) or not np.any(gradient_difference):
        return skipped("no-change")
    if not np.isfinite(curvature):
        return skipped("nonfinite")
    if not curvature > threshold:
        return skipped("curvature")
    # Here curvature > threshold >= 0, so the divisions below are defined. Overflow gives a
    # matrix that is not finite; the check below skips the update.
    terms: tuple[FloatArray, FloatArray, FloatArray] | None = None
    with np.errstate(over="ignore", invalid="ignore"):
        if form == "rank-two" or include_terms:
            # Expand the product with Hy = H y and rho = 1 / (s.T y). The scaled vector
            # u = rho s carries one factor rho, so no rho**2 is formed.
            curvature_direction = matrix @ gradient_difference
            scaled_step = step_vector / curvature
            factor = 1.0 + float(gradient_difference @ curvature_direction) / curvature
            second_term = factor * np.outer(scaled_step, step_vector)
            third_term = np.outer(scaled_step, curvature_direction) + np.outer(
                curvature_direction, scaled_step
            )
            terms = (matrix, second_term, third_term)
        if form == "product":
            inverse_curvature = 1.0 / curvature
            identity = np.eye(step_vector.size)
            left = identity - inverse_curvature * np.outer(step_vector, gradient_difference)
            updated = left @ matrix @ left.T + inverse_curvature * np.outer(
                step_vector, step_vector
            )
        else:
            updated = matrix - third_term + second_term
        symmetric = 0.5 * updated + 0.5 * updated.T
    applied = bool(np.all(np.isfinite(symmetric)))
    first, second, third = terms if include_terms and terms is not None else (None, None, None)
    record = BfgsInverseUpdateRecord(
        applied=applied,
        skip_reason=None if applied else "nonfinite",
        curvature=curvature,
        curvature_threshold=threshold,
        first_term=first,
        second_term=second,
        third_term=third,
    )
    return (symmetric if applied else matrix.copy()), record


def dfp_inverse_update(
    inverse_hessian: ArrayLike,
    step: ArrayLike,
    gradient_change: ArrayLike,
    *,
    curvature_tolerance: float = 1e-12,
    form: InverseUpdateForm = "product",
) -> tuple[FloatArray, bool]:
    """Apply a guarded Davidon-Fletcher-Powell update to an inverse-Hessian approximation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The module docstring derives the inverse secant condition. The update requires positive
    finite model curvature ``y @ H @ y``, sufficient observed curvature and a finite result.

    Parameters
    ----------
    inverse_hessian : ArrayLike
        Symmetric positive definite approximation H of shape (n, n).
    step : ArrayLike
        Design change s, n real values.
    gradient_change : ArrayLike
        Gradient change y, n real values.
    curvature_tolerance : float, default=1e-12
        Finite threshold t >= 0. The update requires ``s @ y > t * norm(s) * norm(y)``.
    form : {"product", "rank-two"}, default="product"
        The product form uses ``P @ H @ P.T``. Tradeoff: the rank-two form reduces the work
        from cubic to quadratic in n. Subtraction can lose positive definiteness through rounding.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetrized updated matrix and True, or an unchanged copy of H and False for a skip.

    Raises
    ------
    TypeError, ValueError
        An input is not real, the sizes disagree, or a control is outside its domain.

    Examples
    --------
    >>> import numpy as np
    >>> matrix, applied = dfp_inverse_update(np.eye(2), [1, 0], [2, 1])
    >>> applied and np.allclose(matrix @ [2, 1], [1, 0])
    True
    """
    curvature_tolerance = _validated_curvature_tolerance(curvature_tolerance)
    form = parse_choice(form, ("product", "rank-two"), name="form")
    matrix = as_float_array(inverse_hessian, name="inverse_hessian", ndim=2)
    s = as_float_array(step, name="step").reshape(-1)
    y = as_float_array(gradient_change, name="gradient_change").reshape(-1)
    if matrix.shape != (s.size, s.size) or y.size != s.size:
        raise ValueError("inverse_hessian, step and gradient_change must have the same dimension.")

    with np.errstate(over="ignore", invalid="ignore"):
        curvature = float(y @ s)
        threshold = curvature_tolerance * (np.linalg.norm(y) * np.linalg.norm(s))
        if not np.isfinite(curvature) or not curvature > threshold:
            return matrix.copy(), False
        v = matrix @ y
        model_curvature = float(y @ v)
        if not np.isfinite(model_curvature) or model_curvature <= 0.0:
            return matrix.copy(), False

        # Remove the old response to y, then impose H_new @ y = s.
        if form == "product":
            projection = np.eye(s.size) - np.outer(v / model_curvature, y)
            reduced = projection @ matrix @ projection.T
        else:
            reduced = matrix - np.outer(v / model_curvature, v)
        updated = reduced + np.outer(s / curvature, s)
        symmetric = 0.5 * updated + 0.5 * updated.T
    if not np.all(np.isfinite(symmetric)):
        return matrix.copy(), False
    return symmetric, True


@dataclass(frozen=True, slots=True, kw_only=True)
class BfgsUpdateRecord:
    """Decision and curvature of one Powell-damped BFGS update of a Hessian approximation.

    :func:`damped_bfgs_hessian_update` returns this record with the updated matrix. SQP keeps
    it in each iteration record, so a reader can see when a step had too little curvature and
    how strongly the update was damped.

    Attributes
    ----------
    skipped : bool
        True when the update was not applied: the design change is zero, or the model
        curvature ``s.T @ B @ s`` is not positive. The matrix is then returned unchanged.
    damping : float
        Powell damping factor theta in (0, 1]. One means the plain BFGS update; a smaller value
        means that the step had less than 0.2 times the model curvature. One for a skipped
        update.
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
    """Apply one Powell-damped BFGS update to a Hessian approximation.

    The module docstring explains Powell damping. A step with too little or negative
    curvature is damped, not skipped. Only a zero step, or a model curvature ``s.T @ B @ s``
    that is not positive, skips the update. The function returns ``0.5 * B + 0.5 * B.T`` of
    the updated matrix.

    Parameters
    ----------
    hessian : object
        Current Hessian approximation B, a symmetric positive definite real matrix, shape
        (n, n).
    step : object
        Design change ``s = x_next - x_current``, n real values.
    gradient_change : object
        Gradient change y, n real values. For a Lagrangian Hessian, use
        ``y = grad_L(x_next, lambda_next) - grad_L(x_current, lambda_next)``: both gradients
        with the newest multipliers.

    Returns
    -------
    tuple[FloatArray, BfgsUpdateRecord]
        Updated symmetric positive definite matrix, shape (n, n), or an unchanged copy when
        skipped, and the update record.

    Raises
    ------
    FloatingPointError
        The updated matrix is not finite.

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

    A step that the float64 design can represent is real motion, however small. Only a step
    within a few units in the last place cannot change the stored design. The tolerance of
    coordinate i is ``10 * spacing(max_j abs(reference[j, i]))``, where ``spacing(a)`` is the
    gap from a to the next larger float64 value; an empty reference uses ``10 * spacing(0)``.
    Each coordinate keeps its own scale, so a large coordinate cannot hide the motion of a
    small one.

    Parameters
    ----------
    step : object
        Design change, shape (n_variables,).
    reference : object
        Designs that set the rounding scale, for example the current and the candidate design:
        one vector of shape (n_variables,) or rows of shape (n_reference, n_variables).

    Returns
    -------
    tuple[bool, float, FloatArray]
        The decision, the Euclidean step norm, and the tolerance of each coordinate, shape
        (n_variables,).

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
