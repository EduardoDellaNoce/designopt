# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Approximate bounded derivatives, store their relative steps, and update Hessian approximations.

The module uses polynomial finite difference weights, a guarded Broyden-Fletcher-Goldfarb-Shanno
(BFGS) inverse update, and a Powell-damped direct BFGS update. One-sided probes preserve endpoint
domains; curvature checks and damping keep the updated matrices positive definite.

Supported numeric domain: ordinary engineering magnitudes in double precision.
Coordinate i uses the step h_i = relative_step_i * max(abs(x_i), typical_x_i). The relative
step and the typical magnitude ``typical_x`` are one scalar or one value per design variable.
The solvers can also select the absolute step h_i = step_i (``use_relative_step_size=False``)
and general stencils of :mod:`designoptpy.core.numdiff` (``*_relative_points`` options).
Each derivative uses the nominal unit weights of its stencil, the textbook three-point weights,
or on request the two-point weights of a one-sided first difference.
The weighted sum of value differences is divided by h after the summation. The division happens
once for a first derivative and twice for a second derivative. For a mixed entry, it happens
first by the smaller and then by the larger of the two steps. No h**2 is formed, so a step whose
square is not a normal float64 number stays usable. The sums are not rescaled when they leave the
float64 range.
A stencil raises ValueError that names relative_step and the design variable in two cases.
In the first case, the distinct finite probes of the stencil (three, or two for the two-point
stencil) do not fit inside the bounds. A box one
floating-point spacing wide is an example. In the second case, float64 rounding moves a probe
from its nominal offset o by more than ``max(1e-6 * abs(o), 32 * spacing(max abs(o)))`` in units
of h. The nominal weights then do not describe the evaluated points. A step near the rounding
scale of the coordinate is an example.
A derivative that is not finite raises ValueError that names its entry.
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

A three-point first difference has truncation error ``O(h**2)`` and rounding error
``O(eps / h)``, where eps is the float64 machine epsilon (about ``2.2e-16``). The two errors
balance near ``h = eps**(1/3)``.
"""

TWO_POINT_GRADIENT_STEP = float(np.sqrt(np.finfo(np.float64).eps))
"""Matching relative step of the two-point first difference, ``sqrt(eps)``, about ``1.5e-8``.

A two-point first difference has truncation error ``O(h)`` and rounding error ``O(eps / h)``.
The two errors balance near ``h = sqrt(eps)``, where the relative error is about ``1e-8``.
"""

FirstDerivativeStencil = Literal["three-point", "two-point"]
"""First-derivative stencil of the gradient and Jacobian functions."""

InverseUpdateForm = Literal["product", "rank-two"]
"""Arithmetic form of :func:`bfgs_inverse_update`: ``"product"`` or ``"rank-two"``."""

BfgsSkipReason = Literal["no-change", "curvature", "nonfinite"]
"""Reason why :func:`bfgs_inverse_update_with_record` skipped an update.

``"no-change"``: the step or the gradient change is zero. ``"curvature"``: the secant curvature
is not above its threshold. ``"nonfinite"``: the curvature or the updated matrix is not finite.
"""

DEFAULT_HESSIAN_STEP = 1e-4
"""Default relative step of second derivatives, ``1e-4``.

A three-point second difference has truncation error ``O(h**2)`` and rounding error
``O(eps / h**2)``. The two errors balance near ``h = eps**(1/4)``, about ``1.2e-4``.
"""


def _stencil_table(
    offsets: list[float], first: list[float], second: list[float]
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return one read-only nominal stencil: offsets, both weight sets, and offset tolerances.

    The tolerance of offset o is ``max(1e-6 * |o|, 32 * spacing(max |o|))`` in units of h. It
    depends only on the nominal offsets, so the table stores it once.

    Parameters
    ----------
    offsets : list[float]
        Nominal probe offsets in units of h, in ascending order.
    first, second : list[float]
        Nominal first- and second-derivative weights, one per offset; the second list is
        empty for a two-point stencil, which has no second-derivative weights.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Read-only arrays: the offsets, the first weights, the second weights, and the largest
        accepted rounding shift of each offset.
    """
    nominal = np.array(offsets)
    tolerance = np.maximum(1e-6 * np.abs(nominal), 32.0 * np.spacing(np.max(np.abs(nominal))))
    table = (nominal, np.array(first), np.array(second), tolerance)
    for array in table:
        array.setflags(write=False)
    return table


# Nominal three-point stencils: offsets in units of h, and unit weights. The first-derivative
# weights w satisfy sum(w) = 0, sum(w * o) = 1, and sum(w * o**2) = 0; the second-derivative
# weights v satisfy sum(v) = 0, sum(v * o) = 0, and sum(v * o**2) = 2. These moment equations
# make the weights exact for every quadratic polynomial. A derivative is sum(w * (f - f0)) / h or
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
    """Store the finite-difference steps and stencils of the constrained point algorithms.

    The options of sequential linear programming (SLP), sequential quadratic programming (SQP),
    the method of moving asymptotes (MMA), and the penalty method take this policy, and the
    stationarity check of the SciPy adapters takes it too. The methods differentiate the
    objective, the stacked constraint residuals, and the SQP Hessian with these controls. The
    meaning of each step follows ``use_relative_step_size``: by default coordinate ``i`` uses the
    physical step ``step * max(abs(x_i), typical_x_i)``, so perturbations remain meaningful
    near zero and at large coordinates. With ``use_relative_step_size=False`` it uses the
    absolute step ``step`` at every design.

    Attributes
    ----------
    gradient_step, jacobian_step : float
        Positive finite real scalar steps of the objective gradient and of the constraint
        Jacobian, defaulting to ``cbrt(float64 epsilon)`` (:data:`DEFAULT_GRADIENT_STEP`, about
        ``6.1e-6``). Here epsilon is the float64 machine precision, about ``2.2e-16``. Set the
        step to match a general stencil; the default fits the three-point stencil.
    hessian_step : float
        Positive finite real scalar step of the numerical SQP Hessian, defaulting to ``1e-4``
        (:data:`DEFAULT_HESSIAN_STEP`).
    first_derivative_stencil : {"three-point", "two-point"}
        Stencil of the finite-difference gradients and Jacobians that SLP, SQP, and MMA
        estimate in each iteration; default ``"three-point"``. The final stationarity check of
        the constrained methods keeps the three-point stencil.
        ``"two-point"`` uses one one-sided probe per free coordinate instead of two, so a
        numerical first derivative costs about half the rows. Tradeoff: the truncation error
        grows from ``O(h**2)`` to ``O(h)``. Set the step to
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP` (``sqrt(eps)``) for a
        relative error near ``1e-8``; the default step gives about ``6e-6``. The stationarity
        test then uses the less accurate derivative, so iterates, counts, and statuses near a
        tolerance can change.
    gradient_relative_points, jacobian_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal three-point or two-point stencils. A tuple of at least
        two distinct integers selects a general stencil of
        :func:`designoptpy.core.numdiff.gradient` for the objective gradient or the constraint
        Jacobian of each SLP, SQP, and MMA iteration, with the policy step, step mode,
        ``typical_x``, row cap, the problem bounds, and the known value at the design. Near a
        bound the stencil shifts and its step shrinks, as in the core function. It raises
        ValueError with ``first_derivative_stencil="two-point"``. The final stationarity check
        keeps the nominal three-point stencil. Tradeoff: a wider stencil costs more rows per
        derivative, and its step should match the stencil, because the step defaults do not
        depend on the stencil; for example the five-point central stencil ``(-2, -1, 0, 1, 2)``
        balances its errors near ``eps**(1/5)``.
    hessian_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal three-point Hessian stencil. A tuple of at least three
        distinct integers selects a general stencil of :func:`designoptpy.core.numdiff.hessian`
        for the numerical SQP Hessian, with ``hessian_step``, the step mode, ``typical_x``, the
        row cap, the problem bounds, and the known center value when
        ``SqpOptions.reuse_observations`` is True. It raises ValueError with
        ``two_probe_mixed_derivatives=True``. Tradeoff: a wider stencil costs about
        ``(k - 1)**2`` rows per coordinate pair for ``k`` offsets.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the design coordinates, one scalar or one value per
        design variable; default ``1.0``, which gives the step scale ``max(abs(x_i), 1)``.
        Only relative steps use it. The steps of this policy stay scalar, so ``typical_x`` gives
        one physical step per coordinate: with finite bounds, ``use_relative_step_size=True``,
        and ``typical_x_i >= max(abs(lower_i), abs(upper_i))``, coordinate ``i`` uses the
        constant step ``step * typical_x_i`` at every design inside the bounds.
    use_relative_step_size : bool
        True (default) scales each step by ``max(abs(x_i), typical_x_i)``. False uses the
        absolute step ``step`` at every design, for every finite-difference derivative of the
        policy, nominal or general; ``typical_x`` is then unused. Tradeoff: an absolute step can
        round away at a large coordinate; the stencil check then raises ValueError.
    evaluation_batch_size : int | None
        Largest number of probe rows in one callback call; default ``1``, one probe design per
        call. None sends all probe designs of one sweep to the callback in one call: the
        objective gradient, the constraint Jacobian, the SQP Hessian, and the final stationarity
        check each make one call per sweep and callback instead of up to two calls per free
        coordinate (about ``2 * n**2`` for a Hessian). An integer ``k >= 2`` cuts each sweep into
        consecutive calls of at most ``k`` rows. The derivative is the same for a callback that
        treats its rows independently. Tradeoffs: an evaluation budget admits or denies each
        call, so with large calls a run near its row limit stops before it spends the remaining
        rows (the status stays ``MAX_EVALUATIONS``), the batch counts fall, and a callback whose
        batch arithmetic differs at rounding level gives other last bits. A callback that
        accepts only one design per call needs ``1``. :func:`finite_difference_jacobian`
        describes the batch form.
    two_probe_mixed_derivatives : bool
        False (default) estimates each mixed entry of the SQP Hessian with four corner
        probes per pair of central coordinates. True uses the two-probe mixed formula of
        :func:`~designoptpy.point.differentiation.finite_difference_hessian`: an interior
        Hessian then costs ``n**2 + n`` objective rows instead of ``2 n**2``. Tradeoff: the
        truncation error gains ``h_i h_j f_iijj / 4`` and the worst-case rounding error is about
        three times larger, so iterates, iteration counts, and statuses can change.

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
    :func:`designoptpy.core.numdiff.gradient` and :func:`designoptpy.core.numdiff.hessian`
    compute the general stencils of this policy.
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
        """Validate the steps, the stencils, the step mode, and the row cap.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`DerivativePolicy`.

        Returns
        -------
        None
            The method validates and initializes this DerivativePolicy instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            If ``use_relative_step_size`` or ``two_probe_mixed_derivatives`` is not a boolean,
            if ``evaluation_batch_size`` is not None or an integer, or if a stencil offset is a
            Boolean or not an integer.
        ValueError
            If a step is Boolean, nonreal, NaN, infinite, nonpositive, or nonscalar, if
            ``typical_x`` is not positive and finite, if the stencil is not a listed name, if
            ``evaluation_batch_size`` is below one, if offsets repeat or are too few, or if
            general offsets conflict with the two-point stencil or the two-probe mixed formula.
        """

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
    """Validate a positive finite scalar or a vector with one value per design variable.

    Finite-difference steps and typical magnitudes apply per coordinate. A scalar applies to
    every coordinate; a vector holds one entry per design variable. The options record does not
    know the problem dimension, so the derivative functions check the vector length later.

    Parameters
    ----------
    value : object
        Candidate real scalar or one-dimensional array.
    name : str
        Field name used in the error messages.

    Returns
    -------
    float | FloatArray
        The scalar as ``float``, or the vector as a float64 array.

    Raises
    ------
    ValueError
        The value is complex, has more than one axis, is empty, or holds an entry that is not
        finite and positive.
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

    Parameters
    ----------
    value : object
        None, or a sequence of Python or NumPy integers.
    name : str
        Field name used in the error messages.
    minimum : int
        Smallest number of offsets: two for a first derivative, three for a Hessian.

    Returns
    -------
    tuple[int, ...] | None
        The offsets as a tuple of built-in integers in the supplied order, or None.

    Raises
    ------
    TypeError
        The value is not a sequence, or an offset is a Boolean or not an integer.
    ValueError
        The offsets repeat, or there are fewer than ``minimum``.

    Notes
    -----
    Only distinct offsets give a solvable system of polynomial moment equations. A first
    derivative needs two of them and a second derivative three. The moment and
    representability checks of the weights run later, in :mod:`designoptpy.core.numdiff`.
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
    """Validate the row cap per callback call of the solver finite differences.

    Parameters
    ----------
    value : object
        None, or a Python or NumPy integer of at least one.

    Returns
    -------
    int | None
        The cap as a built-in integer, or None for one call per sweep.

    Raises
    ------
    TypeError
        The value is a Boolean, a float, or another non-integer.
    ValueError
        The value is below one.
    """
    return None if value is None else validate_integer(value, "evaluation_batch_size", minimum=1)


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
    base_step: float,
    typical_x: float,
    bounds: Bounds | None,
    *,
    two_point: bool = False,
    use_relative_step_size: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Return bounded probe offsets, nominal unit weights, and the step.

    The function returns the probes, weights, and step for one design coordinate. The caller has
    validated ``base_step`` and ``typical_x``. The step is
    h = base_step * max(abs(x_i), typical_x), or h = base_step with
    ``use_relative_step_size=False``. An interior coordinate uses the nominal offsets
    (-1, 0, 1) in units of h. Near a bound, the offsets (0, 1, 2) or (-2, -1, 0) use the available
    side, and h shrinks to at most half the available span. When neither side holds the central
    stencil, as in an interval narrower than 2 h, the function uses the side with more room.
    Ties use the upper side. Otherwise a design at the upper bound of such an interval would get
    a step of zero. A fixed coordinate returns zero weights and step zero, because no independent
    movement is allowed.

    With ``two_point`` the function returns a two-point first-difference stencil instead: the
    offsets (0, 1) when h fits above the point, else (-1, 0) when it fits below. When it fits on
    neither side, h shrinks to the larger side, with ties on the upper side.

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
    base_step : float
        Validated positive finite step control of this coordinate: a relative step, or an
        absolute step with ``use_relative_step_size=False``.
    typical_x : float
        Validated positive finite typical magnitude of this coordinate. Only relative steps use
        it.
    bounds : Bounds | None
        Design bounds that every probe must respect, or None for no bounds.
    two_point : bool
        True returns a two-point first-difference stencil; False (default) a three-point one.
    use_relative_step_size : bool
        True (default) scales ``base_step`` by ``max(abs(x_i), typical_x)``; False uses it as
        the absolute step. The error messages name ``relative_step`` or ``absolute step``.

    Returns
    -------
    offsets : FloatArray
        Probe offsets from ``point[index]``, shape (3,), or (2,) for a two-point stencil, after
        float64 rounding of the probes. A fixed coordinate returns one zero offset, shape (1,).
    first_weights : FloatArray
        Nominal unit weights w: ``sum(w * (f - f0)) / h`` is the first derivative. The array is
        read-only, because it is the module table.
    second_weights : FloatArray
        Nominal unit weights v: ``sum(v * (f - f0)) / h / h`` is the second derivative. The array
        is read-only, and empty for a two-point stencil.
    step : float
        The step h, positive; zero for a fixed coordinate.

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
    per probe. The caller passes ``point`` after one ``bounds.clip``, so the coordinates that the
    probe does not move already hold their clipped values. The clip of a design inside the bounds
    changes only the sign of a zero coordinate at a zero bound: ``numpy.clip`` returns the bound
    when a value equals it, so ``-0.0`` at the bound ``0.0`` becomes ``0.0``. The function clips
    each moved coordinate with the same rule. This clip also removes a last-bit rounding of
    ``x_i + offset`` past a bound.

    Parameters
    ----------
    point : FloatArray
        Design vector inside ``bounds`` after ``bounds.clip``, shape (n_variables,).
    moves : tuple[tuple[int, float], ...]
        Pairs (coordinate, offset) of the probe; a Hessian mixed probe moves two coordinates.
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
    """Evaluate all design rows in one callback call and validate one output row per design.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Batch callback: design rows of shape (n_rows, n_variables) to an array of shape
        (n_rows, n_outputs), or of shape (n_rows,) for one output per row.
    rows : FloatArray
        Design rows, shape (n_rows, n_variables), with at least one row.
    width : int | None
        Output width that the rows must have, or None to accept the width of this call.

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
    """Select the callback form of a nominal sweep for a row cap per call.

    The solver options cap the rows of one callback call with ``evaluation_batch_size``. The
    nominal sweeps know two callback forms: one design per call (``batched=False``) and all
    designs in one call (``batched=True``). This function maps the cap onto them.

    Parameters
    ----------
    single : Callable[[FloatArray], ArrayLike] | Callable[[FloatArray], float]
        Callback of one design vector, for example ``ObjectiveEvaluator.scalar``.
    rows : Callable[[FloatArray], ArrayLike] | None
        Callback of design rows, for example ``ObjectiveEvaluator.values``. It may be None only
        with ``evaluation_batch_size=1``.
    evaluation_batch_size : int | None
        ``1`` evaluates one design per call through ``single``; None sends the whole sweep in
        one call to ``rows``; an integer ``k >= 2`` cuts the sweep into consecutive calls of at
        most ``k`` rows of ``rows``.

    Returns
    -------
    callback : Callable
        The callback to pass to the sweep.
    batched : bool
        The ``batched`` flag of the sweep.

    Raises
    ------
    ValueError
        ``rows`` is None while the cap is not ``1``.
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
    """Return a row callback that evaluates its rows in consecutive calls of at most ``size``.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Callback of design rows that returns one output row per design.
    size : int
        Positive largest number of rows in one call of ``function``.

    Returns
    -------
    Callable[[FloatArray], FloatArray]
        Callback of design rows that returns the stacked outputs, shape ``(n_rows, n_outputs)``.
        Each call of ``function`` is a separate call, so an evaluation budget admits or denies
        each one on its own.
    """

    def evaluate(designs: FloatArray) -> FloatArray:
        """Evaluate the rows in chunks and stack the outputs.

        Parameters
        ----------
        designs : FloatArray
            Design rows, shape ``(n_rows, n_variables)``, with at least one row.

        Returns
        -------
        FloatArray
            Finite outputs, shape ``(n_rows, n_outputs)``.

        Raises
        ------
        ValueError
            A chunk returns another number of rows, another width, or a value that is not
            finite.
        """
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
    solver passes its accounted row evaluator, so every row counts in the evaluation budget, and
    a denied row raises the budget error of the solver. The known value at ``point`` is the
    ``base_value`` of the core function, so a stencil that uses offset zero needs no row there.

    A core plan without rows (no free coordinate) still makes one call with zero rows, to
    declare the output width. The function answers that call itself with an empty
    ``(0, output_width)`` array, without a callback call or a budget reservation, so a design
    without a free coordinate costs no batch.

    Parameters
    ----------
    rows : Callable[[FloatArray], ArrayLike]
        Accounted callback of design rows, one output row per design.
    point : FloatArray
        Design vector inside ``bounds``, shape ``(n_variables,)``.
    order : {1, 2}
        Derivative order: 1 for a gradient or Jacobian, 2 for a Hessian.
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
        True keeps the evaluation trace in the returned result.

    Returns
    -------
    DerivativeResult
        Core result of the single design. Its trace is empty without ``retain_record``. Its
        ``batch_metadata`` is always empty: the solver callbacks supply no call metadata, so
        solver records keep none.

    Raises
    ------
    ValueError
        The core function rejects the stencil, the steps, or the outputs.
    """

    def answer(designs: FloatArray) -> object:
        """Evaluate the rows, and answer a zero-row call without a callback.

        Parameters
        ----------
        designs : FloatArray
            Design rows, shape ``(n_rows, n_variables)``.

        Returns
        -------
        object
            Callback outputs, or an empty ``(0, output_width)`` array for zero rows.
        """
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
    """Approximate the gradient of a scalar function within its design domain.

    The function returns one derivative per design coordinate for a finite scalar objective.
    It uses central three-point weights inside bounds and one-sided weights near an endpoint,
    or one-sided two-point weights with ``stencil="two-point"``.
    A fixed coordinate contributes zero because no independent movement is allowed.
    The function evaluates the objective once at ``point``, or not at all when ``value_at_point``
    is supplied. Then it evaluates the objective twice for each coordinate that is not fixed,
    or once with the two-point stencil.
    By default each evaluation is one callback call with one design vector. With
    ``batched=True`` all these designs go to the callback in one call, as rows of one matrix;
    :func:`finite_difference_jacobian` describes this batch form.
    The step is always relative. For an absolute step, a general stencil, a row budget, or a
    cap on the rows per call, use :func:`designoptpy.core.numdiff.gradient`.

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
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar objective callback evaluated at one design vector. With ``batched=True``,
        a callback that maps design rows, shape ``(n_rows, n_variables)``, to one finite value
        per row, shape ``(n_rows,)``.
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
    batched : bool
        False (default) calls ``function`` once per design vector. True calls it once with all
        designs of the stencil as rows. See :func:`finite_difference_jacobian`.
    stencil : {"three-point", "two-point"}
        First-derivative stencil; default ``"three-point"``. ``"two-point"`` uses the one-sided
        difference ``(f(x + h e_i) - f(x)) / h``, or ``(f(x) - f(x - h e_i)) / h`` for a
        coordinate without room above, with one probe per coordinate instead of two. Tradeoff:
        the truncation error grows from ``O(h**2)`` to ``O(h)``. Its matching step is
        :data:`TWO_POINT_GRADIENT_STEP`, ``sqrt(eps)``, with a relative error near ``1e-8``
        instead of about ``4e-11`` for the three-point stencil at ``cbrt(eps)``; with the default
        step ``cbrt(eps)`` the two-point error is near ``6e-6``.

    Returns
    -------
    FloatArray
        Gradient vector with one entry per design coordinate.

    Raises
    ------
    TypeError
        ``batched`` is not a boolean.
    ValueError
        If an input or callback output is invalid, ``stencil`` is not a listed name, the
        stencil is outside the supported numeric domain, or a derivative is not finite. The
        module docstring states the domain.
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
    """Run the nominal gradient sweep of :func:`finite_difference_gradient` with a step mode.

    The function wraps the scalar objective as a one-output function and runs
    :func:`_jacobian_sweep`. The solvers call it directly, because the public function keeps its
    relative ``relative_step`` keyword.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Scalar objective of one design vector, or with ``batched`` a callback of design rows
        with one value per row.
    point : ArrayLike
        Design vector inside ``bounds``.
    base_step : float | FloatArray
        Positive finite step control, one scalar or one value per variable: relative, or
        absolute with ``use_relative_step_size=False``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the relative steps.
    bounds : Bounds | None
        Callback domain, or None.
    value_at_point : float | None
        Known objective at ``point``, or None to evaluate it.
    batched : bool
        True sends all designs of the sweep to ``function`` in one call.
    stencil : {"three-point", "two-point"}
        Nominal first-derivative stencil.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    retain_record : bool
        True also returns the finite-difference record of the sweep.

    Returns
    -------
    gradient : FloatArray
        Finite gradient, shape ``(n_variables,)``.
    record : DerivativeResult | None
        Record of the sweep (see :func:`_jacobian_sweep`), or None without ``retain_record``.

    Raises
    ------
    TypeError
        ``batched`` is not a boolean.
    ValueError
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
    """Approximate a Jacobian within the design domain, with outputs in rows.

    The function returns output derivatives in rows and design coordinate derivatives in columns.
    It approximates each derivative with polynomial weights from bounded three-point probes, or
    from two-point probes with ``stencil="two-point"``. It evaluates the callback once at
    ``point``, or not at all when ``value_at_point`` is supplied. Then it evaluates the callback
    twice for each design coordinate that is not fixed, or once with the two-point stencil.
    A one-sided stencil also has a probe at ``point``; it reuses that value instead of a second
    callback.
    Column i is ``sum(w * (f - f0)) / h_i`` with the nominal unit weights w.

    The function works in three steps: it builds the probe designs of every coordinate, it
    evaluates them, and it forms the weighted sums. By default, the evaluation calls the
    callback once per design vector, in the order of the coordinates. With ``batched=True`` it
    calls the callback once with all designs as the rows of one matrix: the point first when
    ``value_at_point`` is None, then the probes in the same order. The weights and the order of
    the sums are the same in both forms. The batch form therefore gives the same derivative for
    a callback that treats its rows independently, with one callback call instead of up to
    ``2 * n_variables + 1``. A vectorized or parallel model can evaluate the probes together.
    Tradeoffs of the batch form: a callback whose batch arithmetic differs at rounding level
    gives other last bits, and the finite-difference quotient amplifies them by ``1 / h``. An
    evaluation budget admits or denies the whole batch, so a run near its row limit stops before
    it spends the remaining rows. A callback that accepts only one design per call fails.
    The step is always relative. For an absolute step, a general stencil, a row budget, or a
    cap on the rows per call, use :func:`designoptpy.core.numdiff.gradient`.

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
    function : Callable[[FloatArray], ArrayLike]
        Scalar- or vector-valued callback to differentiate or evaluate, called with one design
        vector. With ``batched=True``, a callback that maps design rows, shape
        ``(n_rows, n_variables)``, to one output row per design, shape ``(n_rows, n_outputs)``,
        or shape ``(n_rows,)`` for one output. The function copies each output before its next
        call, so the callback can return one reused output array.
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
    batched : bool
        False (default) calls ``function`` once per design vector. True calls it once with all
        designs as rows; a design that needs no evaluation adds no row, and without any such
        design the function makes no call.
    stencil : {"three-point", "two-point"}
        First-derivative stencil; default ``"three-point"``. ``"two-point"`` uses the one-sided
        difference ``(f(x + h e_i) - f(x)) / h``, or ``(f(x) - f(x - h e_i)) / h`` for a
        coordinate without room above, with one probe per coordinate instead of two. Tradeoff:
        the truncation error grows from ``O(h**2)`` to ``O(h)``. Its matching step is
        :data:`TWO_POINT_GRADIENT_STEP`, ``sqrt(eps)``, with a relative error near ``1e-8``
        instead of about ``4e-11`` for the three-point stencil at ``cbrt(eps)``; with the default
        step ``cbrt(eps)`` the two-point error is near ``6e-6``.

    Returns
    -------
    FloatArray
        Matrix with one row per flattened output and one column per design coordinate.

    Raises
    ------
    TypeError
        ``batched`` is not a boolean.
    ValueError
        If an input or callback output is invalid, ``stencil`` is not a listed name, the
        stencil is outside the supported numeric domain, or a derivative is not finite. The
        module docstring states the domain.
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
    """Run the nominal Jacobian sweep of :func:`finite_difference_jacobian` with a step mode.

    The function builds the probe designs, evaluates them in one call per design or in one
    batched call, and forms the weighted sums, as :func:`finite_difference_jacobian` describes.
    With ``use_relative_step_size=False`` coordinate i uses the absolute step ``step[i]``.

    With ``retain_record`` it also returns the finite-difference record of the sweep, a
    :class:`designoptpy.core.numdiff.DerivativeResult`: ``values`` holds the Jacobian with shape
    ``(1, n_outputs, n_variables)``; ``evaluation_points`` and ``function_values`` hold the
    evaluated designs and their outputs in call order (a known ``value_at_point`` adds no row);
    ``relative_points`` holds the nominal offsets, ``(-1, 0, 1)`` or ``(0, 1)``; ``step_sizes``
    holds the requested physical steps, shape ``(1, n_variables)``, before they shift or shrink
    at a bound; ``evaluations`` counts the evaluated designs; ``batch_metadata`` is empty.

    Parameters
    ----------
    function : Callable[[FloatArray], ArrayLike]
        Callback of one design vector, or with ``batched`` a callback of design rows.
    point : ArrayLike
        Design vector inside ``bounds``.
    base_step : float | FloatArray
        Positive finite step control, one scalar or one value per variable: relative, or
        absolute with ``use_relative_step_size=False``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the relative steps.
    bounds : Bounds | None
        Callback domain, or None.
    value_at_point : object | None
        Known callback output at ``point``, or None to evaluate it.
    batched : bool
        True sends all designs to ``function`` in one call.
    stencil : {"three-point", "two-point"}
        Nominal first-derivative stencil.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    retain_record : bool
        True also returns the record of the sweep.

    Returns
    -------
    jacobian : FloatArray
        Finite Jacobian, shape ``(n_outputs, n_variables)``.
    record : DerivativeResult | None
        Record of the sweep, or None without ``retain_record``.

    Raises
    ------
    TypeError
        ``batched`` is not a boolean.
    ValueError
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
        Design vector, shape ``(n_variables,)``.
    steps, typical : FloatArray
        Validated step controls and typical magnitudes, shape ``(n_variables,)``.
    use_relative_step_size : bool
        True gives ``steps * max(abs(point), typical)``; False gives ``steps``.

    Returns
    -------
    FloatArray
        Requested steps, shape ``(n_variables,)``, with the arithmetic of :func:`_stencil`.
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
    """Approximate a symmetric Hessian within the design domain.

    The function returns a symmetric matrix of second derivatives for a finite scalar objective.
    It uses second derivative weights for diagonal entries and products of first derivative
    weights for mixed entries. It evaluates the objective once at ``point``, or not at all when
    ``value_at_point`` is supplied. A diagonal entry is ``sum(v * (f - f0)) / h_i / h_i``. A
    mixed entry is
    ``sum(w_i * w_j * (f - f0)) / min(h_i, h_j) / max(h_i, h_j)``; division by the smaller step
    first keeps a large step from removing the entry by underflow. By default each distinct
    probe design is one callback call. With ``batched=True`` all distinct probe designs go to
    the callback in one call, as rows of one matrix; :func:`finite_difference_jacobian`
    describes the tradeoffs of this batch form. ``two_probe_mixed=True`` selects a cheaper
    mixed formula for pairs of central coordinates. The step is always relative. For an
    absolute step, a general stencil, a row budget, or a cap on the rows per call, use
    :func:`designoptpy.core.numdiff.hessian`.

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
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar objective callback evaluated at one design vector. With ``batched=True``,
        a callback that maps design rows, shape ``(n_rows, n_variables)``, to one finite value
        per row, shape ``(n_rows,)``.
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
    batched : bool
        False (default) calls ``function`` once per distinct design vector. True calls it once
        with all distinct designs as rows.
    two_probe_mixed : bool
        False (default) uses the product stencil: four corner probes ``x +/- h_i e_i +/- h_j e_j``
        per pair of central coordinates. True uses the two-probe mixed formula for such a pair:
        ``[d(+i+j) + d(-i-j) - d(+i) - d(-i) - d(+j) - d(-j)] / (2 h_i h_j)`` with
        ``d(a) = f(x + a) - f(x)``. It reuses the four diagonal probes and evaluates only the
        two corners ``x + h_i e_i + h_j e_j`` and ``x - h_i e_i - h_j e_j``, so an interior
        Hessian costs ``n**2 + n`` rows instead of ``2 n**2``. A pair with a one-sided stencil
        keeps the product stencil. Tradeoff: both formulas are exact for quadratics with
        truncation error ``O(h**2)``, but the two-probe formula adds ``h_i h_j f_iijj / 4`` to the
        truncation error, and its worst-case rounding error is about three times larger (six
        differences with weight 1/2 instead of four with weight 1/4).

    Returns
    -------
    FloatArray
        Symmetric matrix with one row and column per design coordinate.

    Raises
    ------
    TypeError
        ``batched`` or ``two_probe_mixed`` is not a boolean.
    ValueError
        If an input or callback output is invalid, the stencil is outside the supported
        numeric domain, or a derivative is not finite. The module docstring states the domain.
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
    """Approximate the gradient and the Hessian from the probes of one Hessian stencil.

    The function returns the gradient and the symmetric Hessian of a finite scalar objective. The
    diagonal probes of the Hessian stencil are the probes of a gradient stencil with the same
    step, so the first-derivative weights give the gradient from those values. The gradient
    therefore costs no callback beyond the Hessian. It equals
    :func:`finite_difference_gradient` with the same ``relative_step``, ``typical_x``, and
    ``bounds``, up to rounding.

    The probes, weights, domain rules, the batch form, and the two-probe mixed formula are those
    of :func:`finite_difference_hessian`; the mixed formula does not change the gradient. The
    gradient uses the Hessian step, ``1e-4`` by default. Its three-point truncation error,
    ``O(h**2)``, is then larger than with the gradient default ``cbrt(eps)``. The step is
    always relative; :func:`designoptpy.core.numdiff.hessian` offers absolute steps, general
    stencils, and its ``gradient_values``.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar objective callback evaluated at one design vector, or with
        ``batched=True`` a callback that maps design rows to one finite value per row.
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
    batched : bool
        False (default) calls ``function`` once per distinct design vector. True calls it once
        with all distinct designs as rows.
    two_probe_mixed : bool
        False (default) uses four corner probes per pair of central coordinates; True uses the
        two-probe mixed formula of :func:`finite_difference_hessian`.

    Returns
    -------
    gradient : FloatArray
        Gradient vector, shape ``(n_variables,)``.
    hessian : FloatArray
        Symmetric Hessian, shape ``(n_variables, n_variables)``.

    Raises
    ------
    TypeError
        ``batched`` or ``two_probe_mixed`` is not a boolean.
    ValueError
        If an input or callback output is invalid, the stencil is outside the supported
        numeric domain, or a derivative is not finite. The module docstring states the domain.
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
    """Evaluate one bounded Hessian stencil and assemble the gradient and the Hessian.

    The function evaluates the diagonal probes of every coordinate and the mixed probes of every
    coordinate pair. The diagonal probe values give the first derivative with the weights w and
    the second derivative with the weights v. The mixed probe values give the mixed entries. Each
    sum is divided by the steps after the summation.

    The function works in three steps. It builds the probe designs, it evaluates them, and it
    forms the weighted sums. It evaluates each distinct probe design once. A one-sided stencil
    has a nonzero mixed weight at its offset zero, so its mixed probes along another coordinate
    repeat that coordinate's diagonal probes, or the point itself. The repeated design reuses
    the known value. For a deterministic function the Hessian is unchanged. The scalar form
    evaluates the distinct designs one call each, in the order of the coordinates: the diagonal
    probes of coordinate i, then the mixed probes of the pairs (i, j) with j > i. The batch form
    sends the same designs in the same order as the rows of one call.

    With ``two_probe_mixed``, a pair of central coordinates uses the two corners
    ``x + h_i e_i + h_j e_j`` and ``x - h_i e_i - h_j e_j`` and the four diagonal probes of the
    pair. The Taylor series of f around x gives
    ``d(+i+j) + d(-i-j) - d(+i) - d(-i) - d(+j) - d(-j) = 2 h_i h_j f_ij + O(h**4)``: the
    quadratic terms ``h_i**2 f_ii`` and ``h_j**2 f_jj`` cancel, and the odd terms cancel between
    each probe and its mirror. The weights 1/2 and -1/2 on these six differences then give the
    mixed entry with the same division by the steps as the product stencil.

    Parameters
    ----------
    function : Callable[[FloatArray], float] | Callable[[FloatArray], FloatArray]
        Finite scalar objective callback; with ``batched`` a callback of design rows.
    point : object
        Design point inside ``bounds``.
    base_step, typical_x : float | FloatArray
        Step controls, one scalar or one value per variable. ``base_step`` is relative, or
        absolute with ``use_relative_step_size=False``.
    bounds : Bounds | None
        Optional callback domain.
    value_at_point : float | None
        Known ``function(point)``, or None to evaluate it.
    batched : bool
        True evaluates all distinct designs in one call.
    two_probe_mixed : bool
        True uses the two-probe mixed formula for pairs of central coordinates.
    use_relative_step_size : bool
        True scales the step by ``max(abs(x_i), typical_x_i)``; False uses it as is.
    retain_record : bool
        True also returns the finite-difference record of the sweep.

    Returns
    -------
    gradient, hessian : FloatArray
        Unchecked gradient, shape ``(n,)``, and symmetric Hessian, shape ``(n, n)``. Entries
        can be infinite after overflow; the callers check them.
    record : DerivativeResult | None
        With ``retain_record``, the record of the sweep: ``values`` holds the Hessian with shape
        ``(1, 1, n, n)`` and ``gradient_values`` the axial gradient with shape ``(1, 1, n)``;
        ``evaluation_points`` and ``function_values`` hold the evaluated designs and their
        values in call order (a known ``value_at_point`` adds no row); ``relative_points`` is
        ``(-1, 0, 1)``, also for the two-probe mixed formula; ``step_sizes`` holds the requested
        physical steps, shape ``(1, n)``, before bound fitting. None without ``retain_record``.

    Raises
    ------
    TypeError
        ``batched`` or ``two_probe_mixed`` is not a boolean.
    ValueError
        An input or callback output is invalid, or a stencil is outside the supported domain.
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
        """Return the position of one probe design, and add the design when it is new.

        Parameters
        ----------
        moves : tuple[tuple[int, float], ...]
            Pairs (coordinate, offset) that define the probe.

        Returns
        -------
        int
            Index into the distinct designs, or -1 for the point itself.
        """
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
        """Return ``f(design) - f0`` for one design position; the point itself gives zero.

        Parameters
        ----------
        position : int
            Index into the distinct designs, or -1 for the point itself.

        Returns
        -------
        float
            Value difference from the point.
        """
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


def _require_finite_gradient(gradient: FloatArray) -> None:
    """Raise ValueError that names the first gradient entry that is not finite.

    Parameters
    ----------
    gradient : FloatArray
        Assembled gradient of a scalar function, shape ``(n,)``.

    Returns
    -------
    None
        The function returns normally when every entry is finite.

    Raises
    ------
    ValueError
        An entry is NaN or infinite after its difference quotient left the float64 range.
    """
    nonfinite = np.flatnonzero(~np.isfinite(gradient))
    if nonfinite.size:
        raise ValueError(
            "finite-difference derivative of output 0 with respect to design variable "
            f"{int(nonfinite[0])} is not finite; its difference quotient leaves the float64 range."
        )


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
    form: InverseUpdateForm = "product",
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
    form : {"product", "rank-two"}
        Arithmetic of the update; default ``"product"``. ``"product"`` forms
        ``(I - rho s y.T) H (I - rho y s.T) + rho s s.T`` with two dense matrix products, at a
        cost of ``O(n**3)``. ``"rank-two"`` forms the expanded, equal formula
        ``H - (u (Hy).T + (Hy) u.T) + (1 + y.T Hy / (s.T y)) u s.T`` with ``u = s / (s.T y)``:
        one matrix-vector product and three outer products, ``O(n**2)``. Tradeoff: the two
        forms agree in exact arithmetic only. The rounding of the matrix differs, so iterates
        can differ in the last bits, and an intermediate overflow can differ, so the finiteness
        guard and the returned flag can differ at extreme magnitudes. The product form is a
        congruence of H, which keeps positive definiteness more robustly under rounding.

    Returns
    -------
    tuple[FloatArray, bool]
        Symmetric updated inverse Hessian and an application flag. When
        curvature or finiteness checks fail, the returned matrix is an
        unchanged copy and the flag is ``False``.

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
    follows the symmetrization, so ``True`` always comes with a finite matrix. An update that
    leaves the float64 range is skipped like an update with too little curvature, and the run
    keeps a finite positive definite matrix. The function returns the matrix and
    ``record.applied`` of :func:`bfgs_inverse_update_with_record`.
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
    """Describe one guarded BFGS inverse-Hessian update: the decision and its terms.

    :func:`bfgs_inverse_update_with_record` returns this record with the next matrix. It names
    why an update was skipped and, on request, keeps the three terms of the rank-two formula
    ``H + second_term - third_term``, so a reader can see which part of the update dominates.

    Attributes
    ----------
    applied : bool
        True when the returned matrix is the updated one.
    skip_reason : BfgsSkipReason | None
        None when applied. Otherwise the first failed check, in this order: ``"no-change"``
        (every entry of the step s, or of the gradient change y, is zero), ``"nonfinite"`` (the
        curvature ``y @ s`` is NaN or infinite), ``"curvature"`` (``not curvature >
        curvature_threshold``, also for a NaN threshold), and ``"nonfinite"`` (the symmetrized
        updated matrix has a NaN or infinite entry).
    curvature : float
        Secant curvature ``y @ s`` as computed, also when it is not finite.
    curvature_threshold : float
        ``curvature_tolerance * (norm(y) * norm(s))`` as computed; NaN or positive infinity
        when the product of the norms leaves the float64 range.
    first_term : FloatArray | None
        Copy of the current matrix H, shape ``(n, n)``.
    second_term : FloatArray | None
        ``c * outer(u, s)`` with ``u = s / curvature`` and ``c = 1 + (y @ H @ y) / curvature``.
    third_term : FloatArray | None
        ``outer(u, H @ y) + outer(H @ y, u)``.

    Notes
    -----
    The three terms are present only when the caller asked for them and the update arithmetic
    ran: for an applied update, or for a ``"nonfinite"`` skip of the updated matrix. Otherwise
    they are None, which means unavailable, not zero. A term can hold infinity when the
    arithmetic overflowed. The terms describe the expanded rank-two formula. They rebuild the
    ``"rank-two"`` update bit for bit; the ``"product"`` update equals them in exact arithmetic
    only.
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

    The function makes the same decision and returns the same matrix as
    :func:`bfgs_inverse_update`. It also returns a :class:`BfgsInverseUpdateRecord` with the
    skip reason, the curvature, its threshold, and, with ``include_terms=True``, the three
    terms of the update. A skipped update returns an unchanged copy of the matrix.

    The function tests, in this order:

    1. ``"no-change"``: every entry of the step s, or of the gradient change y, is zero. Such a
       pair carries no curvature information.
    2. ``"nonfinite"``: the curvature ``y @ s`` is NaN or infinite. An overflow is an arithmetic
       failure, not a curvature verdict, so this test comes before the curvature test.
    3. ``"curvature"``: ``not curvature > t * (norm(y) * norm(s))``. The relative guard rejects
       too little or negative curvature and nearly orthogonal secant pairs, which would make
       the matrix indefinite or badly conditioned. The negated comparison also skips a NaN
       threshold, which occurs for ``t = 0`` when the product of the norms overflows.
    4. ``"nonfinite"``: the symmetrized updated matrix has a NaN or infinite entry.

    The norms and the curvature are computed with overflow and invalid-value warnings off: the
    record reports such a failure, so no ``RuntimeWarning`` is emitted.

    The BFGS inverse update satisfies the inverse secant relation ``H_new @ y = s``. With
    ``u = s / (y @ s)`` and ``c = 1 + (y @ H @ y) / (y @ s)`` it is
    ``H_new = H + c * outer(u, s) - (outer(u, H @ y) + outer(H @ y, u))``, followed by
    symmetrization. The record calls the three parts ``first_term`` (H), ``second_term``, and
    ``third_term``.

    Parameters
    ----------
    inverse_hessian : object
        Current square inverse-Hessian approximation H, shape ``(n, n)``.
    step : object
        Design displacement s, n real values.
    gradient_change : object
        Gradient change y, n real values.
    curvature_tolerance : float
        Finite nonnegative relative secant-curvature threshold t; default ``1e-12``.
    form : {"product", "rank-two"}
        Arithmetic of the update; default ``"product"``. See :func:`bfgs_inverse_update`.
    include_terms : bool
        False (default) leaves the three terms None. True stores them when the update arithmetic
        ran. Tradeoff: the record then holds three more ``n x n`` matrices, and with
        ``form="product"`` the function computes them separately, ``O(n**2)`` extra work.

    Returns
    -------
    matrix : FloatArray
        Symmetric updated inverse Hessian, or an unchanged copy of H when the update is skipped.
    record : BfgsInverseUpdateRecord
        Decision, skip reason, curvature, threshold, and optional terms.

    Raises
    ------
    TypeError
        ``include_terms`` is not a boolean.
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
        """Return an unchanged copy of H and the record of a skip before the arithmetic.

        Parameters
        ----------
        reason : BfgsSkipReason
            Failed check.

        Returns
        -------
        tuple[FloatArray, BfgsInverseUpdateRecord]
            Copy of H and a record without terms.
        """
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
