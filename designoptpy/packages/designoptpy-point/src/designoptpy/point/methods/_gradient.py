# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide shared gradient-method validation, bound projection, and stopping rules.

These helpers validate callback outputs and keep accepted steps inside the feasible line segment.
They project outward direction components to zero at active bounds. If projection removes descent,
they use the projected negative gradient and report this replacement, so each iteration record can
show it. The constrained local methods use the same line-search callback, the same gradient
callback, and the same single-start check as the unconstrained methods. These methods are
sequential linear programming (SLP), sequential quadratic programming (SQP), the method of
moving asymptotes (MMA), and the penalty method.

Steepest descent, conjugate gradient, quasi-Newton, modified Newton, limited-memory
Broyden-Fletcher-Goldfarb-Shanno (BFGS), and trust region share one stationarity measure. This
measure is the infinity norm of the projected gradient, the gradient with each blocked component set
to zero. They test it after every gradient evaluation, before the next step, against
``gradient_tolerance * max(1, ||pg_0||_inf)``. The default stop rule of the first four methods
compares successive scalar objective values rather than proving stationarity. When it fires, the
next pass evaluates the gradient at the accepted design: the stationarity test then reports
CONVERGED, otherwise STALLED. The augmented Lagrangian method applies the same measure and scale to
the gradient of its Lagrangian.

A line search accepts a step only with evidence of decrease. A rejected search keeps the current
design, and the four methods stop with NO_FEASIBLE_STEP. A trial that the search evaluated at
exactly the accepted design is reused, so the committed value is the value that selected the step.
After a positive step, a coordinate that lands within rounding of the bound ahead of it is placed
on that bound, so the next stationarity test finds it blocked.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.point.differentiation import (
    FirstDerivativeStencil,
    _general_stencil_derivative,
    _gradient_sweep,
    _jacobian_sweep,
    _require_finite_gradient,
    _require_finite_hessian,
    _second_order_sweep,
    _sweep_callback,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.line_search import GoldenSectionOptions
from designoptpy.point.problem import Bounds, OptimizationProblem, _as_real_scalar
from designoptpy.point.results import (
    ConvergenceFunction,
    ConvergenceState,
    EvaluationBudgetExceededError,
    LineSearchResult,
    ObjectiveEvaluation,
)


class LineSearch(Protocol):
    """Line-search callback shared by every local point method with a line search.

    The call is ``line_search(scalar, point, direction, maximum_step, *, starting_value,
    directional_derivative) -> LineSearchResult``. Steepest descent, conjugate gradient,
    quasi-Newton, modified Newton, and the SQP merit search use this contract. The solver
    passes the two values that it already holds at ``point``: ``starting_value`` is
    ``scalar(point)``, and ``directional_derivative`` is the slope of ``scalar`` along
    ``direction`` at ``point``. A search can use them instead of new evaluations; for example
    ``functools.partial(backtracking_search, bounds=problem.bounds)`` plugs in directly and
    evaluates only its trials. The four positional inputs can have any names.

    Return a finite ``step_size`` in ``[0, maximum_step]``; ``maximum_step`` can be infinite on a
    ray without a restricting bound. ``converged=True`` accepts the step. ``converged=False``
    rejects it: steepest descent, conjugate gradient, quasi-Newton, and modified Newton then
    keep the current design and stop with NO_FEASIBLE_STEP, whatever ``step_size`` holds.
    Evaluate trials through the supplied ``scalar``; the solver reuses the last trial when it
    lies exactly at the accepted design.
    """

    def __call__(
        self,
        scalar: Callable[[FloatArray], float],
        point: FloatArray,
        direction: FloatArray,
        maximum_step: float,
        /,
        *,
        starting_value: float,
        directional_derivative: float,
    ) -> LineSearchResult:
        """Search along ``direction`` from ``point`` and return the selected step.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Solver scalar of one design vector; every trial goes through it.
        point : FloatArray
            Start of the line, shape (n_variables,), read-only.
        direction : FloatArray
            Search direction, shape (n_variables,), read-only.
        maximum_step : float
            Largest admissible nonnegative multiplier; infinite on a ray without a bound.
        starting_value : float
            ``scalar(point)``, already evaluated by the solver.
        directional_derivative : float
            Slope of ``scalar`` along ``direction`` at ``point``: ``gradient @ direction`` for
            the unconstrained methods, and the one-sided slope of the L1 merit for SQP. A
            nonnegative value means that the solver found no first-order descent along the line.

        Returns
        -------
        LineSearchResult
            Selected step, acceptance flag, and the evaluated trials.
        """
        ...


GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
"""Gradient callback ``(scalar, point) -> gradient`` shared by every local point method.

``scalar`` is the scalar function that the solver differentiates, and ``point`` is a copy of the
design vector. Return one finite derivative per design variable. A callback that wants a finite
difference step can capture it from the enclosing scope; the solver option sets the step of the
built-in finite differences only.
"""


def _validated_line_search(result: LineSearchResult, maximum_step: float) -> LineSearchResult:
    """Require a finite multiplier in the admissible line segment.

    The function validates the result type and step_size, then clips rounding-scale excursions to
    the feasible interval. Validation checks the returned multiplier even when the search rejected
    it
    (``converged=False``); the calling solver decides whether to use it. Rejected trials in the
    trace do not change this multiplier.

    The rounding allowance is ``32 * eps * max(1, maximum_step)`` for a finite maximum. It is ``32 *
    eps * max(1, |step|)`` for an infinite maximum. Here eps is the float64 machine epsilon (the gap
    between 1 and the next larger float64 value). The second form keeps the lower test meaningful on
    a ray, so a negative step is still rejected.

    Parameters
    ----------
    result : LineSearchResult
        Result of the line-search callback.
    maximum_step : float
        Largest feasible multiplier along the search direction, nonnegative; infinite on a ray
        without a restricting bound.

    Returns
    -------
    LineSearchResult
        Copy of ``result`` whose ``step_size`` lies in ``[0, maximum_step]``.

    Raises
    ------
    TypeError
        The callback did not return a LineSearchResult.
    ValueError
        The step is not finite or lies outside the interval by more than the allowance.
    """
    if not isinstance(result, LineSearchResult):
        raise TypeError("line_search must return LineSearchResult.")
    step = _as_real_scalar(result.step_size, name="line_search step_size")
    scale = maximum_step if np.isfinite(maximum_step) else abs(step)
    allowance = 32.0 * np.finfo(np.float64).eps * max(1.0, scale)
    if not np.isfinite(step) or step < -allowance or step > maximum_step + allowance:
        raise ValueError("line_search step_size must lie in [0, maximum_step].")
    return replace(result, step_size=float(np.clip(step, 0.0, maximum_step)))


def _single_initial_point(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial point and reject population-shaped starts.

    The function requires one continuous design, then returns a copy of the design. Unconstrained
    and constrained local methods share this check. Outward infinite bounds are allowed here.
    Steepest descent, conjugate gradient, quasi-Newton, modified Newton, and limited-memory BFGS
    search rays without a restricting bound from a finite first trial. Trust region limits its steps
    by the trust radius. SLP, SQP, the penalty method, and the augmented Lagrangian method accept
    them too. The method of moving asymptotes needs a finite box and also calls
    :func:`_require_finite_bounds`.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with one initial design and no integer variables.

    Returns
    -------
    ndarray of shape (n_variables,)
        Copy of the initial design.

    Raises
    ------
    ValueError
        The problem declares integer variables or has more than one initial design.
    """
    problem.require_continuous("local optimization")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("local optimization requires exactly one initial point.")
    return np.asarray(problem.initial_design[0].copy(), dtype=np.float64)


def _require_finite_bounds(problem: OptimizationProblem) -> None:
    """Reject an infinite bound for a local method that needs a finite box.

    Only the method of moving asymptotes (MMA) calls this check. Its asymptotes lie a multiple
    of the design width from the design, so every free coordinate needs a finite width. The other
    local methods accept outward infinite bounds. SLP needs only a finite move box, so its absolute
    move limits need finite widths. SQP scales an infinite-width coordinate by one. The penalty
    method leaves the bounds to its base optimizer. The augmented Lagrangian method passes them to
    its inner solver.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds the method uses.

    Returns
    -------
    None
        The function returns normally for finite bound vectors and raises ValueError if an
        endpoint is infinite.

    Raises
    ------
    ValueError
        A lower or upper bound is infinite.
    """
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("local optimization requires finite bounds.")


def _normalize_if_requested(direction: FloatArray, normalize: bool) -> FloatArray:
    """Normalize a direction when requested while preserving a zero vector.

    The function scales by the largest absolute component before calculating the Euclidean norm.
    This order preserves very small nonzero directions and avoids overflowing large finite norms.
    It returns a zero direction unchanged. Normalization moves direction magnitude into the
    line-search multiplier.

    Parameters
    ----------
    direction : FloatArray
        Search direction, shape (n_variables,).
    normalize : bool
        True returns a unit Euclidean vector; False returns ``direction`` itself.

    Returns
    -------
    FloatArray
        ``direction`` unchanged, a zero vector, or a finite unit vector with the same direction.

    Raises
    ------
    ValueError
        ``normalize`` is True and the direction holds NaN or infinity.
    """
    if not normalize:
        return direction
    if not np.all(np.isfinite(direction)):
        raise ValueError("search direction must contain only finite values.")
    scale = float(np.max(np.abs(direction)))
    if scale == 0.0:
        return np.zeros_like(direction)
    scaled = direction / scale
    return scaled / float(np.linalg.norm(scaled))


def _is_descent_direction(direction: FloatArray, gradient: FloatArray) -> bool:
    """Check that the directional derivative ``direction @ gradient`` is negative.

    The function computes the plain dot product. Only a negative value keeps the method
    direction: a zero vector, a zero product, and a NaN product give no evidence of first-order
    descent.

    The plain product follows the numeric-domain policy: the formula holds for ordinary
    engineering magnitudes, and no rescaling rescues extreme ones. Products below the float64
    range underflow to zero and count as no descent, so the caller uses the projected negative
    gradient. An overflowed sum is infinite or NaN; only a negative infinity keeps the direction.

    Parameters
    ----------
    direction : FloatArray
        Finite search direction, shape (n_variables,).
    gradient : FloatArray
        Finite objective gradient, shape (n_variables,).

    Returns
    -------
    bool
        True when the directional derivative ``direction @ gradient`` is negative.

    Raises
    ------
    ValueError
        Either vector holds NaN or infinity.
    """
    if not np.all(np.isfinite(direction)) or not np.all(np.isfinite(gradient)):
        raise ValueError("search direction and gradient must contain only finite values.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return float(direction @ gradient) < 0.0


def _projected_gradient(
    gradient: FloatArray, point: FloatArray, bounds: Bounds
) -> tuple[FloatArray, BoolArray]:
    """Return the gradient with blocked components set to zero, and the blocked set.

    Component i is blocked when ``point[i]`` lies at its lower bound and ``g_i > 0``, or at its
    upper bound and ``g_i < 0``. The negative gradient then points out of the box, so the bounds
    permit no first-order decrease along that coordinate. A fixed coordinate (equal bounds) with
    a nonzero gradient is always blocked.

    The remaining vector is the projected gradient: minus the projection of the negative
    gradient onto the tangent cone of the box, the set of feasible first-order directions. Its
    infinity norm is zero exactly at a first-order stationary point of the box problem. Unlike
    the mapping ``x - clip(x - g)``, it keeps gradient units and does not shrink with the box
    width, so one tolerance has the same meaning in every box.

    Parameters
    ----------
    gradient : FloatArray
        Finite gradient at ``point``, shape ``(n_variables,)``.
    point : FloatArray
        Design inside ``bounds``.
    bounds : Bounds
        Design box; infinite bounds never block a component.

    Returns
    -------
    projected : FloatArray
        Copy of ``gradient`` with blocked components zero.
    blocked : BoolArray
        True for each blocked component.
    """
    blocked = ((point <= bounds.lower) & (gradient > 0.0)) | (
        (point >= bounds.upper) & (gradient < 0.0)
    )
    projected = np.array(gradient, dtype=np.float64, copy=True)
    projected[blocked] = 0.0
    return projected, np.asarray(blocked, dtype=bool)


def _gradient(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    step: float | FloatArray,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
    *,
    value_at_point: float | None = None,
    typical_x: float | FloatArray = 1.0,
    objective_rows: Callable[[FloatArray], FloatArray] | None = None,
    stencil: FirstDerivativeStencil = "three-point",
    relative_points: tuple[int, ...] | None = None,
    use_relative_step_size: bool = True,
    evaluation_batch_size: int | None = 1,
    retain_record: bool = False,
) -> tuple[FloatArray, DerivativeResult | None]:
    """Evaluate and validate a caller-supplied or finite-difference gradient.

    The function uses bound-aware finite differences unless a gradient callback is supplied. It
    gives the callback a copy of the point. It requires one finite real component per variable
    because the direction calculation uses the gradient in design coordinates.

    The finite-difference stencil needs ``objective(point)``. The solvers already hold this value
    as their current scalar, so they pass it as ``value_at_point`` and the stencil makes no
    callback at ``point``. For a deterministic objective the gradient is unchanged; the run
    saves one objective row per gradient.

    Without ``relative_points`` the gradient uses the nominal three-point or two-point stencil of
    :mod:`designoptpy.point.differentiation`. With ``relative_points`` it uses the general stencil
    of :func:`designoptpy.core.numdiff.gradient` with the same step, step mode, ``typical_x``,
    bounds, known value, and row cap.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar function of one design vector.
    point : FloatArray
        Design vector inside ``bounds``, shape ``(n_variables,)``.
    step : float | FloatArray
        Finite positive step of the built-in finite differences, one scalar or one value per
        variable: relative, or absolute with ``use_relative_step_size=False``.
    gradient_function : GradientFunction | None
        Optional ``(scalar, point) -> gradient`` callback that replaces finite differences.
    bounds : Bounds
        Design box; finite-difference probes stay inside it.
    value_at_point : float | None
        ``objective(point)`` when the caller already has it. It must equal that value. None
        evaluates the objective at ``point``.
    typical_x : float | FloatArray
        Positive typical coordinate magnitude of the finite-difference step scale
        ``max(|x_i|, typical_x_i)``; default ``1.0``.
    objective_rows : Callable[[FloatArray], FloatArray] | None
        Batch form of ``objective``: design rows, shape ``(n_rows, n_variables)``, to one value
        per row, for example ``ObjectiveEvaluator.values``. The finite differences use it for
        every ``evaluation_batch_size`` other than ``1`` and for general stencils. None is
        allowed only with ``evaluation_batch_size=1`` and without ``relative_points``. A
        ``gradient_function`` replaces both callbacks.
    stencil : {"three-point", "two-point"}
        Nominal finite-difference stencil, the ``first_derivative_stencil`` option of the
        solvers; default ``"three-point"``. Final stationarity checks keep the default.
    relative_points : tuple[int, ...] | None
        Offsets of a general stencil, or None (default) for the nominal stencil.
    use_relative_step_size : bool
        True (default) scales ``step`` by ``max(|x_i|, typical_x_i)``; False uses it as the
        absolute step.
    evaluation_batch_size : int | None
        Largest number of probe rows in one objective call: ``1`` (default) evaluates one probe
        per ``objective`` call, None sends the sweep in one ``objective_rows`` call, and ``k``
        cuts it into calls of at most ``k`` rows.
    retain_record : bool
        True also returns the finite-difference record of the gradient.

    Returns
    -------
    gradient : ndarray of shape (n_variables,)
        Finite gradient of ``objective`` at ``point``.
    record : DerivativeResult | None
        Finite-difference record with ``retain_record``; None without it or when
        ``gradient_function`` supplied the gradient.

    Raises
    ------
    ValueError
        The callback or the stencil returns a value that is not one finite real number per
        variable, or the core function rejects a general stencil.
    """

    record: DerivativeResult | None = None
    if gradient_function is not None:
        value: ArrayLike = gradient_function(objective, point.copy())
    elif relative_points is not None:
        if objective_rows is None:
            raise ValueError("a row evaluator is required for a general stencil.")
        result = _general_stencil_derivative(
            objective_rows,
            point,
            order=1,
            relative_points=relative_points,
            base_step=step,
            typical_x=typical_x,
            use_relative_step_size=use_relative_step_size,
            bounds=bounds,
            value_at_point=value_at_point,
            output_width=1,
            evaluation_batch_size=evaluation_batch_size,
            retain_record=retain_record,
        )
        value = result.values[0, 0]
        record = result if retain_record else None
    else:
        callback, batched = _sweep_callback(objective, objective_rows, evaluation_batch_size)
        value, record = _gradient_sweep(
            callback,
            point,
            base_step=step,
            typical_x=typical_x,
            bounds=bounds,
            value_at_point=value_at_point,
            batched=batched,
            stencil=stencil,
            use_relative_step_size=use_relative_step_size,
            retain_record=retain_record,
        )
    gradient = as_float_array(value, name="gradient_function").reshape(-1)
    if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
        raise ValueError("gradient_function must return one finite value per variable.")
    return gradient, record


def _objective_hessian(
    objective: Callable[[FloatArray], float],
    objective_rows: Callable[[FloatArray], FloatArray],
    point: FloatArray,
    step: float | FloatArray,
    bounds: Bounds,
    *,
    value_at_point: float | None,
    typical_x: float | FloatArray,
    relative_points: tuple[int, ...] | None,
    use_relative_step_size: bool,
    evaluation_batch_size: int | None,
    two_probe_mixed: bool,
    with_gradient: bool,
    retain_record: bool,
) -> tuple[FloatArray | None, FloatArray, DerivativeResult | None]:
    """Estimate the Hessian of a scalar objective, and its gradient from the same stencil.

    Without ``relative_points`` the function runs the nominal Hessian sweep of
    :func:`~designoptpy.point.differentiation.finite_difference_hessian`. With
    ``relative_points`` it runs :func:`designoptpy.core.numdiff.hessian` with the same step,
    step mode, ``typical_x``, bounds, known value, and row cap. The diagonal probes of either
    stencil also give the gradient, so ``with_gradient`` returns it without more rows.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar function of one design vector.
    objective_rows : Callable[[FloatArray], FloatArray]
        Batch form of ``objective``: design rows to one value per row.
    point : FloatArray
        Design vector inside ``bounds``, shape ``(n_variables,)``.
    step : float | FloatArray
        Positive finite step, one scalar or one value per variable: relative, or absolute with
        ``use_relative_step_size=False``.
    bounds : Bounds
        Design box; every probe stays inside it.
    value_at_point : float | None
        Known ``objective(point)``, or None to evaluate it.
    typical_x : float | FloatArray
        Positive typical magnitude of the relative steps.
    relative_points : tuple[int, ...] | None
        Offsets of a general stencil, or None for the nominal stencil.
    use_relative_step_size : bool
        True scales ``step`` by ``max(|x_i|, typical_x_i)``; False uses it as is.
    evaluation_batch_size : int | None
        Largest number of probe rows in one objective call; see :func:`_gradient`.
    two_probe_mixed : bool
        True uses the two-probe mixed formula of the nominal stencil.
    with_gradient : bool
        True checks and returns the gradient of the stencil.
    retain_record : bool
        True also returns the finite-difference record of the Hessian.

    Returns
    -------
    gradient : FloatArray | None
        Finite gradient of the stencil, shape ``(n_variables,)``, with ``with_gradient``;
        otherwise None.
    hessian : FloatArray
        Finite symmetric Hessian, shape ``(n_variables, n_variables)``.
    record : DerivativeResult | None
        Finite-difference record with ``retain_record``, otherwise None.

    Raises
    ------
    ValueError
        A derivative is not finite, or the stencil is outside the supported domain.
    """
    if relative_points is not None:
        result = _general_stencil_derivative(
            objective_rows,
            point,
            order=2,
            relative_points=relative_points,
            base_step=step,
            typical_x=typical_x,
            use_relative_step_size=use_relative_step_size,
            bounds=bounds,
            value_at_point=value_at_point,
            output_width=1,
            evaluation_batch_size=evaluation_batch_size,
            retain_record=retain_record,
        )
        assert result.gradient_values is not None
        gradient = np.array(result.gradient_values[0, 0], dtype=np.float64)
        return (
            gradient if with_gradient else None,
            np.array(result.values[0, 0], dtype=np.float64),
            result if retain_record else None,
        )
    callback, batched = _sweep_callback(objective, objective_rows, evaluation_batch_size)
    gradient, hessian, record = _second_order_sweep(
        callback,
        point,
        step,
        typical_x,
        bounds,
        value_at_point,
        batched=batched,
        two_probe_mixed=two_probe_mixed,
        use_relative_step_size=use_relative_step_size,
        retain_record=retain_record,
    )
    if with_gradient:
        _require_finite_gradient(gradient)
    _require_finite_hessian(hessian)
    return gradient if with_gradient else None, hessian, record


def _validated_change_tolerance(value: float, name: str) -> float:
    """Return one objective-change tolerance after checking its domain.

    Parameters
    ----------
    value : float
        Candidate tolerance, one real number.
    name : str
        Argument name used in the error message.

    Returns
    -------
    float
        The tolerance as a Python float, finite and nonnegative.

    Raises
    ------
    TypeError, ValueError
        The value is not one real number (``_as_real_scalar``). ValueError also when it is
        negative, NaN, or infinite.
    """
    tolerance = _as_real_scalar(value, name=name)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return tolerance


def objective_change_within_tolerance(
    previous_value: float,
    current_value: float,
    *,
    absolute_tolerance: float = 1e-6,
    relative_tolerance: float = 0.0,
) -> bool:
    """Decide whether two successive objective values differ by at most a combined tolerance.

    The function returns True when

    ``|current_value - previous_value| <= absolute_tolerance
    + relative_tolerance * max(|current_value|, |previous_value|)``.

    It returns False when either value is NaN or infinite, because such a value gives no
    evidence of a small change. Two zeros pass for any tolerances. The decision is symmetric in
    the two values, and equality passes. This is the default objective-change stop rule of
    steepest descent, conjugate gradient, quasi-Newton, modified Newton, sequential linear
    programming (SLP), sequential quadratic programming (SQP), the method of moving asymptotes
    (MMA), and the penalty method. Input domain: any two float64 values; the tolerances are
    finite and nonnegative.

    With ``relative_tolerance=0`` (the default) the function evaluates the plain absolute test
    ``abs(current_value - previous_value) <= absolute_tolerance``, bit for bit the earlier rule
    of every solver. The difference of two finite values overflows to infinity only when the
    true change exceeds the float64 maximum, which also exceeds every finite tolerance, so this
    test cannot give a false stop. A positive ``relative_tolerance`` measures the change against
    the larger magnitude ``scale = max(|current_value|, |previous_value|)``. With
    ``absolute_tolerance=0`` the decision then does not change when the objective is multiplied
    by a positive constant.

    The relative branch compares scaled quantities, so it stays finite near the float64 limit.
    It divides both sides by ``scale``: the change becomes ``|current - previous| / scale``
    when both values have the same sign, and ``|current| / scale + |previous| / scale``
    otherwise. Each term of the second form is at most one, so it cannot overflow. The
    allowance becomes ``absolute_tolerance / scale + relative_tolerance``. The unscaled test
    would give ``inf <= inf``, a false stop, for ``previous = -1.7976931348623157e308``,
    ``current = 1.7976931348623157e308``, and ``relative_tolerance = 1.1``; the scaled test
    gives ``2 <= 1.1``, False.

    A small change shows stagnation, not stationarity. The local methods therefore follow a
    True decision with a first-order stationarity test, and the constrained methods also require
    feasibility.

    Population methods reach this rule through
    :func:`~designoptpy.point.methods.population.best_objective_change`: pass
    ``convergence_function=best_objective_change`` and both tolerances in
    ``convergence_options``, for example ``{"tolerance": 0.0, "relative_tolerance": 1e-8}``.

    Parameters
    ----------
    previous_value, current_value : float
        Two successive objective values, each one real number (a NumPy scalar or a one-element
        array also passes).
    absolute_tolerance : float
        Finite nonnegative absolute allowance on the change, in objective units; default
        ``1e-6``.
    relative_tolerance : float
        Finite nonnegative allowance relative to ``max(|current_value|, |previous_value|)``;
        default ``0.0``, which keeps the absolute rule.

    Returns
    -------
    bool
        True when the change lies within the combined tolerance.

    Raises
    ------
    TypeError, ValueError
        A value or a tolerance is not one real number. ValueError also when a tolerance is
        negative, NaN, or infinite.

    Examples
    --------
    >>> objective_change_within_tolerance(1.0, 1.0 + 5e-7)
    True
    >>> objective_change_within_tolerance(100.0, 99.95, absolute_tolerance=0.0)
    False
    >>> objective_change_within_tolerance(
    ...     100.0, 99.95, absolute_tolerance=0.0, relative_tolerance=1e-3
    ... )
    True
    """
    absolute = _validated_change_tolerance(absolute_tolerance, "absolute_tolerance")
    relative = _validated_change_tolerance(relative_tolerance, "relative_tolerance")
    previous = _as_real_scalar(previous_value, name="previous_value")
    current = _as_real_scalar(current_value, name="current_value")
    if not (np.isfinite(previous) and np.isfinite(current)):
        return False
    if relative == 0.0:
        return abs(current - previous) <= absolute
    scale = max(abs(current), abs(previous))
    if scale == 0.0:
        return True
    if (current >= 0.0) == (previous >= 0.0):
        change = abs(current - previous) / scale
    else:
        change = abs(current) / scale + abs(previous) / scale
    # A tiny scale can round the allowance to infinity, which passes; the change is at most two.
    allowance = absolute / scale + relative
    return change <= allowance


def _has_converged(
    previous_point: FloatArray,
    next_point: FloatArray,
    previous_value: float,
    next_value: float,
    iteration: int,
    tolerance: float,
    convergence_function: ConvergenceFunction | None,
    *,
    relative_tolerance: float,
) -> bool:
    """Apply a caller-supplied stop policy or the objective-change default.

    If a callback is supplied, the function returns its Boolean decision for one
    :class:`ConvergenceState` with both designs, both objective values, the iteration, the
    absolute tolerance, and no residuals; the state does not carry ``relative_tolerance``.
    Otherwise it applies :func:`objective_change_within_tolerance` with the absolute
    ``tolerance`` and the ``relative_tolerance``. This default measures progress without testing
    whether any bound-feasible first-order descent remains. A True result requests a stop. The
    calling solver then evaluates the gradient at the accepted design in one more pass and
    reports CONVERGED or STALLED from the stationarity test.

    Parameters
    ----------
    previous_point, next_point : FloatArray
        Designs before and after the iteration, shape (n_variables,).
    previous_value, next_value : float
        Evaluator scalars at the previous and the accepted design.
    iteration : int
        One-based completed iteration.
    tolerance : float
        Finite nonnegative absolute objective-change tolerance of the default rule; also the
        ``tolerance`` of the state.
    convergence_function : ConvergenceFunction | None
        Optional replacement rule ``(state) -> bool``.
    relative_tolerance : float
        Finite nonnegative relative objective-change tolerance of the default rule, relative to
        ``max(|previous_value|, |next_value|)``; zero keeps the absolute rule.

    Returns
    -------
    bool
        True when the stop rule requests a stop.
    """

    if convergence_function is None:
        return objective_change_within_tolerance(
            previous_value,
            next_value,
            absolute_tolerance=tolerance,
            relative_tolerance=relative_tolerance,
        )
    state = ConvergenceState(
        iteration=iteration,
        point=next_point,
        starting_point=previous_point,
        objective_value=next_value,
        starting_objective_value=previous_value,
        tolerance=tolerance,
        constraints=None,
    )
    return bool(convergence_function(state))


def _project_direction(
    direction: FloatArray, gradient: FloatArray, point: FloatArray, bounds: Bounds
) -> tuple[FloatArray, bool]:
    """Remove outward active-bound components, falling back to projected descent.

    The function copies the direction and zeroes components that point outside active lower or
    upper bounds. If the resulting direction fails the scalar descent check, it repeats this
    projection for the negative gradient. This prevents immediate outward movement while preserving
    feasible local descent where possible.

    A descent direction ``d`` satisfies ``d @ gradient < 0``, so a small step along it decreases
    the scalar. A Newton or quasi-Newton direction is not a descent direction when the curvature
    model is not positive definite; projection can also remove its descent.

    Parameters
    ----------
    direction : FloatArray
        Method direction at ``point``, shape ``(n_variables,)``.
    gradient : FloatArray
        Finite gradient at ``point``.
    point : FloatArray
        Current design inside ``bounds``.
    bounds : Bounds
        Design box.

    Returns
    -------
    tuple[ndarray of shape (n_variables,), bool]
        The projected direction, and True when the method direction was replaced by the projected
        negative gradient (the descent fallback). A zero direction means that the bounds permit
        no first-order descent.
    """
    projected = np.array(direction, copy=True)
    projected[
        ((point <= bounds.lower) & (projected < 0.0))
        | ((point >= bounds.upper) & (projected > 0.0))
    ] = 0.0
    if _is_descent_direction(projected, gradient):
        return projected, False
    projected = -gradient.copy()
    projected[
        ((point <= bounds.lower) & (projected < 0.0))
        | ((point >= bounds.upper) & (projected > 0.0))
    ] = 0.0
    return projected, True


def _bounded_step_point(
    point: FloatArray, step_size: float, direction: FloatArray, bounds: Bounds
) -> FloatArray:
    """Return the step endpoint inside the box, with reached bounds placed exactly.

    The function clips ``point + step_size * direction`` to the box. After a positive step, it
    places each coordinate that moved toward a finite bound and ends within ``4 * eps * max(|x_i|,
    |b_i|)`` of it exactly on that bound. Here ``x_i`` is the coordinate before the step and ``b_i``
    is the bound. A zero step returns the clipped start unchanged.

    The step to the step limit ``t = |b - x| / |d|`` reaches the bound b exactly in exact
    arithmetic. The rounded subtraction, division, product, and sum of ``x + t * d`` each add at
    most ``eps / 2`` relative error. The landing error is therefore at most ``3.5 * eps * max(|x|,
    |b|)`` to first order. Without the placement, a coordinate one unit in the last place inside the
    bound is not blocked. It keeps its outward gradient component, so the stationarity test cannot
    pass there. Its step limit of about ``1e-16`` makes the line search reject the next step.

    Parameters
    ----------
    point : FloatArray
        Design before the step, inside ``bounds``, shape ``(n_variables,)``.
    step_size : float
        Accepted nonnegative multiplier; zero after a rejected search.
    direction : FloatArray
        Line-search direction, shape ``(n_variables,)``.
    bounds : Bounds
        Design box.

    Returns
    -------
    FloatArray
        Endpoint inside ``bounds``, shape ``(n_variables,)``.
    """
    endpoint = np.array(bounds.clip(point + step_size * direction)[0], dtype=np.float64)
    if step_size > 0.0:
        eps = np.finfo(np.float64).eps
        lower_tolerance = 4.0 * eps * np.maximum(np.abs(point), np.abs(bounds.lower))
        upper_tolerance = 4.0 * eps * np.maximum(np.abs(point), np.abs(bounds.upper))
        reached_lower = (
            (direction < 0.0)
            & np.isfinite(bounds.lower)
            & (endpoint - bounds.lower <= lower_tolerance)
        )
        reached_upper = (
            (direction > 0.0)
            & np.isfinite(bounds.upper)
            & (bounds.upper - endpoint <= upper_tolerance)
        )
        endpoint[reached_lower] = bounds.lower[reached_lower]
        endpoint[reached_upper] = bounds.upper[reached_upper]
    return endpoint


def _first_trial_options(
    options: GoldenSectionOptions,
    adaptive: bool,
    previous: tuple[float, float] | None,
    slope: float,
) -> GoldenSectionOptions:
    """Return the golden-section options, with a first trial from the previous step on request.

    With ``adaptive`` and a previous accepted step, the first trial ``t0`` keeps the first-order
    change of the objective of that step: ``t0 * slope = t_previous * slope_previous``, so
    ``t0 = t_previous * slope_previous / slope`` (Nocedal and Wright, Numerical Optimization,
    section 3.5). A gradient direction has no natural unit step, so this start avoids the
    contraction trials of a fixed first trial that is too long. The function keeps the fixed
    ``initial_step`` without a previous step, or when the estimate is not positive and finite.

    Parameters
    ----------
    options : GoldenSectionOptions
        Configured line-search options.
    adaptive : bool
        True applies the rule (``LocalOptions.adaptive_initial_step``).
    previous : tuple[float, float] | None
        Accepted step and slope ``gradient @ direction`` of the previous iteration, or None.
    slope : float
        Slope ``gradient @ direction`` of the current direction, negative for descent.

    Returns
    -------
    GoldenSectionOptions
        ``options`` itself, or a copy with ``initial_step = t0``.
    """
    if not adaptive or previous is None:
        return options
    previous_step, previous_slope = previous
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        estimate = previous_step * (previous_slope / slope)
    if not np.isfinite(estimate) or estimate <= 0.0:
        return options
    return replace(options, initial_step=float(estimate))


def _gradient_difference_hessian(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    gradient: FloatArray,
    gradient_function: GradientFunction,
    step: float | FloatArray,
    typical_x: float | FloatArray,
    bounds: Bounds,
    *,
    use_relative_step_size: bool = True,
) -> tuple[FloatArray, int]:
    """Approximate the Hessian by bound-aware differences of a supplied gradient.

    Column j is the three-point difference of the gradient along coordinate j, for example
    ``(g(x + h e_j) - g(x - h e_j)) / (2 h)`` inside the box. The Jacobian of an exact gradient is
    the Hessian, so this costs two gradient calls per free coordinate and no objective row. The
    differences of rows and columns carry other truncation and rounding errors, so the matrix is
    not exactly symmetric; the function returns its symmetric part ``0.5 * J + 0.5 * J.T``.
    Halving before the addition keeps every finite entry finite.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Solver scalar that ``gradient_function`` differentiates.
    point : FloatArray
        Design inside ``bounds``, shape (n_variables,).
    gradient : FloatArray
        Gradient at ``point``, the base value of the stencil.
    gradient_function : GradientFunction
        Analytic ``(scalar, point) -> gradient`` callback.
    step, typical_x : float | FloatArray
        Step controls of the differences, one scalar or one value per variable.
    bounds : Bounds
        Design box; every probe stays inside it.
    use_relative_step_size : bool
        True (default) scales ``step`` by ``max(|x_i|, typical_x_i)``; False uses it as the
        absolute step.

    Returns
    -------
    hessian : FloatArray
        Symmetric matrix, shape (n_variables, n_variables).
    gradient_calls : int
        Number of gradient callback calls of the stencil.

    Raises
    ------
    ValueError
        A gradient is not one finite value per variable, or a difference is not finite.
    """
    calls = 0

    def probe_gradient(design: FloatArray) -> FloatArray:
        """Count one gradient call and return the validated gradient at ``design``.

        Parameters
        ----------
        design : FloatArray
            Probe design, shape (n_variables,).

        Returns
        -------
        FloatArray
            Gradient at ``design``, shape (n_variables,).
        """
        nonlocal calls
        calls += 1
        return _gradient(objective, design, step, gradient_function, bounds)[0]

    jacobian, _ = _jacobian_sweep(
        probe_gradient,
        point,
        base_step=step,
        typical_x=typical_x,
        bounds=bounds,
        value_at_point=gradient,
        batched=False,
        stencil="three-point",
        use_relative_step_size=use_relative_step_size,
        retain_record=False,
    )
    return 0.5 * jacobian + 0.5 * jacobian.T, calls


def _evaluate_design(
    evaluator: ObjectiveEvaluator, point: FloatArray, retain_record: bool
) -> tuple[float, ObjectiveEvaluation | None]:
    """Evaluate one design and return its scalar and, when retained, its decomposition.

    Both branches make the same callback calls. The record branch also builds the read-only
    decomposition of the merit, which iteration records keep.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the solver scalar.
    point : FloatArray
        One design vector.
    retain_record : bool
        True builds the decomposition record.

    Returns
    -------
    tuple[float, ObjectiveEvaluation | None]
        The scalar merit and the record, or None when it is not retained.
    """
    if retain_record:
        values, records = evaluator.evaluate(point)
        return float(values[0]), records[0]
    return evaluator.scalar(point), None


class _TrialRecorder:
    """Evaluate line-search trials and keep the last trial for reuse at the accepted design.

    The four line-search methods pass an instance as the scalar of the line search. It
    evaluates each trial through the solver evaluator and keeps the last design, value, and
    record builder. Golden-section search evaluates its returned step last, so an accepted
    golden step is usually that last trial. :meth:`value_at` returns the kept trial when its
    design equals the accepted design exactly, and evaluates the design otherwise. Reuse of
    exactly equal designs only keeps deterministic results unchanged. It saves one callback row
    per accepted step, and for a stateful or noisy objective the committed value is the value
    that selected the step.

    With retained records, each trial runs the full decomposition, penalty and barrier policies
    included, so a policy error surfaces at the trial that causes it. Only the record object is
    deferred: :meth:`ObjectiveEvaluator.evaluate_deferred` returns a record builder, and
    :meth:`value_at` builds the record of the accepted trial alone. A search rejects most of its
    trials, so this saves the record construction of every rejected trial.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the solver scalar.
    retain_record : bool
        True keeps the decomposition of each trial, for the record of the accepted design.
    """

    __slots__ = ("_evaluator", "_last", "_retain_record")

    def __init__(self, evaluator: ObjectiveEvaluator, retain_record: bool) -> None:
        """Initialize reusable evidence for the latest scalar line-search trial.

        Parameters
        ----------
        evaluator : ObjectiveEvaluator
            Evaluator that owns callback work counts and scalar merit evaluation.
        retain_record : bool
            When true, the recorder keeps the record builder of the full objective evaluation.
            Otherwise it keeps only the trial design and scalar merit.

        Returns
        -------
        None
            The constructor initializes an empty last-trial cache without evaluating the
            objective.
        """
        self._evaluator = evaluator
        self._retain_record = retain_record
        self._last: tuple[FloatArray, float, Callable[[int], ObjectiveEvaluation] | None] | None = (
            None
        )

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one trial design, keep it, and return its scalar.

        Parameters
        ----------
        point : FloatArray
            Trial design vector.

        Returns
        -------
        float
            Scalar merit at ``point``.
        """
        design = np.array(point, dtype=np.float64, copy=True).reshape(-1)
        if self._retain_record:
            # The full decomposition runs now; only the record object waits for value_at.
            values, record = self._evaluator.evaluate_deferred(design)
            self._last = (design, float(values[0]), record)
        else:
            self._last = (design, self._evaluator.scalar(design), None)
        return self._last[1]

    def value_at(self, point: FloatArray) -> tuple[float, ObjectiveEvaluation | None]:
        """Return the kept trial at exactly ``point``, or evaluate ``point``.

        Parameters
        ----------
        point : FloatArray
            Accepted design vector.

        Returns
        -------
        tuple[float, ObjectiveEvaluation | None]
            Scalar merit and record at ``point``. The record is None when records are not
            retained.
        """
        if self._last is not None and np.array_equal(self._last[0], point):
            _, value, record = self._last
            return value, None if record is None else record(0)
        return _evaluate_design(self._evaluator, point, self._retain_record)


def _rejection_message(search: LineSearchResult) -> str:
    """Name the kind of line-search rejection for the NO_FEASIBLE_STEP message.

    A rejected trial with step zero shows that no evaluated step lowers the objective. A
    positive rejected trial shows only that this search failed. It does not show that no lower
    value exists near the design.

    Parameters
    ----------
    search : LineSearchResult
        Validated rejected search.

    Returns
    -------
    str
        Termination message.
    """
    trial = search.last_rejected_trial
    if trial is not None and trial.step_size == 0.0:
        return "Line search found no descent: no evaluated step lowers the objective."
    return (
        "Line search rejected its selected step: the objective there is not lower than at the "
        "current design."
    )


def _budget_message(error: EvaluationBudgetExceededError) -> str:
    """Describe a budget stop of a local method.

    Parameters
    ----------
    error : EvaluationBudgetExceededError
        Denied callback batch.

    Returns
    -------
    str
        Termination message that names the denied callback kind and its rows.
    """
    return (
        f"Evaluation budget denied a {error.callback_kind} batch of {error.requested_rows} rows; "
        "the result keeps the last accepted design."
    )
