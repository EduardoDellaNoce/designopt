# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Shared machinery of the bounded gradient methods.

:mod:`designoptpy.point.methods` explains the theory that these methods share.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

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

if TYPE_CHECKING:
    from designoptpy.point.methods.limited_memory_bfgs import LimitedMemoryBFGSOptions
    from designoptpy.point.methods.spectral_projected_gradient import (
        SpectralProjectedGradientOptions,
    )
    from designoptpy.point.methods.truncated_newton import TruncatedNewtonOptions
    from designoptpy.point.options import LocalOptions


class MeritLineSearch(Protocol):
    """Search the nonsmooth merit of sequential quadratic programming.

    At a kink the one-sided slope exists even when the merit has no gradient.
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
        """Return a merit step as specified by ``sequential_quadratic_programming``."""
        ...


class LineSearch(Protocol):
    """Line-search callback of the smooth gradient methods.

    The solver supplies the start value, slope, bounds and a counted gradient callback.
    Pass ``line_search=strong_wolfe_search`` or ``line_search=approximate_wolfe_search``
    directly. For tighter curvature with conjugate gradients use
    ``functools.partial(strong_wolfe_search, options=StrongWolfeOptions(curvature_fraction=0.1))``.

    Return a finite ``step_size`` in ``[0, maximum_step]``. ``converged=True`` accepts the step.
    ``converged=False`` rejects it, whatever ``step_size`` holds: steepest descent, conjugate
    gradient, quasi-Newton, and modified Newton then keep the current design and stop with
    NO_FEASIBLE_STEP. Evaluate every trial through ``scalar``, so that the solver counts it and
    can reuse the last trial at the accepted design.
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
        trial_gradient: Callable[[FloatArray], FloatArray],
        bounds: Bounds,
    ) -> LineSearchResult:
        """Search along ``direction`` from ``point`` and return the selected step.

        Parameters
        ----------
        scalar : Callable[[FloatArray], float]
            Solver scalar of one design vector.
        point : FloatArray
            Start of the line, shape (n_variables,). Do not modify it.
        direction : FloatArray
            Search direction, shape (n_variables,). Do not modify it.
        maximum_step : float
            Largest admissible multiplier, at least 0; infinite on a ray without a bound.
        starting_value : float
            ``scalar(point)``, already evaluated by the solver.
        directional_derivative : float
            Slope ``gradient @ direction`` at the start. Descent requires a negative slope.
        trial_gradient : Callable[[FloatArray], FloatArray]
            Counted gradient of ``scalar`` at one trial design, shape (n_variables,).
        bounds : Bounds
            Clip trial designs to this box before calling the scalar or gradient.

        Returns
        -------
        LineSearchResult
            Selected step, acceptance flag, and the evaluated trials.
        """
        ...


GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
"""Gradient callback ``(scalar, point) -> gradient`` of the local point methods.

``scalar`` is the solver scalar, objective and configured constraint terms included, and
``point`` is a copy of the design vector. Return one finite derivative of that scalar per design
variable; the solver flattens the result to shape (n_variables,). The ``gradient_step`` option
sets the step of the built-in finite differences only. A callback that needs its own step can
capture it from the enclosing scope.
"""


def _validated_line_search(result: LineSearchResult, maximum_step: float) -> LineSearchResult:
    """Require a finite multiplier in the admissible line segment, and clip rounding excursions.

    The check applies also to a rejected search (``converged=False``); the solver decides
    whether to use the multiplier. The rounding allowance is ``32 * eps * max(1, maximum_step)``
    for a finite maximum and ``32 * eps * max(1, |step|)`` for an infinite one, with eps the
    float64 machine epsilon. The second form keeps the lower test meaningful on a ray, so a
    negative step is still rejected.

    Parameters
    ----------
    result : LineSearchResult
        Result of the line-search callback.
    maximum_step : float
        Largest multiplier that stays in the box, at least 0; infinite on a ray without a
        restricting bound.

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
    """Return a copy of the one continuous initial design.

    Infinite bounds pass this check. A method that needs a finite box also calls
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

    The method of moving asymptotes places its asymptotes a multiple of the design width from
    the design, so every coordinate needs a finite width.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds the method uses.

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
    """Scale a direction to unit Euclidean length on request; a zero direction stays zero.

    Division by the largest absolute component before the norm keeps very small directions from
    underflowing and large ones from overflowing.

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
    """Return True when the directional derivative ``direction @ gradient`` is negative.

    A zero or NaN product gives no evidence of descent. The plain product supports ordinary
    engineering magnitudes. A product that underflows to zero counts as no descent; an
    overflowed sum keeps the direction only when it is negative infinity.

    Parameters
    ----------
    direction : FloatArray
        Finite search direction, shape (n_variables,).
    gradient : FloatArray
        Finite objective gradient, shape (n_variables,).

    Returns
    -------
    bool
        True for a descent direction.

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
    """Return the projected gradient and the blocked set (see the module docstring).

    A fixed coordinate (equal bounds) with a nonzero gradient is always blocked. The projected
    gradient is minus the projection of the negative gradient onto the tangent cone of the box,
    the set of feasible first-order directions. The alternative ``x - clip(x - g)`` is not used,
    because it shrinks with the box width.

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
    """Evaluate and validate a callback or bound-aware finite-difference gradient.

    The callback receives a copy of the point. Without ``relative_points`` the finite
    differences use the nominal stencil of :mod:`designoptpy.point.differentiation`; with them,
    the general stencil of :func:`designoptpy.core.numdiff.gradient`. A known ``value_at_point``
    saves the objective row at ``point``.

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
        Optional callback that replaces finite differences.
    bounds : Bounds
        Design box; finite-difference probes stay inside it.
    value_at_point : float | None
        ``objective(point)`` when the caller already has it; it must equal that value. None
        evaluates the objective at ``point``.
    typical_x : float | FloatArray
        Positive typical coordinate magnitude of the step scale ``max(|x_i|, typical_x_i)``.
    objective_rows : Callable[[FloatArray], FloatArray] | None
        Batch form of ``objective``: design rows, shape (n_rows, n_variables), to one value per
        row, for example ``ObjectiveEvaluator.values``. Required for an ``evaluation_batch_size``
        other than ``1`` and for ``relative_points``.
    stencil : {"three-point", "two-point"}
        Nominal finite-difference stencil.
    relative_points : tuple[int, ...] | None
        Offsets of a general stencil, or None for the nominal stencil.
    use_relative_step_size : bool
        True scales ``step`` by ``max(|x_i|, typical_x_i)``; False uses it as the absolute step.
    evaluation_batch_size : int | None
        Largest number of probe rows in one objective call: ``1`` calls ``objective`` once per
        probe, None sends the sweep in one ``objective_rows`` call, and ``k`` cuts it into calls
        of at most ``k`` rows.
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

    Without ``relative_points`` the function runs the nominal sweep of
    :func:`~designoptpy.point.differentiation.finite_difference_hessian`; with them,
    :func:`designoptpy.core.numdiff.hessian`. The diagonal probes of either stencil also give
    the gradient, so ``with_gradient`` returns it without more rows.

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
    """Return one objective-change tolerance as a float; ``name`` names it in errors.

    Raises
    ------
    TypeError, ValueError
        The value is not one real number. ValueError also when it is negative, NaN, or
        infinite.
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

    The test is ``|current_value - previous_value| <= absolute_tolerance + relative_tolerance *
    max(|current_value|, |previous_value|)``. It is symmetric in the two values, and equality
    passes. It is the default stop rule of steepest descent, conjugate gradient, quasi-Newton,
    modified Newton, sequential linear programming (SLP), sequential quadratic programming
    (SQP), the method of moving asymptotes (MMA), and the penalty method. A small change shows
    stagnation, not stationarity. So these methods follow a True decision with a stationarity
    test (see :mod:`designoptpy.point.methods`), and the constrained methods also
    require feasibility.

    Population methods reach this rule through
    :func:`~designoptpy.point.methods.population.best_objective_change`: pass
    ``convergence_function=best_objective_change`` and both tolerances in
    ``convergence_options``, for example ``{"tolerance": 0.0, "relative_tolerance": 1e-8}``.

    Parameters
    ----------
    previous_value, current_value : float
        Two successive objective values, any float64 values. A NumPy scalar or a one-element
        array also passes.
    absolute_tolerance : float
        Allowance on the change in objective units, finite and at least 0.
    relative_tolerance : float
        Allowance relative to ``max(|current_value|, |previous_value|)``, finite and at least
        0. The default 0 gives the plain absolute test. With ``absolute_tolerance=0``, a
        positive value makes the decision independent of a positive rescaling of the objective.

    Returns
    -------
    bool
        True when the change lies within the combined tolerance. False when either value is
        NaN or infinite, because such a value gives no evidence of a small change. Two zeros
        pass for any tolerances.

    Raises
    ------
    TypeError, ValueError
        A value or a tolerance is not one real number. ValueError also when a tolerance is
        negative, NaN, or infinite.

    Notes
    -----
    The relative test divides both sides by ``scale = max(|current|, |previous|)``, so it
    cannot overflow near the float64 limit. The change becomes ``|current - previous| / scale``
    for equal signs, and ``|current| / scale + |previous| / scale`` otherwise, each term at most
    one. The unscaled test would give ``inf <= inf``, a false stop, for ``previous =
    -1.7976931348623157e308``, ``current = 1.7976931348623157e308``, and
    ``relative_tolerance = 1.1``; the scaled test gives ``2 <= 1.1``, False. The absolute test
    needs no scaling: its difference overflows only when the true change exceeds every finite
    tolerance.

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
    """Apply the caller's stop rule, or the objective-change default.

    A callback receives one :class:`ConvergenceState` without residuals; the state does not
    carry ``relative_tolerance``. Without a callback the function applies
    :func:`objective_change_within_tolerance`. A True result only requests the stationarity
    pass described in the module docstring.

    Parameters
    ----------
    previous_point, next_point : FloatArray
        Designs before and after the iteration, shape (n_variables,).
    previous_value, next_value : float
        Evaluator scalars at the previous and the accepted design.
    iteration : int
        One-based completed iteration.
    tolerance : float
        Absolute objective-change tolerance of the default rule, finite and at least 0; also
        the ``tolerance`` of the state.
    convergence_function : ConvergenceFunction | None
        Optional replacement rule ``(state) -> bool``.
    relative_tolerance : float
        Relative objective-change tolerance of the default rule, finite and at least 0.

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
    """Remove outward components at active bounds, with the descent fallback.

    The module docstring defines the descent fallback.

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
        A new projected direction, and True when the descent fallback replaced the method
        direction. A zero direction means that the bounds permit no first-order descent.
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
    """Return the step endpoint clipped to the box, with reached bounds placed exactly.

    After a positive step, each coordinate that moved toward a finite bound and ends within
    ``4 * eps * max(|x_i|, |b_i|)`` of it is placed on that bound. Here ``x_i`` is the
    coordinate before the step and ``b_i`` the bound. A zero step returns the clipped start.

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

    Notes
    -----
    The step to the step limit ``t = |b - x| / |d|`` reaches b in exact arithmetic. The four
    rounded operations of ``x + t * d`` give a landing error of at most ``3.5 * eps *
    max(|x|, |b|)`` to first order, so the factor 4 covers it. Without the placement, a
    coordinate one unit in the last place inside the bound is not blocked: the stationarity
    test cannot pass there, and the step limit of about ``1e-16`` makes the next line search
    fail.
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
    previous_value: float | None,
    current_value: float,
    slope: float,
    *,
    newton_direction: bool = False,
) -> GoldenSectionOptions:
    """Return the golden-section options, with a first trial from the previous decrease on request.

    ``LocalOptions.adaptive_initial_step`` states the rule. The fixed ``initial_step`` stays in
    the first iteration, or when the estimate is not positive and finite.

    Parameters
    ----------
    options : GoldenSectionOptions
        Configured line-search options.
    adaptive : bool
        True applies the rule (``LocalOptions.adaptive_initial_step``).
    previous_value : float | None
        Merit value at the start of the previous iteration, or None in the first iteration.
    current_value : float
        Merit value at the current design.
    slope : float
        Slope ``gradient @ direction`` of the current direction, negative for descent.
    newton_direction : bool, default=False
        True caps ``t0`` at ``initial_step``, for quasi-Newton and modified Newton directions.

    Returns
    -------
    GoldenSectionOptions
        ``options`` itself, or a copy with ``initial_step = t0``.
    """
    # A zero slope (for example after underflow) gives no estimate; Python float division by zero
    # raises instead of returning inf.
    if not adaptive or previous_value is None or slope == 0.0 or not np.isfinite(slope):
        return options
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        estimate = float(
            1.01 * 2.0 * (np.float64(current_value) - np.float64(previous_value)) / slope
        )
    if not np.isfinite(estimate) or estimate <= 0.0:
        return options
    if newton_direction:
        estimate = min(estimate, options.initial_step)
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
    ``(g(x + h e_j) - g(x - h e_j)) / (2 h)`` inside the box: two gradient calls per free
    coordinate and no objective row. Rows and columns carry different truncation and rounding
    errors, so the function returns the symmetric part ``0.5 * J + 0.5 * J.T``. Halving before
    the addition keeps every finite entry finite.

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
        True scales ``step`` by ``max(|x_i|, typical_x_i)``; False uses it as the absolute step.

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
        """Count one gradient call and return the validated gradient at ``design``."""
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

    Both branches make the same callback calls.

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


class _LineGradients:
    """Count solver and trial gradients and reuse the last trial at the accepted point."""

    def __init__(
        self,
        evaluator: ObjectiveEvaluator,
        bounds: Bounds,
        options: LocalOptions
        | LimitedMemoryBFGSOptions
        | SpectralProjectedGradientOptions
        | TruncatedNewtonOptions,
        gradient_function: GradientFunction | None,
    ) -> None:
        """Start the gradient count for one solver call."""
        self.evaluator = evaluator
        self.bounds = bounds
        self.options = options
        self.gradient_function = gradient_function
        self.calls = 0
        self.last: tuple[FloatArray, float, FloatArray, DerivativeResult | None] | None = None

    def evaluate(
        self, point: FloatArray, value: float | None
    ) -> tuple[FloatArray, DerivativeResult | None]:
        """Evaluate the same derivative with the same settings inside and outside the search."""
        options = self.options
        # A callback counts on entry, even if a scalar request inside it hits the budget.
        if self.gradient_function is not None:
            self.calls += 1
        gradient, record = _gradient(
            self.evaluator.scalar,
            point,
            options.gradient_step,
            self.gradient_function,
            self.bounds,
            value_at_point=value,
            typical_x=options.typical_x,
            objective_rows=self.evaluator.values,
            stencil=options.first_derivative_stencil,
            relative_points=options.gradient_relative_points,
            use_relative_step_size=options.use_relative_step_size,
            evaluation_batch_size=options.evaluation_batch_size,
            retain_record=options.retain_derivative_records,
        )
        if self.gradient_function is None:
            # Only a complete finite-difference stencil produces a gradient.
            self.calls += 1
            return gradient, record
        # The next trial may overwrite the callback's output buffer.
        return gradient.copy(), record

    def at_iterate(
        self, point: FloatArray, value: float
    ) -> tuple[FloatArray, DerivativeResult | None]:
        """Consume the last trial gradient only at its matching observation."""
        last, self.last = self.last, None
        if last is not None and value == last[1] and np.array_equal(last[0], point):
            return last[2], last[3]
        return self.evaluate(point, value)


class _TrialRecorder:
    """Evaluate line-search trials and keep the last one for reuse at the accepted design.

    An instance is the scalar that the solver passes to its line search. Golden-section search
    evaluates its returned step last, so the accepted design is usually the kept trial. Reuse
    saves one callback row per step and, for a noisy or stateful objective, keeps the value that
    selected the step.

    With retained records, each trial runs the full decomposition, so a penalty or barrier error
    surfaces at the trial that causes it. Only the record object waits until :meth:`value_at`,
    which builds it for the accepted trial alone; most trials are rejected.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the solver scalar.
    retain_record : bool
        True keeps the decomposition of each trial, for the record of the accepted design.
    gradients : _LineGradients
        Counts gradient calls for the full solve, including failed searches.
    """

    __slots__ = ("_evaluator", "_gradients", "_last", "_retain_record")

    def __init__(
        self, evaluator: ObjectiveEvaluator, retain_record: bool, gradients: _LineGradients
    ) -> None:
        """Start with no kept trial; the class docstring describes the parameters."""
        self._evaluator = evaluator
        self._retain_record = retain_record
        self._gradients = gradients
        self._last: tuple[FloatArray, float, Callable[[int], ObjectiveEvaluation] | None] | None = (
            None
        )

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one trial design vector, keep a copy, and return its scalar merit."""
        self._gradients.last = None
        design = np.array(point, dtype=np.float64, copy=True).reshape(-1)
        if self._retain_record:
            # The full decomposition runs now; only the record object waits for value_at.
            values, record = self._evaluator.evaluate_deferred(design)
            self._last = (design, float(values[0]), record)
        else:
            self._last = (design, self._evaluator.scalar(design), None)
        return self._last[1]

    def gradient(self, point: FloatArray) -> FloatArray:
        """Use the last trial as the stencil base when it matches the requested point."""
        last = self._last
        value = last[1] if last is not None and np.array_equal(last[0], point) else None
        gradient, record = self._gradients.evaluate(point, value)
        if value is not None:
            self._gradients.last = (point.copy(), value, gradient.copy(), record)
        return gradient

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
    """Return the NO_FEASIBLE_STEP message for a rejected search.

    A rejected trial at step zero shows that no evaluated step lowers the objective. A positive
    rejected trial shows only that this search failed, not that no lower value exists nearby.
    """
    if search.wolfe_options is not None:
        return "Line search found no step meeting its Wolfe or bound endpoint test."
    trial = search.last_rejected_trial
    if trial is not None and trial.step_size == 0.0:
        return "Line search found no descent: no evaluated step lowers the objective."
    return (
        "Line search rejected its selected step: the objective there is not lower than at the "
        "current design."
    )


def _budget_message(error: EvaluationBudgetExceededError) -> str:
    """Return the MAX_EVALUATIONS message that names the denied callback kind and its rows."""
    unit = "row" if error.requested_rows == 1 else "rows"
    return (
        f"The evaluation budget denied the {error.callback_kind} batch "
        f"({error.requested_rows} {unit}). The result keeps the last accepted design."
    )
