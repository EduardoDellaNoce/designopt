"""Provide shared gradient-method validation, bound projection, and stopping rules.

These helpers validate callback outputs and keep accepted steps inside the feasible line segment.
They project outward direction components to zero at active bounds. If projection removes descent,
they use the projected negative gradient and report this replacement, so each iteration record can
show it. The constrained local methods (SLP, SQP, MMA, penalty) use the same line-search callback,
the same gradient callback, and the same single-start check as the unconstrained methods. The
default stop rule compares successive scalar objective values rather than proving stationarity.
Stationarity requires no first-order decrease along directions permitted by the bounds. Each solver
therefore checks the projected gradient after this rule fires and reports STALLED when that check
fails.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from designopt.core.arrays import FloatArray, as_float_array
from designopt.point.differentiation import (
    finite_difference_gradient,
)
from designopt.point.problem import Bounds, OptimizationProblem, _as_real_scalar
from designopt.point.results import (
    LineSearchResult,
)

LineSearch = Callable[
    [Callable[[FloatArray], float], FloatArray, FloatArray, float], LineSearchResult
]
"""Line-search callback ``(scalar, point, direction, maximum_step) -> LineSearchResult``.

Every local point method with a line search, unconstrained or constrained, uses this contract.
"""


GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
"""Gradient callback ``(scalar, point) -> gradient`` shared by every local point method.

``scalar`` is the scalar function that the solver differentiates, and ``point`` is a copy of the
design vector. Return one finite derivative per design variable. A callback that wants a finite
difference step can capture it from the enclosing scope; the solver option sets the step of the
built-in finite differences only.
"""


ConvergenceFunction = Callable[[float, float, int], bool]


def _validated_line_search(result: LineSearchResult, maximum_step: float) -> LineSearchResult:
    """Require an accepted finite multiplier in the admissible line segment.

    Validate the result type and step_size, then clip rounding-scale excursions to the feasible
    interval. Validation uses the returned accepted multiplier even if the search itself did not
    converge. Rejected trials in the trace do not change this multiplier.

    The rounding allowance is ``32 * eps * max(1, maximum_step)``, where eps is the float64
    machine epsilon (the gap between 1 and the next larger float64 value).

    Parameters
    ----------
    result : LineSearchResult
        Result of the line-search callback.
    maximum_step : float
        Largest feasible multiplier along the search direction, finite and nonnegative.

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
    allowance = 32.0 * np.finfo(np.float64).eps * max(1.0, maximum_step)
    if not np.isfinite(step) or step < -allowance or step > maximum_step + allowance:
        raise ValueError("line_search step_size must lie in [0, maximum_step].")
    return replace(result, step_size=float(np.clip(step, 0.0, maximum_step)))


def _single_initial_point(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial point and reject population-shaped starts.

    Require one continuous design and finite lower and upper bounds, then return a copy of the
    design. A finite box gives local solvers a finite maximum step along each projected search
    direction. Unconstrained and constrained local methods share this check.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with one initial design, finite bounds, and no integer variables.

    Returns
    -------
    ndarray of shape (n_variables,)
        Copy of the initial design.

    Raises
    ------
    ValueError
        The problem declares integer variables, has an infinite bound, or has more than one
        initial design.
    """
    problem.require_continuous("local optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("local optimization requires finite bounds.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("local optimization requires exactly one initial point.")
    return np.asarray(problem.initial_design[0].copy(), dtype=np.float64)


def _normalize_if_requested(direction: FloatArray, normalize: bool) -> FloatArray:
    """Normalize a direction when requested while preserving a zero vector.

    Scale by the largest absolute component before calculating the Euclidean norm.
    This order preserves very small nonzero directions and avoids overflowing large finite norms.
    Return a zero direction unchanged. Normalization moves direction magnitude into the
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
    """Check the directional derivative sign without multiplying extreme raw scales.

    Scale each vector by its largest absolute component before calculating the dot product.
    Positive scaling preserves the derivative sign. A zero vector has no first-order descent.
    This avoids overflowing large derivatives or underflowing small negative derivatives to zero.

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
    direction_scale = float(np.max(np.abs(direction)))
    gradient_scale = float(np.max(np.abs(gradient)))
    if direction_scale == 0.0 or gradient_scale == 0.0:
        return False
    return float((direction / direction_scale) @ (gradient / gradient_scale)) < 0.0


def _gradient(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    relative_step: float,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
    *,
    value_at_point: float | None = None,
) -> FloatArray:
    """Evaluate and validate a caller-supplied or finite-difference gradient.

    Use bound-aware finite differences unless a gradient callback is supplied. Give the callback a
    copy of the point. Require one finite real component per variable because the direction
    calculation uses the gradient in design coordinates.

    The finite-difference stencil needs ``objective(point)``. The solvers already hold this value
    as their current scalar, so they pass it as ``value_at_point`` and the stencil makes no
    callback at ``point``. For a deterministic objective the gradient is unchanged; the run
    saves one objective row per gradient.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Scalar function of one design vector.
    point : FloatArray
        Design vector inside ``bounds``, shape ``(n_variables,)``.
    relative_step : float
        Finite positive relative step of the built-in finite differences.
    gradient_function : GradientFunction | None
        Optional ``(scalar, point) -> gradient`` callback that replaces finite differences.
    bounds : Bounds
        Design box; finite-difference probes stay inside it.
    value_at_point : float | None
        ``objective(point)`` when the caller already has it. It must equal that value. None
        evaluates the objective at ``point``.

    Returns
    -------
    ndarray of shape (n_variables,)
        Finite gradient of ``objective`` at ``point``.

    Raises
    ------
    ValueError
        The callback or the stencil returns a value that is not one finite real number per
        variable.
    """

    value = (
        finite_difference_gradient(
            objective,
            point,
            relative_step=relative_step,
            bounds=bounds,
            value_at_point=value_at_point,
        )
        if gradient_function is None
        else gradient_function(objective, point.copy())
    )
    gradient = as_float_array(value, name="gradient_function").reshape(-1)
    if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
        raise ValueError("gradient_function must return one finite value per variable.")
    return gradient


def _has_converged(
    previous_value: float,
    next_value: float,
    iteration: int,
    tolerance: float,
    convergence_function: ConvergenceFunction | None,
) -> bool:
    """Apply a caller-supplied stop policy or the objective-delta default.

    If a callback is supplied, return its Boolean decision for the previous value, next value, and
    iteration. Otherwise compare absolute objective change with the tolerance. This default measures
    progress without testing whether any bound-feasible first-order descent remains.
    A True result requests a stop. The calling solver then checks the projected gradient and
    reports CONVERGED or STALLED.

    Parameters
    ----------
    previous_value, next_value : float
        Evaluator scalars at the previous and the accepted design.
    iteration : int
        One-based completed iteration.
    tolerance : float
        Finite nonnegative bound on ``abs(next_value - previous_value)`` for the default rule.
    convergence_function : ConvergenceFunction | None
        Optional replacement rule with the call ``(previous_value, next_value, iteration)``.

    Returns
    -------
    bool
        True when the stop rule requests a stop.
    """

    if convergence_function is None:
        return abs(next_value - previous_value) <= tolerance
    return bool(convergence_function(previous_value, next_value, iteration))


def _project_direction(
    direction: FloatArray, gradient: FloatArray, point: FloatArray, bounds: Bounds
) -> tuple[FloatArray, bool]:
    """Remove outward active-bound components, falling back to projected descent.

    Copy the direction and zero components that point outside active lower or upper bounds. If the
    resulting direction fails the scalar descent check, repeat this projection for the negative
    gradient. This prevents immediate outward movement while preserving feasible local descent where
    possible.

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
