"""Provide shared gradient-method validation, bound projection, and stopping rules.

These helpers validate callback outputs and keep accepted steps inside the feasible line segment.
They project outward direction components to zero at active bounds.
If projection removes descent, they use the projected negative gradient.
The default convergence rule compares successive scalar objective values rather than proving
stationarity.
Stationarity requires no first-order decrease along directions permitted by the bounds.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from designopt.point.differentiation import (
    finite_difference_gradient,
)
from designopt.point.line_search import golden_section_search
from designopt.point.options import LocalOptions
from designopt.point.problem import (
    Bounds,
    FloatArray,
    OptimizationProblem,
    _as_real_array,
    _as_real_scalar,
)
from designopt.point.results import (
    LineSearchResult,
)

LineSearch = Callable[
    [Callable[[FloatArray], float], FloatArray, FloatArray, float], LineSearchResult
]


GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray, float], FloatArray]


ConvergenceFunction = Callable[[float, float, int], bool]


def _validated_line_search(result: LineSearchResult, maximum_step: float) -> LineSearchResult:
    """Require an accepted finite multiplier in the admissible line segment.

    Validate the result type and step_size, then clip rounding-scale excursions to the feasible
    interval. Validation uses the returned accepted multiplier even if the search itself did not
    converge. Rejected trials in the trace do not change this multiplier.
    """
    if not isinstance(result, LineSearchResult):
        raise TypeError("line_search must return LineSearchResult.")
    step = _as_real_scalar(result.step_size, name="line_search step_size")
    allowance = 32.0 * np.finfo(np.float64).eps * max(1.0, maximum_step)
    if not np.isfinite(step) or step < -allowance or step > maximum_step + allowance:
        raise ValueError("line_search step_size must lie in [0, maximum_step].")
    return replace(result, step_size=float(np.clip(step, 0.0, maximum_step)))


def _default_line_search(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    direction: FloatArray,
    maximum_step: float,
    *,
    options: LocalOptions,
) -> LineSearchResult:
    """Run the default golden-section line search along a search direction.

    Search the finite feasible interval using LocalOptions.line_search. Golden-section search
    reduces that interval by comparing scalar objective values at interior probes.
    """
    return golden_section_search(
        objective, start, direction, maximum_step, options=options.line_search
    )


def _single_initial_point(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial point and reject population-shaped starts.

    Require one continuous design and finite lower and upper bounds, then return a copy of the
    design. A finite box gives local solvers a finite maximum step along each projected search
    direction.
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
) -> FloatArray:
    """Evaluate and validate a caller-supplied or finite-difference gradient.

    Use bound-aware finite differences unless a gradient callback is supplied. Give the callback a
    copy of the point. Require one finite real component per variable because the direction
    calculation uses the gradient in design coordinates.
    """

    value = (
        finite_difference_gradient(objective, point, relative_step=relative_step, bounds=bounds)
        if gradient_function is None
        else gradient_function(objective, point.copy(), relative_step)
    )
    gradient = _as_real_array(value, name="gradient_function").reshape(-1)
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
    """Apply a caller-supplied convergence policy or objective-delta default.

    If a callback is supplied, return its Boolean decision for the previous value, next value, and
    iteration. Otherwise compare absolute objective change with the tolerance. This default measures
    progress without testing whether any bound-feasible first-order descent remains.
    """

    if convergence_function is None:
        return abs(next_value - previous_value) <= tolerance
    return bool(convergence_function(previous_value, next_value, iteration))


def _project_direction(
    direction: FloatArray, gradient: FloatArray, point: FloatArray, bounds: Bounds
) -> FloatArray:
    """Remove outward active-bound components, falling back to projected descent.

    Copy the direction and zero components that point outside active lower or upper bounds. If the
    resulting direction fails the scalar descent check, repeat this projection for the negative
    gradient. This prevents immediate outward movement while preserving feasible local descent where
    possible.
    """
    projected = np.array(direction, copy=True)
    projected[
        ((point <= bounds.lower) & (projected < 0.0))
        | ((point >= bounds.upper) & (projected > 0.0))
    ] = 0.0
    if not _is_descent_direction(projected, gradient):
        projected = -gradient.copy()
        projected[
            ((point <= bounds.lower) & (projected < 0.0))
            | ((point >= bounds.upper) & (projected > 0.0))
        ] = 0.0
    return projected
