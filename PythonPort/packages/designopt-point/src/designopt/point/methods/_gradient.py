"""Shared gradient-method callbacks, bound projection, and stopping support.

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

    An incomplete search may return a usable accepted point. Rejected trials
    remain in its trace and do not establish an accepted multiplier.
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
    """Run the default golden-section line search along a search direction."""
    return golden_section_search(
        objective, start, direction, maximum_step, options=options.line_search
    )


def _single_initial_point(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial point and reject population-shaped starts."""
    problem.require_continuous("local optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("local optimization requires finite bounds.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("local optimization requires exactly one initial point.")
    return np.asarray(problem.initial_design[0].copy(), dtype=np.float64)


def _normalize_if_requested(direction: FloatArray, normalize: bool) -> FloatArray:
    """Normalize a direction when requested while preserving a zero vector."""
    if not normalize:
        return direction
    norm = float(np.linalg.norm(direction))
    return direction / norm if norm > 0.0 else np.zeros_like(direction)


def _gradient(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    relative_step: float,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
) -> FloatArray:
    """Evaluate and validate an injected or finite-difference gradient."""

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
    """Apply an injected convergence policy or objective-delta default."""

    if convergence_function is None:
        return abs(next_value - previous_value) <= tolerance
    return bool(convergence_function(previous_value, next_value, iteration))


def _project_direction(
    direction: FloatArray, gradient: FloatArray, point: FloatArray, bounds: Bounds
) -> FloatArray:
    """Remove outward active-bound components, falling back to projected descent."""
    projected = np.array(direction, copy=True)
    projected[
        ((point <= bounds.lower) & (projected < 0.0))
        | ((point >= bounds.upper) & (projected > 0.0))
    ] = 0.0
    if float(projected @ gradient) >= 0.0:
        projected = -gradient.copy()
        projected[
            ((point <= bounds.lower) & (projected < 0.0))
            | ((point >= bounds.upper) & (projected > 0.0))
        ] = 0.0
    return projected
