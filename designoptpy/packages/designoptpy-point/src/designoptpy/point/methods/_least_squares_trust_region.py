# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Trust radius controls and result accounting for the residual trust-region methods."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point.least_squares import LeastSquaresResult, _LeastSquaresEvaluator
from designoptpy.point.results import GradientIteration, OptimizationStatus


def _validate_radius(
    initial_radius: float, maximum_radius: float, acceptance_threshold: float
) -> None:
    """Require a usable radius and shrink the region after every rejection."""
    if not np.isfinite(initial_radius) or initial_radius <= 0.0:
        raise ValueError("initial_radius must be finite and positive.")
    if not np.isfinite(maximum_radius) or maximum_radius < initial_radius:
        raise ValueError("maximum_radius must be finite and at least initial_radius.")
    if not 0.0 < acceptance_threshold < 0.25:
        raise ValueError("acceptance_threshold must lie strictly between zero and 0.25.")


def _next_radius(radius: float, maximum_radius: float, step_norm: float, agreement: float) -> float:
    """Shrink below a poor trial's length. Expand only if the step used almost all the radius."""
    if agreement < 0.25:
        return 0.25 * min(step_norm, radius)
    if agreement > 0.75 and step_norm >= 0.95 * radius:
        return min(2.0 * radius, maximum_radius)
    return radius


def _small_step(displacement: FloatArray, current: FloatArray, step_tolerance: float) -> bool:
    """Compare Euclidean norms at a common scale even if a norm exceeds float64 range."""
    if step_tolerance == 0.0:
        return not np.any(displacement)
    scale = max(1.0, float(np.max(np.abs(displacement))), float(np.max(np.abs(current))))
    with np.errstate(under="ignore", over="ignore"):
        relative_step = np.hypot.reduce(displacement / scale) / (
            1.0 / scale + np.hypot.reduce(current / scale)
        )
    return bool(relative_step <= step_tolerance)


def _least_squares_result(
    evaluator: _LeastSquaresEvaluator,
    *,
    point: FloatArray,
    residuals: FloatArray | None,
    objective_value: float,
    initial_point: FloatArray,
    initial_objective_value: float,
    status: OptimizationStatus,
    message: str,
    n_iterations: int,
    subproblems: int,
    history: Sequence[GradientIteration],
    started: float,
    gradient_norm: float | None,
) -> LeastSquaresResult:
    """Keep the accepted observation and count solves even if the trial exceeded its budget."""
    problem, options = evaluator.problem, evaluator.options
    inliers, outliers = evaluator.residual_counts(residuals)
    return LeastSquaresResult(
        problem=problem.to_optimization_problem(loss=options.loss, loss_scale=options.loss_scale),
        least_squares_problem=problem,
        point=point,
        final_residuals=residuals,
        inlier_count=inliers,
        outlier_count=outliers,
        objective_value=objective_value,
        initial_point=initial_point,
        initial_objective_value=initial_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=n_iterations,
        counts=replace(evaluator.counts(), subproblems=subproblems),
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
        gradient_norm=gradient_norm,
    )
