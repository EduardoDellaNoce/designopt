"""Gauss-Newton with residual linearization and Armijo backtracking.

For ``F(x) = 0.5 ||r(x)||²``, linearize ``r(x+p) ≈ r + Jp`` and solve
``min_p ||Jp+r||``. A least-squares solve avoids forming normal equations and
returns a minimum-norm step even when J is rank deficient. Backtracking scales
that step until the true cost satisfies sufficient decrease. This is a local
unconstrained method; it can fail when the residual linearization is poor.

Only ``||J.T @ r||_inf <= gradient_tolerance`` certifies convergence. A small
step with a remaining gradient reports stagnation. Each record contains the
starting residual/Jacobian, full Gauss-Newton direction, accepted multiplier,
last trial, and accepted endpoint, so sparse histories remain interpretable.

Examples
--------
>>> import numpy as np
>>> from designopt.point.least_squares import LeastSquaresProblem
>>> problem = LeastSquaresProblem(
...     residual=lambda points: points - np.array([2.0, -1.0]),
...     initial_design=np.array([0.0, 0.0]),
... )
>>> result = gauss_newton(problem)
>>> np.allclose(result.point, [2.0, -1.0], atol=1e-7)
True
>>> np.allclose(result.history[0].search_direction, [2.0, -1.0], atol=1e-7)
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
    _residual_cost,
)
from designopt.point.options import _validate_integer
from designopt.point.problem import FloatArray, _normalize_real_fields
from designopt.point.results import (
    GradientIteration,
    LineSearchIteration,
    LineSearchResult,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class GaussNewtonOptions(LeastSquaresOptions):
    """Gauss-Newton controls in addition to :class:`LeastSquaresOptions`.

    ``sufficient_decrease_fraction`` is the fraction of predicted first-order
    decrease required in the Armijo inequality. ``step_contraction_factor``
    multiplies alpha after rejection. Both lie strictly between zero and one.
    ``max_backtracks`` allows that many reductions after the full-step attempt.
    """

    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_backtracks: int = 30

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        LeastSquaresOptions.__post_init__(self)
        _validate_integer(self.max_backtracks, "max_backtracks", 0)
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GaussNewtonIteration(GradientIteration):
    """Residual linearization at the start and accepted endpoint of one step.

    ``residuals``, ``jacobian``, ``gradient``, and ``search_direction`` belong to
    ``starting_point``. ``trial_point``/``trial_objective`` describe the final
    backtracking candidate, including a rejected one. ``step_size`` is zero on
    failure and otherwise multiplies the full direction. ``line_search`` stores
    every Armijo trial, including rejections before an accepted candidate.
    ``jacobian_rank`` is the rank used by the minimum-norm least-squares solve.
    """

    residuals: FloatArray
    jacobian: FloatArray
    trial_point: FloatArray
    trial_objective: float
    step_accepted: bool
    jacobian_rank: int


def gauss_newton(
    problem: LeastSquaresProblem, *, options: GaussNewtonOptions | None = None
) -> LeastSquaresResult:
    """Minimize an unconstrained residual sum of squares by Gauss-Newton.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Explicit residual model and optional analytic Jacobian.
    options : GaussNewtonOptions | None
        Stationarity, finite-difference, history, and backtracking controls.

    Returns
    -------
    LeastSquaresResult
        Final residual vector, half-squared cost, callback accounting, and
        immutable residual-linearization histories.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("gauss_newton requires LeastSquaresProblem.")
    options = GaussNewtonOptions() if options is None else options
    if not isinstance(options, GaussNewtonOptions):
        raise TypeError("options must be GaussNewtonOptions.")
    evaluator = _LeastSquaresEvaluator(problem, options.jacobian_step)
    current = problem.initial_design.copy()
    residuals = evaluator.residual(current)
    current_value = initial_value = _residual_cost(residuals)
    history: list[GaussNewtonIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    jacobian = evaluator.jacobian(current) if options.max_iterations else None
    completed_iterations = 0
    for iteration in range(1, options.max_iterations + 1):
        assert jacobian is not None
        with np.errstate(over="ignore", invalid="ignore"):
            gradient = jacobian.T @ residuals
        if not np.all(np.isfinite(gradient)):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The residual gradient overflowed; rescale the residual model."
            break
        if np.linalg.norm(gradient, ord=np.inf) <= options.gradient_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "Residual gradient is within tolerance."
            break
        # Solve the linear residual model directly; rank deficiency is allowed.
        direction, _, rank, _ = np.linalg.lstsq(jacobian, -residuals, rcond=None)
        with np.errstate(over="ignore", invalid="ignore"):
            directional_derivative = float(gradient @ direction)
        if not np.all(np.isfinite(direction)) or not np.isfinite(directional_derivative):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The residual linearization produced nonfinite step arithmetic."
            break
        if directional_derivative >= 0.0:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Residual linearization did not produce a descent direction."
            break
        step_size = 1.0
        accepted = False
        search_history: list[LineSearchIteration] = []
        for backtrack in range(options.max_backtracks + 1):
            trial_point = current + step_size * direction
            trial_residuals = evaluator.residual(trial_point)
            trial_value = _residual_cost(trial_residuals)
            search_history.append(
                LineSearchIteration(
                    iteration=backtrack + 1,
                    search_type="armijo",
                    step_size=step_size,
                    point=trial_point,
                    objective=trial_value,
                    working_interval=(0.0, step_size),
                )
            )
            if (
                trial_value
                <= current_value
                + options.sufficient_decrease_fraction * step_size * (directional_derivative)
                and trial_value < current_value
            ):
                accepted = True
                break
            if backtrack < options.max_backtracks:
                step_size *= options.step_contraction_factor
        endpoint = trial_point if accepted else current
        endpoint_value = trial_value if accepted else current_value
        history.append(
            GaussNewtonIteration(
                iteration=iteration,
                point=endpoint,
                objective_value=endpoint_value,
                starting_point=current,
                residuals=residuals,
                jacobian=jacobian,
                gradient=gradient,
                search_direction=direction,
                step_size=step_size if accepted else 0.0,
                line_search=LineSearchResult(
                    step_size=step_size if accepted else 0.0,
                    iterations=tuple(search_history),
                    converged=accepted,
                ),
                trial_point=trial_point,
                trial_objective=trial_value,
                step_accepted=accepted,
                jacobian_rank=int(rank),
            )
        )
        _retain_history(history, options.history_stride)
        completed_iterations = iteration
        small_step = np.linalg.norm(endpoint - current) <= options.step_tolerance * (
            1.0 + np.linalg.norm(current)
        )
        current, current_value = endpoint, endpoint_value
        if accepted:
            residuals = trial_residuals
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status, message = OptimizationStatus.STOPPED, "Stopped by callback."
            break
        if not accepted:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Backtracking could not find sufficient decrease."
            break
        # Check the gradient at the accepted point, including on the final step.
        jacobian = evaluator.jacobian(current)
        with np.errstate(over="ignore", invalid="ignore"):
            endpoint_gradient = jacobian.T @ residuals
        if not np.all(np.isfinite(endpoint_gradient)):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The residual gradient overflowed; rescale the residual model."
            break
        if np.linalg.norm(endpoint_gradient, ord=np.inf) <= options.gradient_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "Residual gradient is within tolerance."
            break
        if small_step:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Step stagnated with a nonstationary residual gradient."
            break
    return LeastSquaresResult(
        problem=problem.to_optimization_problem(),
        least_squares_problem=problem,
        point=current,
        final_residuals=residuals,
        objective_value=current_value,
        initial_point=problem.initial_design,
        initial_objective_value=initial_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=evaluator.counts(),
        history=tuple(history),
    )
