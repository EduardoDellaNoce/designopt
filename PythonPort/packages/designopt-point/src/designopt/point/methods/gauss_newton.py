"""Minimize an unconstrained residual sum of squares with Gauss-Newton steps.

Accept a LeastSquaresProblem with one initial point and optional analytic residual Jacobian. Return
the accepted design, final residual vector, half-squared cost, counts, and retained step records.
Backtrack until the true cost strictly decreases and satisfies the Armijo sufficient-decrease
inequality. Only ``||J.T @ r||_inf <= gradient_tolerance`` certifies the selected first-order
convergence check. A small step with a remaining gradient reports stagnation.

For ``F(x) = 0.5 ||r(x)||²``, linearize ``r(x+p) ≈ r + Jp`` and solve ``min_p
||Jp+r||``.
Here, r is the residual vector and J is its Jacobian of first derivatives.
Solve this least-squares model directly instead of forming normal equations.
The minimum-norm solution supports rank-deficient Jacobians.
The local approximation can fail when residual curvature is large or the
initial point is unsuitable.
Each record distinguishes starting derivatives, full direction, final trial,
and accepted endpoint.

A minimum-norm solution has the shortest Euclidean step among equally good least-squares solutions.
Rank deficiency means fewer independent rows or columns than the smaller matrix dimension.
Normal equations multiply by J.T and can worsen numerical conditioning. Ill-conditioning means
small input errors can cause large solution changes.

This solver has no design bounds and no ``evaluation_budget``: a
LeastSquaresProblem holds neither, and no accounting boundary wraps the solver.
Its own evaluator counts the residual and Jacobian work; ``max_iterations`` limits the attempts.
The result's ``elapsed_seconds`` is the wall-clock time of this solver loop.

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
from time import perf_counter

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.core.validation import validate_integer
from designopt.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
    _residual_cost,
)
from designopt.point.problem import _normalize_real_fields
from designopt.point.results import (
    GradientIteration,
    LineSearchIteration,
    LineSearchResult,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class GaussNewtonOptions(LeastSquaresOptions):
    """Configure Gauss-Newton backtracking and inherited least-squares controls.

    Default sufficient_decrease_fraction=1e-4 requires that fraction of predicted
    first-order decrease in the Armijo inequality.
    Default step_contraction_factor=0.5 halves a rejected step.
    Require both factors strictly between zero and one.
    max_backtracks=30 permits 30 reductions after the first full-step attempt.
    LeastSquaresOptions supplies default 100 iterations, gradient_tolerance=1e-8,
    step_tolerance=1e-12, and numerical Jacobian controls.
    """

    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_backtracks: int = 30

    def __post_init__(self) -> None:
        """Validate inherited residual controls and the Armijo backtracking settings.

        Require a nonnegative backtrack count and both search factors strictly between zero and one.
        Contraction shortens rejected steps.
        The decrease fraction compares actual and predicted improvement.

        Raises
        ------
        TypeError
            If integer controls or inherited policy objects have incompatible types.
        ValueError
            If the inherited controls, backtrack count, or search factors are invalid.
        """
        _normalize_real_fields(self)
        LeastSquaresOptions.__post_init__(self)
        validate_integer(self.max_backtracks, "max_backtracks", minimum=0)
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GaussNewtonIteration(GradientIteration):
    """Record a residual linearization, its search trials, and the retained endpoint.

    residuals, jacobian, gradient, and search_direction belong to starting_point. trial_point and
    trial_objective describe the final trial, including a rejected trial. step_size is zero on
    failure and otherwise scales the full direction. line_search retains all Armijo trials,
    including rejections before an accepted step. jacobian_rank is the rank used by the minimum-norm
    least-squares solve. These separate fields keep sparse step histories interpretable.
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
    """Minimize half the squared residual norm with unconstrained Gauss-Newton steps.

    Use the supplied GaussNewtonOptions or its defaults and the problem's analytic or numerical
    residual Jacobian. Solve the residual linearization directly, then backtrack for strict cost
    decrease and Armijo sufficient decrease. Return the accepted endpoint and final residuals with
    exact callback counts and retained search records. Only a sufficiently small residual gradient
    reports convergence; a small nonstationary step reports stagnation.

    The residual Jacobian contains first derivatives.
    Linearization replaces residual change with J times the step.
    The minimum-norm solve selects the shortest equally good model step when derivative columns are
    dependent.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Explicit residual model and optional analytic Jacobian.
    options : GaussNewtonOptions | None
        Residual-gradient convergence, finite-difference, history, and backtracking controls.

    The solver has no design bounds and no ``evaluation_budget``; ``max_iterations`` limits
    its work.

    Returns
    -------
    LeastSquaresResult
        Final residual vector, half-squared cost, callback accounting, elapsed time, and
        read-only residual-linearization histories.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("gauss_newton requires LeastSquaresProblem.")
    started = perf_counter()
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
        # Solve the linear residual model directly. Dependent Jacobian columns are allowed.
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
        _retain_history(history, options.history_stride, options.history_limit)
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
        # Check stationarity at each accepted point, including the final permitted step.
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
        elapsed_seconds=perf_counter() - started,
    )
