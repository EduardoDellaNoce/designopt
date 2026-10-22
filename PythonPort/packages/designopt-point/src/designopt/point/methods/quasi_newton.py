"""Minimize a bounded scalar objective with an inverse-Hessian approximation.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It uses the Broyden-Fletcher-Goldfarb-Shanno (BFGS) update to estimate inverse
curvature from successive gradients and displacements. If a curvature check fails, it keeps the
preceding matrix. If the proposed direction fails the descent check, it resets the matrix to the
identity and uses steepest descent.

Start with H_0 = I. At later iterates form s = x_k - x_(k-1) and
y = g_k - g_(k-1). The shared bfgs_inverse_update computes
H_k = (I-rho*s*y.T) H_(k-1) (I-rho*y*s.T) + rho*s*s.T,
where rho = 1/(y.T s), only when the curvature and finiteness guards pass.
Form d_k = -H_k*g_k; a non-descent direction resets H_k to I and uses -g_k.
The update approximates the inverse secant relation without calculating a Hessian at every
iteration.

The solver projects the direction at active bounds, optionally normalizes it, and applies bounded
golden-section search. Normalization preserves finite nonzero directions independently of objective
scale. An accepted step that cannot change stored coordinates reports no representable progress,
without claiming convergence. A rejected zero step reports no feasible step. Gradients differentiate
the ObjectiveEvaluator scalar, including configured constraint terms. Absolute objective change is
the default stopping test. It measures progress, not stationarity. When it fires, one more gradient
g at the accepted design x decides the status: CONVERGED if the infinity norm of the projected
gradient mapping x - clip(x - g) is at most gradient_tolerance, otherwise STALLED, which is not a
success. Each retained record describes the transition from starting_point to point. inverse_hessian
is the matrix used to form the direction. update_applied is None when no update was attempted, False
when rejected, and True when applied. reset_to_identity records the later descent safeguard
independently.

The inverse secant relation is H @ y = s.
It matches observed gradient change y to the corresponding displacement s.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import quasi_newton
>>> result = quasi_newton(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first = result.history[0]
>>> np.allclose(first.starting_point, [0.0], atol=1e-12)
True
>>> np.allclose(first.gradient, [-2.0], atol=1e-5)
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    bfgs_inverse_update,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.line_search import golden_section_search
from designopt.point.methods._gradient import (
    ConvergenceFunction,
    GradientFunction,
    LineSearch,
    _gradient,
    _has_converged,
    _is_descent_direction,
    _normalize_if_requested,
    _project_direction,
    _single_initial_point,
    _validated_line_search,
)
from designopt.point.options import LocalOptions
from designopt.point.problem import OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuasiNewtonIteration(GradientIteration):
    """Gradient iteration carrying an inverse-Hessian approximation.

    The record describes one accepted transition and the inverse-curvature matrix used for its
    direction. Broyden-Fletcher-Goldfarb-Shanno (BFGS) update acceptance and a later identity reset
    are recorded independently.

    Attributes
    ----------
    inverse_hessian : FloatArray
        Approximation used to form this step's direction, shape (n_variables,
        n_variables), after any update or reset to the identity.
    update_applied : bool | None
        ``None`` on the first step, ``True`` when the preceding displacement
        passed the BFGS curvature guard, or ``False`` when the update was skipped.
    reset_to_identity : bool
        Whether the proposed direction failed the descent check and the matrix
        was subsequently reset. An applied update can still be followed by a reset.
    """

    inverse_hessian: FloatArray
    update_applied: bool | None = None
    reset_to_identity: bool = False


@account_evaluations
def quasi_newton(
    problem: OptimizationProblem,
    *,
    options: LocalOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using a guarded inverse-BFGS method.

    Use one initial continuous design with finite lower and upper bounds. The
    Broyden-Fletcher-Goldfarb-Shanno (BFGS) update estimates inverse curvature from gradient
    differences. Guarded updates and an identity reset preserve a usable descent direction before
    bounded line search. When the stop rule fires, one more gradient decides the status:
    CONVERGED if the projected gradient norm is at most ``options.gradient_tolerance``, otherwise
    STALLED.

    The inverse secant relation matches gradient change to design displacement. An identity reset
    restores ordinary negative-gradient motion when the curvature estimate cannot provide descent.
    The projected gradient mapping ``x - clip(x - g)`` measures the first-order descent that the
    bounds still permit; its infinity norm is zero at a first-order stationary point.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, stop-rule, stationarity, and iteration controls;
        :class:`LocalOptions` defaults are used when omitted.
    line_search : LineSearch | None
        Optional ``(scalar, point, direction, maximum_step) -> LineSearchResult``
        callback. Treat point and direction as read-only design vectors.
        Return a finite step_size within ``[0, maximum_step]``.
        The selected multiplier is used even if the search reports nonconvergence.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        Differentiate the complete evaluator scalar, including configured
        scalarization and constraint terms. Return one finite real component
        per design variable; the result is flattened to shape ``(n_variables,)``.
        If omitted, use bound-aware finite differences.
    convergence_function : ConvergenceFunction | None
        Optional ``(previous_value, next_value, iteration) -> bool`` callback that replaces
        the objective-change rule. Values are consecutive evaluator scalars; iteration starts
        at one. Return true to request a stop. The projected-gradient check then decides
        between CONVERGED and STALLED. Search-failure and final feasibility checks can override
        that decision.

    Returns
    -------
    GradientOptimizationResult
        Final design/objective, termination status, evaluation counts, and
        inverse-Hessian update history. ``counts.gradient`` includes the stationarity
        gradient when the stop rule fires. ``success`` is true only for CONVERGED at a
        feasible design.
    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    inverse_hessian = np.eye(problem.bounds.dimension)
    previous_gradient: FloatArray | None = None
    previous_point: FloatArray | None = None
    history: list[QuasiNewtonIteration] = []
    completed_iterations = 0
    gradient_evaluations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        # Differentiate the scalar objective at the start of this step.
        gradient = _gradient(
            evaluator.scalar,
            current,
            options.gradient_step,
            gradient_function,
            problem.bounds,
            value_at_point=current_value,
        )
        gradient_evaluations += 1
        update_applied: bool | None = None
        if previous_gradient is not None and previous_point is not None:
            inverse_hessian, update_applied = bfgs_inverse_update(
                inverse_hessian,
                current - previous_point,
                gradient - previous_gradient,
                curvature_tolerance=options.curvature_tolerance,
            )
        direction = -(inverse_hessian @ gradient)
        reset_to_identity = not _is_descent_direction(direction, gradient)
        if reset_to_identity:
            inverse_hessian = np.eye(problem.bounds.dimension)
            direction = -gradient
        # Keep the search ray inside the box before selecting a step length.
        direction, descent_fallback = _project_direction(
            direction, gradient, current, problem.bounds
        )
        direction = _normalize_if_requested(direction, options.normalize_direction)
        if not np.any(direction):
            status = OptimizationStatus.CONVERGED
            message = "No bound-feasible first-order descent direction remains."
            break
        maximum_step = float(problem.bounds.maximum_step(current, direction)[0])
        search = (
            golden_section_search(
                evaluator.scalar,
                current,
                direction,
                maximum_step,
                options=options.line_search,
                starting_value=current_value,
            )
            if line_search is None
            else line_search(evaluator.scalar, current, direction, maximum_step)
        )
        search = _validated_line_search(search, maximum_step)
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        unchanged = np.array_equal(next_point, current)
        # Record both ends of the step before advancing the current iterate.
        history.append(
            QuasiNewtonIteration(
                iteration=iteration,
                point=next_point,
                objective_value=next_value,
                evaluation=records[0] if options.retain_evaluations else None,
                starting_point=current,
                gradient=gradient if options.retain_derivatives else np.empty(0),
                search_direction=direction if options.retain_derivatives else np.empty(0),
                step_size=search.step_size,
                line_search=search if options.retain_line_search else None,
                descent_fallback=descent_fallback,
                inverse_hessian=inverse_hessian if options.retain_derivatives else np.empty((0, 0)),
                update_applied=update_applied,
                reset_to_identity=reset_to_identity,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        completed_iterations = iteration
        # The default test measures objective change, not gradient stationarity.
        converged = _has_converged(
            current_value,
            next_value,
            iteration,
            options.objective_tolerance,
            convergence_function,
        )
        previous_point, previous_gradient = current, gradient
        current, current_value = next_point, next_value
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if unchanged and search.step_size == 0.0 and not search.converged:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Line search failed to find an improving feasible step."
            break
        if unchanged:
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            message = "The accepted nonstationary step cannot change stored coordinates."
            break
        if converged:
            # The stop rule measures progress only. One more gradient at the accepted
            # design decides whether the stop is also first-order stationary.
            final_gradient = _gradient(
                evaluator.scalar,
                current,
                options.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_value,
            )
            gradient_evaluations += 1
            projected_mapping = current - problem.bounds.clip(current - final_gradient)[0]
            stationarity = float(np.linalg.norm(projected_mapping, ord=np.inf))
            if stationarity <= options.gradient_tolerance:
                status = OptimizationStatus.CONVERGED
                message = "Stop rule met and projected gradient is within gradient_tolerance."
            else:
                status = OptimizationStatus.STALLED
                message = (
                    "Stop rule met, but the projected gradient norm "
                    f"{stationarity:.3g} exceeds gradient_tolerance."
                )
            break
    return GradientOptimizationResult(
        problem=problem,
        point=current,
        objective_value=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=gradient_evaluations,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_value,
        history=tuple(history),
    )
