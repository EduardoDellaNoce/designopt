# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with an inverse-Hessian approximation.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It uses the Broyden-Fletcher-Goldfarb-Shanno (BFGS) update to estimate inverse
curvature from successive gradients and displacements. If a curvature or finiteness check fails, it
keeps the preceding matrix. Bounds can be infinite.

The method starts with H_0 = I. At later iterates it forms s = x_k - x_(k-1) and
y = g_k - g_(k-1). The shared bfgs_inverse_update computes
H_k = (I-rho*s*y.T) H_(k-1) (I-rho*y*s.T) + rho*s*s.T,
where rho = 1/(y.T s), only when the curvature and finiteness guards pass.
The update approximates the inverse secant relation without calculating a Hessian at every
iteration.

At active bounds the step solves the curvature system on the free coordinates only. The free set
F holds the coordinates that are not blocked (at a bound with the negative gradient pointing out)
and not fixed; A holds the others. The direction is d_F = -S @ g_F and d_A = 0, with the Schur
complement S = H_FF - H_FA @ inv(H_AA) @ H_AF of the inverse approximation H. S equals
inv(B_FF) for the Hessian approximation B = inv(H), so d_F minimizes the quadratic model with the
active coordinates fixed: the projected-Newton step of Bertsekas. A full product -H @ g would
carry the blocked gradient into the free coordinates through the off-diagonal curvature. Without
an active bound, d = -H @ g. If the projected direction is not a descent direction, the shared
safeguard uses the projected negative gradient and keeps H.

The solver optionally normalizes the direction and applies bounded golden-section search.
Normalization preserves finite nonzero directions independently of objective scale. After every
gradient evaluation, before the line search, the solver reports CONVERGED when the projected
gradient norm is at most gradient_tolerance * max(1, ||pg_0||_inf). Absolute objective change is
the default stopping test. It measures progress, not stationarity. When it fires, the next pass
decides the status by the stationarity test: CONVERGED, otherwise STALLED, which is not a
success.

A rejected line search keeps the current design and reports NO_FEASIBLE_STEP. An accepted step
that cannot change stored coordinates reports NO_REPRESENTABLE_PROGRESS, without claiming
convergence. A budget denial reports MAX_EVALUATIONS at the last accepted design. Gradients
differentiate the ObjectiveEvaluator scalar, including configured constraint terms. Each retained
record describes the transition from starting_point to point. inverse_hessian is the matrix used
to form the direction. update_applied is None when no update was attempted, False when rejected,
and True when applied.

The inverse secant relation is H @ y = s.
It matches observed gradient change y to the corresponding displacement s.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import quasi_newton
>>> result = quasi_newton(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first = result.history[0]
>>> np.allclose(first.starting_point, [0.0], atol=1e-12)
True
>>> np.allclose(first.gradient, [-2.0], atol=1e-5)
True

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import (
    bfgs_inverse_update,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.line_search import golden_section_search
from designoptpy.point.methods._gradient import (
    GradientFunction,
    LineSearch,
    _bounded_step_point,
    _budget_message,
    _evaluate_design,
    _gradient,
    _has_converged,
    _normalize_if_requested,
    _project_direction,
    _projected_gradient,
    _rejection_message,
    _single_initial_point,
    _TrialRecorder,
    _validated_line_search,
)
from designoptpy.point.options import LocalOptions
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import (
    ConvergenceFunction,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    ObjectiveEvaluation,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QuasiNewtonIteration(GradientIteration):
    """Gradient iteration carrying an inverse-Hessian approximation.

    The record describes one transition and the inverse-curvature matrix used for its
    direction. Broyden-Fletcher-Goldfarb-Shanno (BFGS) update acceptance and the shared descent
    fallback (``descent_fallback``) are recorded independently.

    Attributes
    ----------
    inverse_hessian : FloatArray
        Approximation used to form this step's direction, shape (n_variables,
        n_variables), after any update. The reduced step uses its free-coordinate Schur
        complement.
    update_applied : bool | None
        ``None`` on the first step, ``True`` when the preceding displacement
        passed the BFGS curvature and finiteness guards, or ``False`` when the update was
        skipped.
    """

    inverse_hessian: FloatArray
    update_applied: bool | None = None


def _reduced_inverse(inverse_hessian: FloatArray, free: BoolArray) -> FloatArray:
    """Return the free-coordinate inverse curvature with the active coordinates fixed.

    The function returns the Schur complement ``H_FF - H_FA @ inv(H_AA) @ H_AF`` of the inverse
    approximation H, where F holds the free and A the active coordinates. For the Hessian
    approximation ``B = inv(H)``, block inversion gives ``inv(B_FF)`` equal to this complement.
    The product with ``-g_F`` therefore minimizes the quadratic model over the free
    coordinates.

    Parameters
    ----------
    inverse_hessian : FloatArray
        Symmetric positive definite inverse approximation, shape ``(n, n)``.
    free : BoolArray
        True for each free coordinate.

    Returns
    -------
    FloatArray
        Matrix of shape ``(n_free, n_free)``; ``H`` itself, not a copy, when no coordinate is
        active. The caller only multiplies it with the free gradient.
    """
    active = ~free
    if not np.any(active):
        return inverse_hessian
    reduced = inverse_hessian[np.ix_(free, free)]
    coupling = inverse_hessian[np.ix_(free, active)]
    return reduced - coupling @ np.linalg.solve(
        inverse_hessian[np.ix_(active, active)], inverse_hessian[np.ix_(active, free)]
    )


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

    The method uses one initial continuous design; bounds can be finite or outward infinite.
    After each gradient evaluation the solver tests stationarity first: CONVERGED when the projected
    gradient norm is at most ``options.gradient_tolerance * max(1, ||pg_0||_inf)``. Otherwise the
    Broyden-Fletcher-Goldfarb-Shanno (BFGS) update estimates inverse curvature from gradient
    differences, and the direction solves the reduced curvature system on the free coordinates.
    The shared descent safeguard keeps a usable direction before the bounded line search. When
    the stop rule fires, the next pass decides the status by the stationarity test: CONVERGED,
    otherwise STALLED. A rejected line search keeps the current design and gives
    NO_FEASIBLE_STEP. A budget denial gives MAX_EVALUATIONS at the last accepted design.

    The inverse secant relation matches gradient change to design displacement. The reduced step
    fixes the active coordinates and minimizes the quadratic model over the free ones, so the
    unit step stays meaningful at active bounds. The projected gradient, with blocked components
    zero, measures the first-order descent that the bounds still permit; its infinity norm is
    zero at a first-order stationary point.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, stop-rule, stationarity, finite-difference, curvature, and
        iteration controls; :class:`LocalOptions` defaults are used when omitted.
    line_search : LineSearch | None
        Optional ``(scalar, point, direction, maximum_step, *, starting_value,
        directional_derivative) -> LineSearchResult`` callback (:class:`LineSearch`). The solver
        passes the current scalar as ``starting_value`` and ``gradient @ direction`` as
        ``directional_derivative``, so an Armijo search such as
        ``functools.partial(backtracking_search, bounds=problem.bounds)`` evaluates only its
        trials. The callback must treat point and direction as read-only design vectors.
        It returns a finite step_size within ``[0, maximum_step]``; ``maximum_step`` is infinite
        on an unbounded ray. ``converged=True`` accepts the step. ``converged=False`` rejects it:
        the solver keeps the current design and stops with NO_FEASIBLE_STEP.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        The callback differentiates the complete evaluator scalar, including configured
        scalarization and constraint terms. It returns one finite real component
        per design variable; the method flattens the result to shape ``(n_variables,)``.
        If omitted, the method uses bound-aware finite differences.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` stop rule that replaces the objective-change rule.
        ``state`` is a :class:`~designoptpy.point.ConvergenceState` with the iteration (from
        one), the accepted design ``point`` and the design ``starting_point`` before the
        iteration, their evaluator scalars, ``tolerance=options.objective_tolerance``, and
        ``constraints=None``. The rule runs only after a changed endpoint. A true return value
        requests a stop. The stationarity test of the next pass then decides between CONVERGED
        and STALLED. The final feasibility check can override that decision.

    Returns
    -------
    GradientOptimizationResult
        Final design/objective, termination status, evaluation counts, and
        inverse-Hessian update history. ``counts.gradient`` includes the stationarity
        gradient of the pass after the stop rule fires. ``success`` is true only for
        CONVERGED at a feasible design. When the budget denies the initial evaluation, the
        result holds the initial design with a NaN objective and MAX_EVALUATIONS.
    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = float("nan")
    current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    inverse_hessian = np.eye(problem.bounds.dimension)
    previous_gradient: FloatArray | None = None
    previous_point: FloatArray | None = None
    history: list[QuasiNewtonIteration] = []
    completed_iterations = 0
    gradient_evaluations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    stationarity_scale: float | None = None
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    stagnant = False
    try:
        current_value, current_record = _evaluate_design(
            evaluator, current, options.retain_evaluations
        )
        initial_value = current_value
        # After the stop rule fires, one more pass tests stationarity at the accepted design.
        while completed_iterations < options.max_iterations or stagnant:
            # Differentiate the scalar objective at the start of this step.
            gradient, gradient_record = _gradient(
                evaluator.scalar,
                current,
                options.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_value,
                typical_x=options.typical_x,
                objective_rows=evaluator.values,
                stencil=options.first_derivative_stencil,
                relative_points=options.gradient_relative_points,
                use_relative_step_size=options.use_relative_step_size,
                evaluation_batch_size=options.evaluation_batch_size,
                retain_record=options.retain_derivative_records,
            )
            gradient_evaluations += 1
            # Converge at first-order stationarity: a small projected gradient.
            projected_gradient, blocked = _projected_gradient(gradient, current, problem.bounds)
            stationarity = float(np.linalg.norm(projected_gradient, ord=np.inf))
            final_norm = stationarity
            if stationarity_scale is None:
                stationarity_scale = max(1.0, stationarity)
            threshold = options.gradient_tolerance * stationarity_scale
            if stationarity <= threshold:
                status = OptimizationStatus.CONVERGED
                message = (
                    f"Projected gradient norm {stationarity:.3g} is within "
                    f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
                )
                break
            if stagnant:
                status = OptimizationStatus.STALLED
                message = (
                    f"Stop rule met, but the projected gradient norm {stationarity:.3g} exceeds "
                    f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
                )
                break
            iteration = completed_iterations + 1
            # Update the inverse approximation with the last step and gradient change.
            # The first iteration has no previous gradient, so its update_applied stays None.
            update_applied: bool | None = None
            if previous_gradient is not None and previous_point is not None:
                inverse_hessian, update_applied = bfgs_inverse_update(
                    inverse_hessian,
                    current - previous_point,
                    gradient - previous_gradient,
                    curvature_tolerance=options.curvature_tolerance,
                    form=options.inverse_update_form,
                )
            # Solve B_FF d_F = -g_F on the free set with the Schur complement of H; the active
            # coordinates stay.
            free = ~blocked & (problem.bounds.lower < problem.bounds.upper)
            direction = np.zeros_like(gradient)
            direction[free] = -(_reduced_inverse(inverse_hessian, free) @ gradient[free])
            # Keep the search ray inside the box; a non-descent direction falls back to the
            # projected negative gradient and keeps H.
            direction, descent_fallback = _project_direction(
                direction, gradient, current, problem.bounds
            )
            direction = _normalize_if_requested(direction, options.normalize_direction)
            maximum_step = float(problem.bounds.maximum_step(current, direction)[0])
            trials = _TrialRecorder(evaluator, options.retain_evaluations)
            search = (
                golden_section_search(
                    trials,
                    current,
                    direction,
                    maximum_step,
                    options=options.line_search,
                    starting_value=current_value,
                    bounds=problem.bounds,
                )
                if line_search is None
                else line_search(
                    trials,
                    current,
                    direction,
                    maximum_step,
                    starting_value=current_value,
                    directional_derivative=float(gradient @ direction),
                )
            )
            search = _validated_line_search(search, maximum_step)
            rejected = not search.converged
            step_size = 0.0 if rejected else search.step_size
            next_point = _bounded_step_point(current, step_size, direction, problem.bounds)
            unchanged = np.array_equal(next_point, current)
            # Keep the current state after a rejected or unchanged step. Otherwise reuse the
            # search evaluation of exactly next_point, or evaluate it.
            if unchanged:
                next_value, next_record = current_value, current_record
            else:
                next_value, next_record = trials.value_at(next_point)
                # The criterion detects small progress; stationarity decides convergence.
                stagnant = _has_converged(
                    current,
                    next_point,
                    current_value,
                    next_value,
                    iteration,
                    options.objective_tolerance,
                    convergence_function,
                    relative_tolerance=options.objective_relative_tolerance,
                )
            # Record both ends of the step before advancing the current iterate.
            history.append(
                QuasiNewtonIteration(
                    iteration=iteration,
                    point=next_point,
                    objective_value=next_value,
                    evaluation=next_record,
                    starting_point=current,
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=direction if options.retain_derivatives else np.empty(0),
                    step_size=step_size,
                    line_search=search if options.retain_line_search else None,
                    descent_fallback=descent_fallback,
                    gradient_record=gradient_record,
                    inverse_hessian=inverse_hessian
                    if options.retain_derivatives
                    else np.empty((0, 0)),
                    update_applied=update_applied,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            previous_point, previous_gradient = current, gradient
            current, current_value, current_record = next_point, next_value, next_record
            if not unchanged:
                final_norm = None
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if rejected:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = _rejection_message(search)
                break
            if unchanged:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The accepted nonstationary step cannot change stored coordinates."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop is a normal termination at the last accepted design.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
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
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )
