# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded quasi-Newton (BFGS) minimization of a scalar objective.

A Newton step uses the Hessian, the matrix of second derivatives. A quasi-Newton method instead
builds an approximation H of the inverse Hessian from gradient changes, so it needs only first
derivatives. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update makes H satisfy the inverse
secant relation ``H @ y = s`` for the last displacement ``s = x_k - x_(k-1)`` and gradient change
``y = g_k - g_(k-1)``:

``H_k = (I - rho s y.T) H_(k-1) (I - rho y s.T) + rho s s.T``, with ``rho = 1 / (y.T s)``.

The method starts with ``H_0 = I``. The update keeps H positive definite only when the curvature
``s.T y`` is positive, so :func:`~designoptpy.point.differentiation.bfgs_inverse_update` skips
it when a curvature or finiteness guard fails and keeps the previous matrix. Near a minimum with
a positive definite Hessian, the convergence is typically superlinear. The dense matrix costs
``O(n**2)`` memory for n variables; limited-memory BFGS avoids it.

At active bounds the step solves the curvature system on the free coordinates only. The free set
F holds the coordinates that are neither blocked nor fixed; the active set A holds the others.
The direction is ``d_F = -S @ g_F`` and ``d_A = 0``, with the Schur complement
``S = H_FF - H_FA @ inv(H_AA) @ H_AF``. S equals ``inv(B_FF)`` for the Hessian approximation
``B = inv(H)``, so ``d_F`` minimizes the quadratic model with the active coordinates fixed: the
projected-Newton step of Bertsekas. The full product ``-H @ g`` would instead carry the blocked
gradient into the free coordinates through the off-diagonal curvature.

The bound handling, the stationarity test, the stop rule, and the descent fallback are shared
with the other gradient methods; :mod:`designoptpy.point.methods` explains them. The
descent fallback keeps H unchanged.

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
    _first_trial_options,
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
from designoptpy.point.options import QuasiNewtonOptions, _check_options_type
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
    """Gradient iteration with the inverse-Hessian approximation of its direction.

    Attributes
    ----------
    inverse_hessian : FloatArray
        Approximation after this iteration's update, shape (n_variables, n_variables); the
        direction uses its free-coordinate Schur complement. Shape (0, 0) when
        ``QuasiNewtonOptions.retain_derivatives`` is False.
    update_applied : bool | None
        None on the first step, which has no update. True when the previous displacement passed
        the BFGS curvature and finiteness guards; False when the update was skipped.
    """

    inverse_hessian: FloatArray
    update_applied: bool | None = None


def _reduced_inverse(inverse_hessian: FloatArray, free: BoolArray) -> FloatArray:
    """Return the Schur complement ``H_FF - H_FA @ inv(H_AA) @ H_AF`` (see the module docstring).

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
    options: QuasiNewtonOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem with the guarded inverse BFGS method.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Bounds can be finite or outward infinite.
    options : QuasiNewtonOptions | None
        Solver controls; None uses the :class:`QuasiNewtonOptions` defaults.
    line_search : LineSearch | None
        Optional search callback (:class:`LineSearch`). None uses golden-section search with
        ``options.line_search``.
    gradient_function : GradientFunction | None
        Optional gradient callback (:data:`GradientFunction`). None uses bound-aware finite
        differences.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` rule that replaces the objective-change stop rule. It
        receives a :class:`~designoptpy.point.ConvergenceState` with
        ``tolerance=options.objective_tolerance`` and ``constraints=None``, only after a step
        that moved the design. A True return requests the stationarity pass.

    Returns
    -------
    GradientOptimizationResult
        Final design, status, counts, and the retained :class:`QuasiNewtonIteration` records.
        ``counts.gradient`` includes the gradient of the stationarity pass. When the budget
        denies the initial evaluation, the result holds the initial design with a NaN
        objective.

    Raises
    ------
    TypeError
        ``options`` is not exactly a :class:`QuasiNewtonOptions`.
    """

    options = QuasiNewtonOptions() if options is None else options
    _check_options_type(options, QuasiNewtonOptions)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = float("nan")
    current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    inverse_hessian = np.eye(problem.bounds.dimension)
    previous_gradient: FloatArray | None = None
    previous_point: FloatArray | None = None
    # Accepted step and slope of the previous iteration, for the adaptive first trial.
    previous_trial: tuple[float, float] | None = None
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
            slope = float(gradient @ direction)
            search = (
                golden_section_search(
                    trials,
                    current,
                    direction,
                    maximum_step,
                    options=_first_trial_options(
                        options.line_search,
                        options.adaptive_initial_step,
                        previous_trial,
                        slope,
                        newton_direction=True,
                    ),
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
                    directional_derivative=slope,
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
            if step_size > 0.0:
                previous_trial = (step_size, slope)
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
