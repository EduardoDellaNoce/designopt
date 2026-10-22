"""Minimize bounded objectives with limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) steps.

Accept one continuous starting point, finite bounds, and optional analytic gradients. Return the
retained design, evaluator scalar, termination evidence, counts, and curvature/search history.
Project outward directions at active bounds, including points within eight relative machine epsilons
of a bound. If the proposed direction is unsuitable, clear its curvature memory and use projected
negative-gradient motion. Use bounded Armijo backtracking to require strict objective improvement
and sufficient decrease. If a memory-based search fails, clear the memory and retry once with
projected negative-gradient motion. Stop when the infinity norm of x - clip(x - g) meets
gradient_tolerance. Check final configured constraint feasibility separately.

Store at most m displacement pairs s = x_new - x and y = g_new - g. The backward loop uses alpha_i =
rho_i s_i.T q, where rho_i = 1/(s_i.T y_i). Scale its residual by gamma = s.T y/(y.T y), then
reconstruct the inverse-Hessian product in a forward loop. Storage and calculation cost O(m*n),
where n is the variable count, without a dense inverse Hessian. Store a new pair only when its
relative curvature passes the guard. Armijo sufficient decrease alone does not ensure positive
curvature.

This projected method has no generalized Cauchy-point or bound-constrained
subspace minimization used by L-BFGS-B.
Analytic gradients must differentiate the complete evaluator scalar, including
configured constraint terms.

A secant pair relates a design displacement to its gradient change.
O(m*n) means storage and work grow proportionally to stored pairs times variables.
L-BFGS-B is the bounded limited-memory BFGS method with additional bound-specific minimization
steps.

Examples
--------
>>> import numpy as np
>>> from designopt.point.problem import OptimizationProblem
>>> from designopt.point.methods.limited_memory_bfgs import limited_memory_bfgs
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0])
>>> result = limited_memory_bfgs(problem)
>>> np.allclose(result.point, [1.0], atol=1e-4)
True
>>> result.history[0].update_applied
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designopt.point.methods._gradient import GradientFunction, _gradient, _single_initial_point
from designopt.point.problem import OptimizationProblem, _normalize_real_fields
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    LineSearchIteration,
    LineSearchResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class LimitedMemoryBFGSOptions(ImmutableArrayRecord):
    """Configure projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) optimization.

    Default to memory_size=10, max_iterations=200, and gradient_tolerance=1e-6. Use
    curvature_tolerance=1e-10 to guard positive displacement/gradient-change curvature. Default
    Armijo fraction=1e-4 and contraction factor=0.5 require decreasing bounded trials. Permit 40
    trials per search and one projected-gradient retry after a memory-based failure. Retention and
    callbacks remain independent of curvature memory.

    A secant pair stores one design displacement and its gradient change. Two loops apply the
    inverse-curvature estimate from those pairs. The projected-gradient infinity norm measures the
    largest remaining bound-feasible first-order component. Armijo backtracking shortens a trial
    until actual decrease meets a fraction of predicted decrease.

    Attributes
    ----------
    memory_size : int
        Maximum retained displacement/gradient-change pairs, at least one.
    max_iterations : int
        Maximum attempted optimization steps. A nonnegative integer.
    gradient_tolerance : float
        Infinity-norm tolerance on the projected gradient mapping.
    gradient_step : float
        Relative step for bound-aware numerical gradients.
    curvature_tolerance : float
        Require s.T y > tolerance * ||s|| * ||y|| before storing a pair.
    sufficient_decrease_fraction : float
        Sufficient-decrease fraction in (0, 1).
    step_contraction_factor : float
        Step reduction factor in (0, 1).
    max_line_search_iterations : int
        Maximum trials per Armijo search, at least one. A failed search with
        stored curvature pairs permits one restarted steepest-descent search.
    history_stride : int
        Retain first, latest, and each stride-th iteration. A positive integer.
    history_limit : int | None
        Maximum retained iteration records after stride thinning. None keeps every selected
        record; a positive cap keeps the most recent records. Counts and ``n_iterations`` still
        include every iteration.
    evaluation : EvaluationOptions
        Scalarization and optional constraint terms.
    stop_callback : StopCallback | None
        Invoked after each completed step, including unsuccessful searches.
    """

    memory_size: int = 10
    max_iterations: int = 200
    gradient_tolerance: float = 1e-6
    gradient_step: float = np.sqrt(np.finfo(np.float64).eps)
    curvature_tolerance: float = 1e-10
    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_line_search_iterations: int = 40
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate memory, backtracking, and projected-gradient controls.

        Require positive memory and search limits, valid decrease factors, and finite derivative
        steps. Positive curvature guards make stored secant pairs usable by the two-loop recursion.

        Raises
        ------
        TypeError
            If integer controls, evaluation settings, or stop_callback have incompatible types.
        ValueError
            If counts, tolerances, derivative steps, or search factors violate their limits.
        """
        _normalize_real_fields(self)
        for name in ("memory_size", "max_line_search_iterations", "history_stride"):
            validate_integer(getattr(self, name), name, minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0.0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        if not np.isfinite(self.gradient_step) or self.gradient_step <= 0.0:
            raise ValueError("gradient_step must be finite and positive.")
        if not 0.0 <= self.curvature_tolerance < 1.0:
            raise ValueError("curvature_tolerance must lie in [0, 1).")
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LimitedMemoryBFGSIteration(GradientIteration):
    """Record the curvature memory and searches used by one limited-memory step.

    memory_steps and memory_gradient_changes contain direction pairs in oldest-first order, shape
    (stored_pairs, n_variables). initial_inverse_scale is gamma in the two-loop recursion.
    memory_reset reports a descent safeguard or a restart after search failure.
    discarded_search_direction and discarded_line_search retain a failed memory-based attempt when a
    projected-gradient retry was required. Both discarded fields are None otherwise. The regular
    direction and line-search fields describe the final attempt; memory fields describe the pairs
    used for it. curvature stores the accepted displacement/gradient-change inner product, or None
    when no step was accepted. update_applied records the curvature-guard decision, and
    next_memory_size includes oldest-pair removal. All arrays and search records are read-only
    copies of the recorded state.
    """

    memory_steps: FloatArray
    memory_gradient_changes: FloatArray
    initial_inverse_scale: float
    memory_reset: bool
    curvature: float | None
    update_applied: bool
    next_memory_size: int
    discarded_search_direction: FloatArray | None = None
    discarded_line_search: LineSearchResult | None = None


@account_evaluations
def limited_memory_bfgs(
    problem: OptimizationProblem,
    *,
    options: LimitedMemoryBFGSOptions | None = None,
    gradient_function: GradientFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded scalar with limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS).

    Use the configured analytic gradient or bound-aware finite differences. Store only the selected
    recent displacement/gradient pairs and apply them through a two-loop recursion. Project
    directions at active bounds and require improving Armijo steps. Return the retained candidate,
    evaluator value, counts, and curvature/search history. Convergence uses the projected-gradient
    infinity norm, followed by final configured constraint feasibility.

    A secant pair stores one design displacement and its gradient change. Two loops apply the
    inverse-curvature estimate from those pairs. The projected-gradient infinity norm measures the
    largest remaining bound-feasible first-order component. Armijo backtracking shortens a trial
    until actual decrease meets a fraction of predicted decrease.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design and finite box bounds.
    options : LimitedMemoryBFGSOptions | None
        Memory, Armijo search, evaluation, stationarity, and history controls.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        Differentiate the complete evaluator scalar, including configured
        scalarization and constraint terms. Return one finite real component per
        variable; the result is flattened to shape ``(n_variables,)``.
        If omitted, use bound-aware finite differences.

    Returns
    -------
    GradientOptimizationResult
        Retained design and evaluator scalar, termination status, evaluation
        accounting, and read-only two-loop/curvature/search history.
    """
    options = LimitedMemoryBFGSOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    values, records = evaluator.evaluate(current)
    initial_value = current_value = float(values[0])
    current_record = records[0]
    steps: list[FloatArray] = []
    gradient_changes: list[FloatArray] = []
    history: list[LimitedMemoryBFGSIteration] = []
    gradient_count = 0
    gradient: FloatArray | None = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    for iteration in range(1, options.max_iterations + 1):
        if gradient is None:
            gradient = _gradient(
                evaluator.scalar,
                current,
                options.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_value,
            )
            gradient_count += 1
        projected_mapping = current - problem.bounds.clip(current - gradient)[0]
        if np.linalg.norm(projected_mapping, ord=np.inf) <= options.gradient_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "Projected gradient is within tolerance."
            break

        # Process stored curvature pairs from newest to oldest.
        reduced_gradient = gradient.copy()
        coefficients = np.empty(len(steps))
        reciprocal_curvatures = np.empty(len(steps))
        for pair_index in range(len(steps) - 1, -1, -1):
            reciprocal_curvatures[pair_index] = 1.0 / float(
                steps[pair_index] @ gradient_changes[pair_index]
            )
            coefficients[pair_index] = reciprocal_curvatures[pair_index] * float(
                steps[pair_index] @ reduced_gradient
            )
            reduced_gradient -= coefficients[pair_index] * gradient_changes[pair_index]

        # Use a scaled identity matrix for curvature outside the stored pairs.
        inverse_scale = 1.0
        if steps:
            inverse_scale = float(steps[-1] @ gradient_changes[-1]) / float(
                gradient_changes[-1] @ gradient_changes[-1]
            )
        inverse_product = inverse_scale * reduced_gradient
        # Process the stored pairs from oldest to newest to reconstruct the direction.
        for pair_index in range(len(steps)):
            correction = reciprocal_curvatures[pair_index] * float(
                gradient_changes[pair_index] @ inverse_product
            )
            inverse_product += steps[pair_index] * (coefficients[pair_index] - correction)
        direction = -inverse_product
        bound_roundoff = 8.0 * np.finfo(np.float64).eps
        at_lower = current <= problem.bounds.lower + bound_roundoff * np.maximum(
            np.abs(current), np.abs(problem.bounds.lower)
        )
        at_upper = current >= problem.bounds.upper - bound_roundoff * np.maximum(
            np.abs(current), np.abs(problem.bounds.upper)
        )
        direction[(at_lower & (direction < 0.0)) | (at_upper & (direction > 0.0))] = 0.0
        memory_reset = not np.all(np.isfinite(direction)) or float(direction @ gradient) >= 0.0
        if memory_reset:
            steps.clear()
            gradient_changes.clear()
            inverse_scale = 1.0
            direction = -gradient.copy()
            direction[(at_lower & (direction < 0.0)) | (at_upper & (direction > 0.0))] = 0.0
        memory_steps = np.asarray(steps, dtype=np.float64).reshape(-1, current.size)
        memory_changes = np.asarray(gradient_changes, dtype=np.float64).reshape(-1, current.size)

        # Shorten the feasible trial step. Test sufficient decrease using its actual displacement.
        search_history: list[LineSearchIteration] = []
        accepted = False
        next_point, next_value, next_record = current, current_value, current_record
        discarded_direction: FloatArray | None = None
        discarded_search: LineSearchResult | None = None
        for search_attempt in range(2):
            step_size = min(1.0, float(problem.bounds.maximum_step(current, direction)[0]))
            search_history = []
            for search_iteration in range(1, options.max_line_search_iterations + 1):
                trial_point = problem.bounds.clip(current + step_size * direction)[0]
                if np.array_equal(trial_point, current):
                    break
                trial_values, trial_records = evaluator.evaluate(trial_point)
                trial_value = float(trial_values[0])
                search_history.append(
                    LineSearchIteration(
                        iteration=search_iteration,
                        search_type="armijo",
                        step_size=step_size,
                        point=trial_point,
                        objective=trial_value,
                        working_interval=(0.0, step_size),
                    )
                )
                sufficient_decrease = current_value + options.sufficient_decrease_fraction * float(
                    gradient @ (trial_point - current)
                )
                if trial_value < current_value and trial_value <= sufficient_decrease:
                    accepted = True
                    next_point, next_value, next_record = trial_point, trial_value, trial_records[0]
                    break
                step_size *= options.step_contraction_factor
            if accepted or not steps or search_attempt == 1:
                break
            # Projection onto bounds can reduce the usefulness of stored curvature.
            # If that search fails, retry once with the projected negative gradient.
            discarded_direction = direction.copy()
            discarded_search = LineSearchResult(
                step_size=0.0, iterations=tuple(search_history), converged=False
            )
            steps.clear()
            gradient_changes.clear()
            memory_steps = np.empty((0, current.size))
            memory_changes = np.empty((0, current.size))
            memory_reset = True
            inverse_scale = 1.0
            direction = -gradient.copy()
            direction[(at_lower & (direction < 0.0)) | (at_upper & (direction > 0.0))] = 0.0

        curvature: float | None = None
        update_applied = False
        next_gradient = gradient
        if accepted:
            next_gradient = _gradient(
                evaluator.scalar,
                next_point,
                options.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=next_value,
            )
            gradient_count += 1
            displacement = next_point - current
            gradient_change = next_gradient - gradient
            curvature = float(displacement @ gradient_change)
            pair_scale = float(np.linalg.norm(displacement) * np.linalg.norm(gradient_change))
            update_applied = bool(
                np.isfinite(curvature)
                and np.isfinite(pair_scale)
                and curvature > options.curvature_tolerance * pair_scale
                and curvature > np.finfo(np.float64).tiny
                and float(gradient_change @ gradient_change) > np.finfo(np.float64).tiny
            )
            if update_applied:
                steps.append(displacement)
                gradient_changes.append(gradient_change)
                if len(steps) > options.memory_size:
                    del steps[0]
                    del gradient_changes[0]
        record = LimitedMemoryBFGSIteration(
            iteration=iteration,
            point=next_point,
            objective_value=next_value,
            evaluation=next_record,
            starting_point=current,
            gradient=gradient,
            search_direction=direction,
            step_size=step_size if accepted else 0.0,
            line_search=LineSearchResult(
                step_size=step_size if accepted else 0.0,
                iterations=tuple(search_history),
                converged=accepted,
            ),
            memory_steps=memory_steps,
            memory_gradient_changes=memory_changes,
            initial_inverse_scale=inverse_scale,
            memory_reset=memory_reset,
            discarded_search_direction=discarded_direction,
            discarded_line_search=discarded_search,
            curvature=curvature,
            update_applied=update_applied,
            next_memory_size=len(steps),
        )
        history.append(record)
        _retain_history(history, options.history_stride, options.history_limit)
        current, current_value, current_record = next_point, next_value, next_record
        gradient = next_gradient
        if options.stop_callback is not None and options.stop_callback(record):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if not accepted:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Armijo search found no improving feasible step before stationarity."
            break
        projected_mapping = current - problem.bounds.clip(current - gradient)[0]
        if np.linalg.norm(projected_mapping, ord=np.inf) <= options.gradient_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "Projected gradient is within tolerance."
            break

    return GradientOptimizationResult(
        problem=problem,
        point=current,
        objective_value=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=gradient_count,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
    )
