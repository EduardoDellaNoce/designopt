# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded limited-memory BFGS (L-BFGS) minimization of a scalar objective.

Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) is a quasi-Newton method that stores no
matrix. It keeps at most m recent secant pairs: a displacement ``s = x_new - x`` and its gradient
change ``y = g_new - g``. The two-loop recursion applies the inverse-Hessian approximation of
these pairs to the gradient. The backward loop computes ``alpha_i = rho_i * s_i.T q`` with
``rho_i = 1 / (s_i.T y_i)``. The middle step scales the result by
``gamma = s.T y / (y.T y)`` of the newest pair. The forward loop rebuilds the product. Memory and
work are ``O(m * n)`` for n variables, so the method suits problems with many variables.

Armijo backtracking selects the step: it shortens a trial until the actual decrease is at least
a fraction of the decrease that the directional derivative predicts. The search starts at the
unit step, the natural step of a quasi-Newton direction, or at the box limit when that is
shorter. The Armijo condition does not ensure positive curvature ``s.T y``, which the update
needs. So a curvature guard decides which pairs enter the memory.

Bounds and failures change the memory:

- The bound handling and the descent fallback are those of the other gradient methods
  (:mod:`designoptpy.point.methods._gradient`). The descent fallback also clears the memory,
  because the stored pairs gave no usable direction. A two-loop direction that is not finite
  clears it too.
- When a search with stored pairs fails, the solver clears the memory and retries once with the
  projected negative gradient.

This is a projected method. It has no generalized Cauchy point and no subspace minimization, the
bound-specific steps of L-BFGS-B. After each accepted step, one gradient at the new design forms
the secant pair, the stationarity test, and the next direction. The method has no objective-change
stop rule: only the stationarity test gives CONVERGED.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.problem import OptimizationProblem
>>> from designoptpy.point.methods.limited_memory_bfgs import limited_memory_bfgs
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0])
>>> result = limited_memory_bfgs(problem)
>>> np.allclose(result.point, [1.0], atol=1e-4)
True
>>> result.history[0].update_applied
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    FirstDerivativeStencil,
    _evaluation_batch_size,
    _positive_coordinate_control,
    _relative_points,
)
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.line_search import BacktrackingOptions, backtracking_search
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _bounded_step_point,
    _budget_message,
    _evaluate_design,
    _gradient,
    _project_direction,
    _projected_gradient,
    _rejection_message,
    _single_initial_point,
    _TrialRecorder,
)
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    LineSearchResult,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class LimitedMemoryBFGSOptions(ImmutableArrayRecord):
    """Options of :func:`limited_memory_bfgs`.

    The numerical-gradient fields have the meaning of the same fields of
    :class:`designoptpy.point.LocalOptions`, which also states their tradeoffs.

    Attributes
    ----------
    memory_size : int, default=10
        Largest number of stored secant pairs, at least 1.
    max_iterations : int, default=200
        Largest number of steps, at least 0. A step with a failed search and its retry counts
        once.
    gradient_tolerance : float, default=1e-6
        Relative tolerance of the stationarity test, finite and at least 0 (see
        :mod:`designoptpy.point.methods._gradient`).
    gradient_step : float | FloatArray, default=cbrt(eps)
        Finite-difference step of the gradient, positive and finite, one scalar or one value per
        design variable. The default, about ``6.1e-6``, balances the truncation
        and rounding errors of the three-point stencil.
    typical_x : float | FloatArray, default=1.0
        Typical coordinate magnitude of the relative step scale ``max(|x_i|, typical_x[i])``,
        positive and finite, one scalar or one value per design variable.
    use_relative_step_size : bool, default=True
        True scales each step by ``max(|x_i|, typical_x[i])``; False uses the steps as absolute
        steps.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Finite-difference stencil. ``"two-point"`` costs about half the rows, with truncation
        error ``O(h)`` instead of ``O(h**2)``.
    gradient_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal stencil. A tuple of at least two distinct integers selects a
        general stencil of :func:`designoptpy.core.numdiff.gradient`. It raises ValueError with
        ``first_derivative_stencil="two-point"``.
    evaluation_batch_size : int | None, default=1
        Largest number of finite-difference probe rows in one objective call: ``1`` (one row
        per call), an integer ``k >= 2``, or None (the whole sweep in one call).
    curvature_tolerance : float, default=1e-10
        A pair is stored only when ``s.T y > curvature_tolerance * ||s|| * ||y||``, in [0, 1),
        because the ratio is the cosine of the angle between s and y.
    sufficient_decrease_fraction : float, default=1e-4
        Armijo fraction c in (0, 1). A trial step t is accepted when
        ``f(x + t d) <= f(x) + c * t * (g @ d)``; equality is accepted.
    step_contraction_factor : float, default=0.5
        Factor of the step after a rejected trial, in (0, 1).
    max_line_search_iterations : int, default=40
        Largest number of trials per Armijo search, at least 1.
    adaptive_initial_step : bool, default=False
        False starts every search at the unit step. True starts a search with an empty memory
        (the first step, and each step after a memory reset) at ``min(1, 1 / ||d||_2)`` for the
        projected negative gradient d, so the first trial moves at most one design unit.
        Tradeoff: the path, the counts, and possibly the status change. A start shorter than
        the accepted step gives a shorter step, because backtracking only contracts.
    retain_derivatives : bool, default=True
        True keeps the gradient, the direction, a discarded direction, and a copy of the stored
        pairs in each record. False stores empty arrays and skips the copy, so the history no
        longer grows with ``memory_size * n_variables`` per iteration.
    retain_derivative_records : bool, default=False
        True keeps the finite-difference record of the starting gradient in each record
        (``gradient_record``); None for ``gradient_function``. Tradeoff: about ``2 n`` rows of
        ``n`` coordinates per iteration. Iterates, counts, and statuses do not change.
    retain_line_search : bool, default=True
        True keeps the Armijo search records, a discarded search included. False stores None.
    retain_evaluations : bool, default=True
        True keeps the objective decomposition of each accepted design. False stores None and
        skips the record construction, so the penalty and barrier policies run only when the
        merit needs them (a positive ``penalty_constant``).
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all. Counts and
        ``n_iterations`` include every iteration.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint merit terms.
    stop_callback : StopCallback | None, default=None
        Called after each completed step, a failed search included. A True return stops the run
        with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    memory_size: int = 10
    max_iterations: int = 200
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    evaluation_batch_size: int | None = 1
    curvature_tolerance: float = 1e-10
    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_line_search_iterations: int = 40
    adaptive_initial_step: bool = False
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    retain_line_search: bool = True
    retain_evaluations: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        for name in ("memory_size", "max_line_search_iterations", "history_stride"):
            validate_integer(getattr(self, name), name, minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0.0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        for name in ("gradient_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        if not 0.0 <= self.curvature_tolerance < 1.0:
            raise ValueError("curvature_tolerance must lie in [0, 1).")
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        for name in (
            "use_relative_step_size",
            "adaptive_initial_step",
            "retain_derivatives",
            "retain_derivative_records",
            "retain_line_search",
            "retain_evaluations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        object.__setattr__(
            self,
            "gradient_relative_points",
            _relative_points(self.gradient_relative_points, "gradient_relative_points", 2),
        )
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        if (
            self.gradient_relative_points is not None
            and self.first_derivative_stencil == "two-point"
        ):
            raise ValueError(
                'gradient_relative_points conflicts with first_derivative_stencil="two-point".'
            )
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LimitedMemoryBFGSIteration(GradientIteration):
    """One limited-memory step with the curvature memory and the searches that it used.

    The regular direction and line-search fields describe the final attempt. All arrays and
    search records are read-only copies.

    Attributes
    ----------
    memory_steps, memory_gradient_changes : FloatArray
        Stored pairs s and y used for the direction, oldest first, shape
        (stored_pairs, n_variables). Shape (0, 0) when ``retain_derivatives`` is False.
    initial_inverse_scale : float
        Scale gamma of the two-loop recursion; 1 for an empty memory.
    memory_reset : bool
        True when the step cleared the memory: a two-loop direction that is not finite, the
        descent fallback, or a retry after a failed search.
    curvature : float | None
        ``s.T y`` of the accepted step. None when the design did not move, or when the budget
        denied the gradient at the accepted design.
    update_applied : bool
        True when the curvature guard stored the new pair.
    next_memory_size : int
        Number of stored pairs after this step, after removal of the oldest pair.
    discarded_search_direction : FloatArray | None
        Direction of a failed search with stored pairs, which a retry replaced; otherwise None.
        With ``retain_derivatives=False``, a retry stores an empty array instead.
    discarded_line_search : LineSearchResult | None
        Search record of that failed attempt; otherwise None, also when ``retain_line_search``
        is False.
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
    """Minimize a bounded problem with projected limited-memory BFGS.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`. A failed search after the retry gives
    NO_FEASIBLE_STEP.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Bounds can be finite or outward infinite.
    options : LimitedMemoryBFGSOptions | None
        Solver controls; None uses the defaults.
    gradient_function : GradientFunction | None
        Optional gradient callback (:data:`GradientFunction`). None uses bound-aware finite
        differences.

    Returns
    -------
    GradientOptimizationResult
        Final design, status, counts, and the retained :class:`LimitedMemoryBFGSIteration`
        records. ``counts.gradient`` counts the gradient at the initial design and one per
        accepted step. When the budget denies the initial evaluation, the result holds the
        initial design with a NaN objective.
    """
    options = LimitedMemoryBFGSOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    # Curvature memory: the pairs (s, y), with s.T y and y.T y of each pair, oldest first.
    steps: list[FloatArray] = []
    gradient_changes: list[FloatArray] = []
    curvatures: list[float] = []
    change_norms: list[float] = []

    def forget_pairs() -> None:
        """Clear the curvature memory, so the next direction is the negative gradient."""
        steps.clear()
        gradient_changes.clear()
        curvatures.clear()
        change_norms.clear()

    def first_trial(direction: FloatArray) -> BacktrackingOptions:
        """Return the Armijo options; see ``adaptive_initial_step`` for the first trial."""
        if not options.adaptive_initial_step or steps:
            return search_options
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm <= 1.0:
            return search_options
        return replace(search_options, initial_step=1.0 / norm)

    history: list[LimitedMemoryBFGSIteration] = []
    gradient_count = 0
    completed_iterations = 0
    gradient: FloatArray | None = None
    gradient_record: DerivativeResult | None = None
    stationarity_scale = 1.0
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    # Armijo backtracking from the unit step, the natural step of a quasi-Newton direction.
    search_options = BacktrackingOptions(
        sufficient_decrease_fraction=options.sufficient_decrease_fraction,
        step_contraction_factor=options.step_contraction_factor,
        max_iterations=options.max_line_search_iterations,
        initial_step=1.0,
    )
    try:
        current_value, current_record = _evaluate_design(
            evaluator, current, options.retain_evaluations
        )
        initial_value = current_value
        for iteration in range(1, options.max_iterations + 1):
            # Differentiate at the initial design. Later iterations reuse the gradient that
            # the previous accepted step computed.
            if gradient is None:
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
                gradient_count += 1
                # Converge at first-order stationarity: a small projected gradient.
                projected_gradient, _ = _projected_gradient(gradient, current, problem.bounds)
                stationarity = float(np.linalg.norm(projected_gradient, ord=np.inf))
                final_norm = stationarity
                stationarity_scale = max(1.0, stationarity)
                if stationarity <= options.gradient_tolerance * stationarity_scale:
                    status = OptimizationStatus.CONVERGED
                    message = _stationarity_message(
                        stationarity, options.gradient_tolerance * stationarity_scale
                    )
                    break

            # Process stored curvature pairs from newest to oldest; rho_i = 1 / (s_i.T y_i) uses
            # the curvature stored with the pair.
            reduced_gradient = gradient.copy()
            coefficients = np.empty(len(steps))
            reciprocal_curvatures = np.empty(len(steps))
            for pair_index in range(len(steps) - 1, -1, -1):
                reciprocal_curvatures[pair_index] = 1.0 / curvatures[pair_index]
                coefficients[pair_index] = reciprocal_curvatures[pair_index] * float(
                    steps[pair_index] @ reduced_gradient
                )
                reduced_gradient -= coefficients[pair_index] * gradient_changes[pair_index]

            # Use a scaled identity matrix gamma = s.T y / (y.T y) of the newest pair for
            # curvature outside the stored pairs.
            inverse_scale = 1.0
            if steps:
                inverse_scale = curvatures[-1] / change_norms[-1]
            inverse_product = inverse_scale * reduced_gradient
            # Process the stored pairs from oldest to newest to reconstruct the direction.
            for pair_index in range(len(steps)):
                correction = reciprocal_curvatures[pair_index] * float(
                    gradient_changes[pair_index] @ inverse_product
                )
                inverse_product += steps[pair_index] * (coefficients[pair_index] - correction)
            direction = -inverse_product
            memory_reset = False
            if not np.all(np.isfinite(direction)):
                # The stored pairs gave no usable direction: clear them.
                forget_pairs()
                inverse_scale = 1.0
                direction = -gradient.copy()
                memory_reset = True
            # Remove outward components at active bounds; a nondescent direction falls back
            # to the projected negative gradient, which no longer uses the pairs.
            direction, descent_fallback = _project_direction(
                direction, gradient, current, problem.bounds
            )
            if descent_fallback and steps:
                forget_pairs()
                inverse_scale = 1.0
                memory_reset = True
            # The record copies the pairs only when it retains derivatives.
            memory_steps = np.empty((0, 0))
            memory_changes = np.empty((0, 0))
            if options.retain_derivatives:
                memory_steps = np.asarray(steps, dtype=np.float64).reshape(-1, current.size)
                memory_changes = np.asarray(gradient_changes, dtype=np.float64).reshape(
                    -1, current.size
                )

            trials, search = _armijo_search(
                evaluator,
                current,
                current_value,
                gradient,
                direction,
                problem,
                first_trial(direction),
                options.retain_evaluations,
            )
            discarded_direction: FloatArray | None = None
            discarded_search: LineSearchResult | None = None
            if not search.converged and steps:
                # Projection onto bounds can reduce the usefulness of stored curvature.
                # If that search fails, retry once with the projected negative gradient.
                discarded_direction, discarded_search = direction, search
                forget_pairs()
                if options.retain_derivatives:
                    memory_steps = np.empty((0, current.size))
                    memory_changes = np.empty((0, current.size))
                inverse_scale = 1.0
                memory_reset = True
                direction, descent_fallback = _project_direction(
                    -gradient, gradient, current, problem.bounds
                )
                trials, search = _armijo_search(
                    evaluator,
                    current,
                    current_value,
                    gradient,
                    direction,
                    problem,
                    first_trial(direction),
                    options.retain_evaluations,
                )
            accepted = search.converged
            step_size = search.step_size if accepted else 0.0
            next_point = _bounded_step_point(current, step_size, direction, problem.bounds)
            unchanged = np.array_equal(next_point, current)

            # Keep the current state after a rejected or unchanged step. Otherwise reuse the
            # search evaluation of exactly next_point, and differentiate there.
            curvature: float | None = None
            update_applied = False
            next_gradient = gradient
            # An unchanged design reuses its gradient, which needs no new record.
            next_gradient_record: DerivativeResult | None = None
            budget_error: EvaluationBudgetExceededError | None = None
            if unchanged:
                next_value, next_record = current_value, current_record
            else:
                next_value, next_record = trials.value_at(next_point)
                try:
                    next_gradient, next_gradient_record = _gradient(
                        evaluator.scalar,
                        next_point,
                        options.gradient_step,
                        gradient_function,
                        problem.bounds,
                        value_at_point=next_value,
                        typical_x=options.typical_x,
                        objective_rows=evaluator.values,
                        stencil=options.first_derivative_stencil,
                        relative_points=options.gradient_relative_points,
                        use_relative_step_size=options.use_relative_step_size,
                        evaluation_batch_size=options.evaluation_batch_size,
                        retain_record=options.retain_derivative_records,
                    )
                    gradient_count += 1
                except EvaluationBudgetExceededError as error:
                    # Keep the accepted step; no secant pair can be formed, and the accepted
                    # design has no gradient.
                    budget_error = error
                    final_norm = None
                if budget_error is None:
                    # The stationarity measure of the accepted design is known before any stop
                    # check, so every later termination can report it.
                    projected_gradient, _ = _projected_gradient(
                        next_gradient, next_point, problem.bounds
                    )
                    final_norm = float(np.linalg.norm(projected_gradient, ord=np.inf))
                    displacement = next_point - current
                    gradient_change = next_gradient - gradient
                    curvature = float(displacement @ gradient_change)
                    change_norm = float(gradient_change @ gradient_change)
                    pair_scale = float(
                        np.linalg.norm(displacement) * np.linalg.norm(gradient_change)
                    )
                    update_applied = bool(
                        np.isfinite(curvature)
                        and np.isfinite(pair_scale)
                        and curvature > options.curvature_tolerance * pair_scale
                        and curvature > np.finfo(np.float64).tiny
                        and change_norm > np.finfo(np.float64).tiny
                    )
                    if update_applied:
                        steps.append(displacement)
                        gradient_changes.append(gradient_change)
                        curvatures.append(curvature)
                        change_norms.append(change_norm)
                        if len(steps) > options.memory_size:
                            del steps[0]
                            del gradient_changes[0]
                            del curvatures[0]
                            del change_norms[0]
            record = LimitedMemoryBFGSIteration(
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
                memory_steps=memory_steps,
                memory_gradient_changes=memory_changes,
                initial_inverse_scale=inverse_scale,
                memory_reset=memory_reset,
                discarded_search_direction=discarded_direction
                if discarded_direction is None or options.retain_derivatives
                else np.empty(0),
                discarded_line_search=discarded_search if options.retain_line_search else None,
                curvature=curvature,
                update_applied=update_applied,
                next_memory_size=len(steps),
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            current, current_value, current_record = next_point, next_value, next_record
            gradient, gradient_record = next_gradient, next_gradient_record
            if budget_error is not None:
                status = OptimizationStatus.MAX_EVALUATIONS
                message = _budget_message(budget_error)
                break
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if not accepted:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = _rejection_message(search)
                break
            if unchanged:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The accepted nonstationary step cannot change stored coordinates."
                break
            # Converge at first-order stationarity of the accepted design, measured above.
            assert final_norm is not None  # A moved design without a gradient stopped above.
            stationarity = final_norm
            if stationarity <= options.gradient_tolerance * stationarity_scale:
                status = OptimizationStatus.CONVERGED
                message = _stationarity_message(
                    stationarity, options.gradient_tolerance * stationarity_scale
                )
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
            gradient=gradient_count,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )


def _armijo_search(
    evaluator: ObjectiveEvaluator,
    point: FloatArray,
    value: float,
    gradient: FloatArray,
    direction: FloatArray,
    problem: OptimizationProblem,
    options: BacktrackingOptions,
    retain_record: bool,
) -> tuple[_TrialRecorder, LineSearchResult]:
    """Run bounded Armijo backtracking along one projected direction.

    The known start value and directional derivative spare a callback at ``point``. The trial
    recorder keeps the last trial for reuse at the accepted design.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the solver scalar.
    point : FloatArray
        Current design inside the bounds, shape (n_variables,).
    value : float
        Evaluator scalar at ``point``.
    gradient : FloatArray
        Gradient at ``point``.
    direction : FloatArray
        Bound-projected search direction.
    problem : OptimizationProblem
        Problem whose bounds limit and clip the trials.
    options : BacktrackingOptions
        Armijo fraction, contraction factor, trial limit, and first trial.
    retain_record : bool
        True keeps the decomposition record of each trial for the accepted design.

    Returns
    -------
    tuple[_TrialRecorder, LineSearchResult]
        The trial recorder and the search result.
    """
    trials = _TrialRecorder(evaluator, retain_record)
    maximum_step = float(problem.bounds.maximum_step(point, direction)[0])
    search = backtracking_search(
        trials,
        point,
        direction,
        maximum_step,
        directional_derivative=float(gradient @ direction),
        starting_value=value,
        bounds=problem.bounds,
        options=options,
    )
    return trials, search


def _stationarity_message(stationarity: float, threshold: float) -> str:
    """Return the CONVERGED message for a projected-gradient norm and its threshold."""
    return (
        f"Projected gradient norm {stationarity:.3g} is within "
        f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
    )
