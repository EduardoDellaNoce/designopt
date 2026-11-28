# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize bounded objectives with limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) steps.

The solver accepts one continuous starting point, finite or outward infinite bounds, and an
optional analytic gradient. It returns the retained design, evaluator scalar, termination
evidence, counts, and curvature/search history.

The solver stores at most m displacement pairs s = x_new - x and y = g_new - g. The backward loop
uses alpha_i = rho_i s_i.T q, where rho_i = 1/(s_i.T y_i). The solver scales its residual by
gamma = s.T y/(y.T y), then reconstructs the inverse-Hessian product in a forward loop. These two
loops are the two-loop recursion. The working storage and calculation cost O(m*n), where n is the
variable count, without a dense inverse Hessian. The solver stores a new pair only when its
relative curvature passes the guard. Armijo sufficient decrease alone does not ensure positive
curvature. Each stored pair keeps its curvature s.T y and its squared norm y.T y, which the guard
computed, so the recursion does not form them again.

The retained history is separate from the working memory. By default each iteration record keeps
a copy of the stored pairs, so the history grows with iterations times m times n. The options
``retain_derivatives``, ``retain_line_search``, and ``retain_evaluations`` drop these parts of the
records; the records still keep the designs, so the history grows with iterations times n.

The bounds use the shared rules of the line-search methods. Outward direction components at active
bounds are removed. If the projected direction is not a descent direction, the solver clears its
curvature memory and uses the projected negative gradient (the descent fallback).

Armijo backtracking (``backtracking_search``) starts at the unit step, or at the box limit when it
is shorter. If a memory-based search fails, the solver clears the memory and retries once with the
projected negative gradient. After a positive step, a coordinate that lands within rounding of the
bound ahead of it is placed on that bound.

After every gradient evaluation, the solver reports CONVERGED when the infinity norm of the
projected gradient, the gradient with blocked components zero, is at most
``gradient_tolerance * max(1, ||pg_0||_inf)``. A budget denial returns MAX_EVALUATIONS at the last
accepted design. Final configured constraint feasibility is checked separately.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Configure projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) optimization.

    The defaults are memory_size=10, max_iterations=200, and gradient_tolerance=1e-6.
    curvature_tolerance=1e-10 guards positive displacement/gradient-change curvature. The default
    Armijo fraction=1e-4 and contraction factor=0.5 are the textbook values. The solver permits
    40 trials per search and one projected-gradient retry after a memory-based failure.
    Retention and callbacks remain independent of curvature memory.

    A secant pair stores one design displacement and its gradient change. Two loops apply the
    inverse-curvature estimate from those pairs. The projected-gradient infinity norm measures the
    largest remaining bound-feasible first-order component. Armijo backtracking shortens a trial
    until the actual decrease meets a fraction of the decrease that the directional derivative
    predicts.

    Attributes
    ----------
    memory_size : int
        Maximum retained displacement/gradient-change pairs, at least one.
    max_iterations : int
        Maximum attempted optimization steps. A nonnegative integer.
    gradient_tolerance : float
        Finite nonnegative relative tolerance of the stationarity test; default ``1e-6``.
        The test passes when the infinity norm of the projected
        gradient, with blocked components zero, is at most
        ``gradient_tolerance * max(1, ||pg_0||_inf)``, with ``pg_0`` at the initial design. This
        is the rule of the other local methods; below an initial norm of one it is absolute.
    gradient_step : float | FloatArray
        Positive finite relative step for bound-aware numerical gradients, one scalar or one value
        per design variable. The default is ``cbrt(eps)``, about ``6.1e-6``. This value balances the
        truncation error ``O(h**2)`` of the three-point formulas against their rounding error
        ``O(eps / h)``. Coordinate i uses ``gradient_step[i] * max(|x_i|, typical_x[i])``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the design coordinates, one scalar or one value per
        design variable; default ``1.0``. It sets the finite-difference
        step scale where ``|x_i|`` is smaller. Only relative steps use it.
    use_relative_step_size : bool
        True (default) scales each finite-difference step by ``max(|x_i|, typical_x[i])``. False
        uses the steps as absolute steps at every design, for every finite-difference derivative
        of the solver. Tradeoff: an absolute step can round away at a large coordinate; the
        stencil check then raises ValueError.
    first_derivative_stencil : {"three-point", "two-point"}
        Stencil of the finite-difference gradient; default ``"three-point"``.
        ``"two-point"`` uses one one-sided probe per free coordinate instead of two, so a
        numerical first derivative costs about half the rows. Tradeoff: the truncation error
        grows from ``O(h**2)`` to ``O(h)``. Set the step to
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP` (``sqrt(eps)``) for a
        relative error near ``1e-8``; the default step gives about ``6e-6``. The stationarity
        test then uses the less accurate derivative, so iterates, counts, and statuses near a
        tolerance can change.
    gradient_relative_points : tuple[int, ...] | None
        None (default) keeps the nominal stencil of ``first_derivative_stencil``. A tuple of at
        least two distinct integers selects a general stencil of
        :func:`designoptpy.core.numdiff.gradient` with ``gradient_step``,
        ``use_relative_step_size``, ``typical_x``, ``evaluation_batch_size``, the problem bounds,
        and the current objective value. It raises ValueError with
        ``first_derivative_stencil="two-point"``. Tradeoff: more rows per gradient; set the step
        to match the stencil (see :class:`designoptpy.point.LocalOptions`).
    evaluation_batch_size : int | None
        Largest number of finite-difference probe rows in one objective call; default ``1``,
        one design row per call. None sends all probe designs of one sweep to the objective in
        one call; an integer ``k >= 2`` cuts each sweep into consecutive calls of at most ``k``
        rows. The derivative is the same for an objective that treats its rows independently.
        :class:`designoptpy.point.LocalOptions` states the tradeoffs: a large call is admitted
        or denied as a whole by an evaluation budget, the batch counts fall, and an objective
        that accepts only one design per call needs ``1``.
    curvature_tolerance : float
        The solver stores a pair only if ``s.T y > tolerance * ||s|| * ||y||``. The value lies in
        ``[0, 1)``, because the ratio is the cosine of the angle between s and y.
    sufficient_decrease_fraction : float
        Armijo fraction c in (0, 1): a trial step t is accepted when
        ``f(x + t d) <= f(x) + c * t * (g @ d)``. Equality is accepted.
    step_contraction_factor : float
        Step reduction factor in (0, 1) after a rejected trial.
    max_line_search_iterations : int
        Maximum trials per Armijo search, at least one. A failed search with
        stored curvature pairs permits one restarted steepest-descent search.
    adaptive_initial_step : bool
        False (default) starts every Armijo search at the unit step. True starts a search with
        an empty curvature memory (the first step, and each step after a memory reset) at
        ``min(1, 1 / ||d||_2)`` for the projected negative gradient d, so the first trial moves
        at most one design unit. The scaled directions of a filled memory keep the unit start.
        Tradeoff: the sampled steps change, so the path, the counts, and possibly the status
        change; a start that is shorter than the accepted step makes the step shorter, because
        backtracking only contracts.
    retain_derivatives : bool
        Whether each iteration record keeps the gradient, the search direction, the discarded
        direction of a retry, and a copy of the stored curvature pairs; default True. False
        stores empty arrays (shape ``(0,)`` or ``(0, 0)``) and skips the copy of the pairs, so
        the history no longer grows with ``memory_size * n_variables`` per iteration. A retry
        then keeps ``discarded_search_direction`` as an empty array, not None.
    retain_derivative_records : bool
        False (default) keeps no finite-difference record. True stores in each iteration record
        the :class:`~designoptpy.core.numdiff.DerivativeResult` of its starting ``gradient``
        (``gradient_record``): the evaluated probe designs, their objective values, the stencil
        offsets, the requested steps, and the row count. It is None for ``gradient_function``.
        The switch is independent of ``retain_derivatives`` and of history thinning. Tradeoff:
        a record holds about ``2 n`` rows of ``n`` coordinates per iteration; iterates, counts,
        and statuses do not change.
    retain_line_search : bool
        Whether each iteration record keeps the Armijo search records, including a discarded
        search; default True. False stores None.
    retain_evaluations : bool
        Whether the records keep the objective decomposition of each accepted design; default
        True. False stores None and skips the record construction, so the penalty and barrier
        policies run only when the merit needs them (a positive ``penalty_constant``).
    history_stride : int
        The solver retains the first, latest, and each stride-th iteration. A positive integer.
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
        """Validate memory, backtracking, and projected-gradient controls.

        The method requires positive memory and search limits, valid decrease factors, and
        finite derivative steps. Positive curvature guards make stored secant pairs usable by the
        two-loop recursion. The per-coordinate controls hold one scalar or one value per variable;
        the derivative functions check their length against the problem dimension.

        No explicit inputs. The initialized fields are documented on
        :class:`LimitedMemoryBFGSOptions`.

        Returns
        -------
        None
            The method validates and initializes this LimitedMemoryBFGSOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            If integer controls, evaluation settings, a boolean switch, or stop_callback have
            incompatible types.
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
    """Record the curvature memory and searches used by one limited-memory step.

    memory_steps and memory_gradient_changes contain direction pairs in oldest-first order, shape
    (stored_pairs, n_variables), or shape (0, 0) when ``retain_derivatives`` is False.
    initial_inverse_scale is gamma in the two-loop recursion.
    memory_reset reports a cleared memory: a nonfinite two-loop direction, the descent fallback
    (``descent_fallback``, the projected direction was not a descent direction), or a restart after
    search failure. discarded_search_direction and discarded_line_search retain a failed
    memory-based attempt when a projected-gradient retry was required. Both discarded fields are
    None otherwise. The regular direction and line-search fields describe the final attempt; memory
    fields describe the pairs used for it. curvature stores the accepted
    displacement/gradient-change inner product, or None when no step was accepted or the budget
    denied the gradient at the accepted design. update_applied records the curvature-guard
    decision, and next_memory_size includes oldest-pair removal. All arrays and search records are
    read-only copies of the recorded state.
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

    The function uses the configured analytic gradient or bound-aware finite differences. It
    stores only the selected recent displacement/gradient pairs and applies them through a
    two-loop recursion. It projects directions at active bounds with the shared descent
    fallback, and accepts steps by Armijo backtracking inside the box. After every gradient
    evaluation, it reports CONVERGED when the projected-gradient infinity norm is at most
    ``options.gradient_tolerance * max(1, ||pg_0||_inf)``. A rejected search after the retry gives
    NO_FEASIBLE_STEP. An accepted step that cannot change the stored coordinates gives
    NO_REPRESENTABLE_PROGRESS. A budget denial gives MAX_EVALUATIONS at the last accepted design.
    The function returns the retained candidate, evaluator value, counts, and curvature/search
    history; final configured constraint feasibility is checked after the run.

    A secant pair stores one design displacement and its gradient change. Two loops apply the
    inverse-curvature estimate from those pairs. The projected-gradient infinity norm measures the
    largest remaining bound-feasible first-order component; it is zero exactly at a first-order
    stationary point of the box problem. Armijo backtracking shortens a trial until the actual
    decrease meets a fraction of the decrease that the directional derivative predicts. It does not
    enforce the Wolfe curvature condition, so the curvature guard decides which pairs are stored.
    After an accepted step, one gradient at the new design forms the secant pair, the stationarity
    test, and the next direction.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design; bounds can be finite or outward infinite.
    options : LimitedMemoryBFGSOptions | None
        Memory, Armijo search, evaluation, stationarity, and history controls.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        The callback must differentiate the complete evaluator scalar, including configured
        scalarization and constraint terms. It returns one finite real component per
        variable; the result is flattened to shape ``(n_variables,)``.
        If omitted, the solver uses bound-aware finite differences.

    Returns
    -------
    GradientOptimizationResult
        Retained design and evaluator scalar, termination status, evaluation
        accounting, and read-only two-loop/curvature/search history. ``counts.gradient`` counts
        the gradient at the initial design and one per accepted step. When the budget denies the
        initial evaluation, the result holds the initial design with a NaN objective and
        MAX_EVALUATIONS.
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
        """Clear the curvature memory, so the next direction is the scaled negative gradient.

        Returns
        -------
        None
            The four memory lists are empty afterwards.
        """
        steps.clear()
        gradient_changes.clear()
        curvatures.clear()
        change_norms.clear()

    def first_trial(direction: FloatArray) -> BacktrackingOptions:
        """Return the Armijo options, with a shorter first trial for an empty memory on request.

        Parameters
        ----------
        direction : FloatArray
            Search direction of the next search.

        Returns
        -------
        BacktrackingOptions
            ``search_options``, or a copy with ``initial_step = min(1, 1 / ||d||_2)`` when
            ``adaptive_initial_step`` is on and the memory is empty.
        """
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

    The function limits the ray by the box and passes the known start value and directional
    derivative, so the search makes no callback at ``point``. The trial recorder keeps the last
    trial, so the solver can reuse its evaluation at the accepted design.

    Parameters
    ----------
    evaluator : ObjectiveEvaluator
        Evaluator of the solver scalar.
    point : FloatArray
        Current design inside the bounds, shape ``(n_variables,)``.
    value : float
        Evaluator scalar at ``point``.
    gradient : FloatArray
        Gradient at ``point``.
    direction : FloatArray
        Bound-projected descent direction.
    problem : OptimizationProblem
        Problem whose bounds limit and clip the trials.
    options : BacktrackingOptions
        Armijo fraction, contraction factor, trial limit, and first trial.
    retain_record : bool
        True keeps the decomposition record of each trial for the accepted design.

    Returns
    -------
    tuple[_TrialRecorder, LineSearchResult]
        The trial recorder and the search result; ``converged`` is the acceptance flag.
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
    """Describe a passed stationarity test.

    Parameters
    ----------
    stationarity : float
        Infinity norm of the projected gradient.
    threshold : float
        ``gradient_tolerance * max(1, ||pg_0||_inf)``.

    Returns
    -------
    str
        Termination message.
    """
    return (
        f"Projected gradient norm {stationarity:.3g} is within "
        f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
    )
