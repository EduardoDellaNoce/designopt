# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded modified Newton minimization of a scalar objective.

Newton's method minimizes the local quadratic model ``m(d) = f + g.T d + d.T B d / 2`` built
from the gradient g and the Hessian B, the matrix of second derivatives. Near a minimum with a
positive definite Hessian, it converges quadratically. Positive definite means positive
curvature in every nonzero direction. Far from such a minimum, B can be indefinite or singular,
and then the model has no minimum. Modified Newton adds a multiple of the identity,
``B + tau * I``, until the matrix is positive definite. The step then keeps the curvature of B
and is a descent direction. A large shift approaches a scaled gradient step.

The shift tau is the smallest tried value for which the Cholesky factorization succeeds: Nocedal
and Wright, Numerical Optimization, Algorithm 3.3 (Cholesky with added multiple of the
identity). The Cholesky factorization writes a symmetric matrix as ``L @ L.T`` with a lower
triangular L, and it exists exactly when the matrix is positive definite. Each tried shift costs
one factorization and no callback row.

At active bounds the step solves the shifted system on the free coordinates only:
``(B_FF + tau * I) d_F = -g_F`` and ``d = 0`` on the other coordinates. The free set F holds the
coordinates that are neither blocked nor fixed. The reduced system minimizes the model with the
active coordinates fixed: the projected-Newton step of Bertsekas.

Each iteration needs a Hessian: from ``hessian_function``, from differences of
``gradient_function``, or from bound-aware finite differences of the objective. A
finite-difference Hessian costs ``O(n**2)`` objective rows for n variables, so the method suits
problems with few variables or cheap derivatives. The probes of the Hessian stencil also give the
three-point gradient; :class:`~designoptpy.point.ModifiedNewtonOptions` (``hessian_step``) states
when the solver reuses it.

The bound handling, the stationarity test, the stop rule, and the descent fallback are shared
with the other gradient methods; :mod:`designoptpy.point.methods` explains them.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import modified_newton
>>> result = modified_newton(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first = result.history[0]
>>> np.allclose(first.starting_point, [0.0], atol=1e-12)
True
>>> np.allclose(first.gradient, [-2.0], atol=1e-5)
True
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from designoptpy.core.arrays import FloatArray, as_float_array, expand_row
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.point._accounting import account_evaluations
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
    _gradient_difference_hessian,
    _has_converged,
    _normalize_if_requested,
    _objective_hessian,
    _project_direction,
    _projected_gradient,
    _rejection_message,
    _single_initial_point,
    _TrialRecorder,
    _validated_line_search,
)
from designoptpy.point.options import ModifiedNewtonOptions, _check_options_type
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
class NewtonIteration(GradientIteration):
    """Gradient iteration with the Hessian and the identity shift of its direction.

    The shifted system is positive definite, so ``descent_fallback`` can be True only through
    rounding.

    Attributes
    ----------
    hessian : FloatArray
        Symmetric Hessian of the evaluator scalar at ``starting_point`` before the shift, shape
        (n_variables, n_variables). Shape (0, 0) when
        ``ModifiedNewtonOptions.retain_derivatives`` is False.
    hessian_shift : float
        Multiple of the identity added to the free-coordinate Hessian block, at least 0. Zero
        when that block is positive definite.
    hessian_record : DerivativeResult | None
        Finite-difference record of ``hessian`` with
        ``ModifiedNewtonOptions.retain_derivative_records=True``; otherwise None, also for a
        ``hessian_function`` or ``hessian_from_gradient`` Hessian. Its ``values[0, 0]`` equals
        ``hessian``, and its ``gradient_values[0, 0]`` holds the gradient of the same stencil.
        When the Hessian sweep also supplies the gradient, ``gradient_record`` is this object.
    """

    hessian: FloatArray
    hessian_shift: float = 0.0
    hessian_record: DerivativeResult | None = None


HessianFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
"""Hessian callback ``(scalar, point) -> hessian`` of modified Newton and trust region.

``scalar`` is the solver scalar, objective and configured constraint terms included, and
``point`` is a copy of the design vector. Return a finite matrix of shape
(n_variables, n_variables). The solver accepts an asymmetry ``max|H - H.T|`` up to
``1e-8 * max|H|``, the rounding of mixed second derivatives, and uses the symmetric part
``0.5 * H + 0.5 * H.T``. A larger asymmetry raises ValueError.
"""


def _cholesky_with_added_identity(matrix: FloatArray) -> tuple[FloatArray, float]:
    """Factor ``matrix + shift * I`` with the smallest tried shift (Algorithm 3.3).

    With ``beta = 1e-3``, the first shift is zero when the smallest diagonal entry is positive,
    otherwise ``beta - min(diag(matrix))``. After a failed factorization the next shift is
    ``max(2 * shift, beta)``. The factorization reads the lower triangle only.

    Parameters
    ----------
    matrix : FloatArray
        Symmetric finite Hessian block, shape ``(n, n)``.

    Returns
    -------
    factor : FloatArray
        Lower triangular Cholesky factor, shape ``(n, n)``.
    shift : float
        Added multiple of the identity; zero when ``matrix`` is positive definite.

    Raises
    ------
    ValueError
        No finite shift makes the matrix positive definite.

    Notes
    -----
    Adding ``tau * I`` raises every eigenvalue by tau, so some finite tau always succeeds. The
    zero start keeps a positive definite matrix unchanged. A positive definite matrix has a
    positive diagonal, so the start ``beta - min(diag)`` skips shifts that cannot succeed.
    Doubling needs a number of attempts that grows only with the logarithm of the needed shift.
    """
    minimum_shift = 1e-3
    size = matrix.shape[0]
    if size == 0:
        return np.zeros((0, 0)), 0.0
    smallest_diagonal = float(np.min(np.diag(matrix)))
    shift = 0.0 if smallest_diagonal > 0.0 else minimum_shift - smallest_diagonal
    identity = np.eye(size)
    while np.isfinite(shift):
        try:
            factor = np.linalg.cholesky(matrix + shift * identity)
        except np.linalg.LinAlgError:
            factor = None
        if factor is not None and np.all(np.isfinite(factor)):
            return factor, float(shift)
        shift = max(2.0 * shift, minimum_shift)
    raise ValueError("No finite multiple of the identity makes the Hessian positive definite.")


def _same_derivative_steps(options: ModifiedNewtonOptions, size: int) -> bool:
    """Return True when ``gradient_step`` and ``hessian_step`` are equal per coordinate.

    The Hessian stencil gives the same gradient as the gradient stencil only for equal steps;
    ``typical_x`` is one shared option, so the steps decide.

    Parameters
    ----------
    options : ModifiedNewtonOptions
        Solver controls.
    size : int
        Number of design variables.

    Returns
    -------
    bool
        True for equal steps.
    """
    gradient_steps = expand_row(options.gradient_step, size, name="gradient_step")
    hessian_steps = expand_row(options.hessian_step, size, name="hessian_step")
    return bool(np.array_equal(gradient_steps, hessian_steps))


@account_evaluations
def modified_newton(
    problem: OptimizationProblem,
    *,
    options: ModifiedNewtonOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: HessianFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem with shifted Newton directions on the free coordinates.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`. A pass whose stationarity test passes
    computes no Hessian, unless the shared stencil supplies its gradient.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Bounds can be finite or outward infinite.
    options : ModifiedNewtonOptions | None
        Solver controls; None uses the :class:`ModifiedNewtonOptions` defaults.
    line_search : LineSearch | None
        Optional search callback (:class:`LineSearch`). None uses golden-section search with
        ``options.line_search``.
    gradient_function : GradientFunction | None
        Optional gradient callback (:data:`GradientFunction`). None uses bound-aware finite
        differences.
    hessian_function : HessianFunction | None
        Optional Hessian callback (:data:`HessianFunction`). None uses finite differences, or
        differences of ``gradient_function`` with ``options.hessian_from_gradient``.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` rule that replaces the objective-change stop rule. It
        receives a :class:`~designoptpy.point.ConvergenceState` with
        ``tolerance=options.objective_tolerance`` and ``constraints=None``, only after a step
        that moved the design. A True return requests the stationarity pass.

    Returns
    -------
    GradientOptimizationResult
        Final design, status, counts, and the retained :class:`NewtonIteration` records.
        ``counts.gradient`` includes the gradient of the stationarity pass and the gradient
        calls of ``hessian_from_gradient``; ``counts.hessian`` counts the computed Hessians.
        When the budget denies the initial evaluation, the result holds the initial design
        with a NaN objective.

    Raises
    ------
    TypeError
        ``options`` is not exactly a :class:`ModifiedNewtonOptions`.
    ValueError
        The Hessian has another shape, a value that is not finite, or an asymmetry above
        ``1e-8 * max|H|``. No finite identity shift makes the free-coordinate block positive
        definite. ``options.hessian_from_gradient`` is set without ``gradient_function`` or
        together with ``hessian_function``.
    """

    options = ModifiedNewtonOptions() if options is None else options
    _check_options_type(options, ModifiedNewtonOptions)
    if options.hessian_from_gradient and (
        gradient_function is None or hessian_function is not None
    ):
        raise ValueError(
            "hessian_from_gradient requires gradient_function and no hessian_function."
        )
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = float("nan")
    current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    history: list[NewtonIteration] = []
    completed_iterations = 0
    # Accepted step and slope of the previous iteration, for the adaptive first trial.
    previous_trial: tuple[float, float] | None = None
    gradient_evaluations = 0
    hessian_evaluations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    stationarity_scale: float | None = None
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    stagnant = False
    # With equal steps, equal stencil offsets, and no callbacks, the Hessian stencil also supplies
    # the gradient. Its diagonal probes give the three-point gradient, so a two-point gradient
    # needs its own sweep. Equal general offsets give the gradient of the general Hessian stencil.
    shared_stencil = (
        gradient_function is None
        and hessian_function is None
        and options.first_derivative_stencil == "three-point"
        and options.gradient_relative_points == options.hessian_relative_points
        and _same_derivative_steps(options, current.size)
    )
    try:
        current_value, current_record = _evaluate_design(
            evaluator, current, options.retain_evaluations
        )
        initial_value = current_value
        # After the stop rule fires, one more pass tests stationarity at the accepted design.
        while completed_iterations < options.max_iterations or stagnant:
            # Differentiate the scalar objective at the start of this step; the known objective
            # is the stencil base value.
            hessian: FloatArray | None = None
            hessian_record: DerivativeResult | None = None
            if shared_stencil:
                shared_gradient, hessian, hessian_record = _objective_hessian(
                    evaluator.scalar,
                    evaluator.values,
                    current,
                    options.hessian_step,
                    problem.bounds,
                    value_at_point=current_value,
                    typical_x=options.typical_x,
                    relative_points=options.hessian_relative_points,
                    use_relative_step_size=options.use_relative_step_size,
                    evaluation_batch_size=options.evaluation_batch_size,
                    two_probe_mixed=options.two_probe_mixed_derivatives,
                    with_gradient=True,
                    retain_record=options.retain_derivative_records,
                )
                assert shared_gradient is not None
                # One sweep supplies both derivatives, so both fields hold its one record.
                gradient, gradient_record = shared_gradient, hessian_record
                hessian_evaluations += 1
            else:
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
            if hessian is None and options.hessian_from_gradient:
                assert gradient_function is not None
                hessian, gradient_calls = _gradient_difference_hessian(
                    evaluator.scalar,
                    current,
                    gradient,
                    gradient_function,
                    options.gradient_step,
                    options.typical_x,
                    problem.bounds,
                    use_relative_step_size=options.use_relative_step_size,
                )
                gradient_evaluations += gradient_calls
                hessian_evaluations += 1
            if hessian is None and hessian_function is None:
                _, hessian, hessian_record = _objective_hessian(
                    evaluator.scalar,
                    evaluator.values,
                    current,
                    options.hessian_step,
                    problem.bounds,
                    value_at_point=current_value,
                    typical_x=options.typical_x,
                    relative_points=options.hessian_relative_points,
                    use_relative_step_size=options.use_relative_step_size,
                    evaluation_batch_size=options.evaluation_batch_size,
                    two_probe_mixed=options.two_probe_mixed_derivatives,
                    with_gradient=False,
                    retain_record=options.retain_derivative_records,
                )
                hessian_evaluations += 1
            if hessian is None:
                assert hessian_function is not None
                hessian = as_float_array(
                    hessian_function(evaluator.scalar, current.copy()), name="hessian_function"
                )
                hessian_evaluations += 1
            if hessian.shape != (current.size, current.size) or not np.all(np.isfinite(hessian)):
                raise ValueError("hessian_function must return a finite square variable matrix.")
            # A Hessian is symmetric: accept rounding-level asymmetry and use the symmetric part.
            # Halving before the addition keeps every finite entry finite.
            with np.errstate(over="ignore", invalid="ignore"):
                asymmetry = float(np.max(np.abs(hessian - hessian.T)))
            if not asymmetry <= 1e-8 * float(np.max(np.abs(hessian))):
                raise ValueError("hessian_function must return a symmetric matrix.")
            hessian = 0.5 * hessian + 0.5 * hessian.T
            # Solve the shifted Newton system on the free coordinates; active coordinates stay.
            free = ~blocked & (problem.bounds.lower < problem.bounds.upper)
            factor, hessian_shift = _cholesky_with_added_identity(hessian[np.ix_(free, free)])
            direction = np.zeros_like(gradient)
            direction[free] = -solve_triangular(
                factor.T, solve_triangular(factor, gradient[free], lower=True), lower=False
            )
            # Keep the search ray inside the box before selecting a step length.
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
                NewtonIteration(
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
                    hessian=hessian if options.retain_derivatives else np.empty((0, 0)),
                    hessian_shift=hessian_shift,
                    hessian_record=hessian_record,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            if step_size > 0.0:
                previous_trial = (step_size, slope)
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
            hessian=hessian_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )
