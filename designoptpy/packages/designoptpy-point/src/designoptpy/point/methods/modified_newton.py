# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with modified Newton directions.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It computes a gradient and Hessian at each starting point, then solves a
shifted Newton system on the free coordinates. Bounds can be infinite.

At x_k the solver computes g_k and the Hessian B_k of the ObjectiveEvaluator scalar. The free set
F holds the coordinates that are not blocked (at a bound with the negative gradient pointing
out) and not fixed. The solver solves (B_FF + tau*I) d_F = -g_F and sets d = 0 on the other
coordinates.

The shift tau is the smallest tried multiple of the identity that makes the matrix positive
definite (Nocedal and Wright, Numerical Optimization, Algorithm 3.3, with beta = 1e-3). tau = 0
when the smallest diagonal entry is positive, otherwise beta - min(diag(B_FF)). After a failed
Cholesky factorization tau = max(2*tau, beta). The shifted system is positive definite, so d is
a descent direction that keeps the curvature of B. A large shift approaches a scaled gradient
step, so a separate gradient fallback is not needed. Each shift costs one more Cholesky
factorization and no callback row.

The reduced system minimizes the quadratic model with the active coordinates fixed. This is the
projected-Newton step of Bertsekas, so the unit step stays meaningful at active bounds.

Bound-aware finite differences are the defaults. Analytic gradient and Hessian callbacks can
replace them. When gradient_step equals hessian_step, no callback is supplied, the
first-derivative stencil is the default three-point one, and gradient_relative_points equals
hessian_relative_points (both None, or the same general offsets), the gradient comes from the
probes of the Hessian stencil and costs no extra row. The Hessian stencil gives the three-point
gradient, so the two-point stencil keeps its own gradient sweep. With general offsets the
gradient is the ``gradient_values`` of :func:`designoptpy.core.numdiff.hessian`.

The solver projects the direction at active bounds, optionally normalizes it, and applies bounded
golden-section search. After every gradient evaluation, before the Hessian and the line search,
the solver reports CONVERGED when the projected gradient norm is at most
gradient_tolerance * max(1, ||pg_0||_inf).

The default stopping test measures absolute objective change. It measures progress, not
stationarity. When it fires, the next pass decides the status by the stationarity test:
CONVERGED, otherwise STALLED, which is not a success. A stationary pass computes no Hessian
unless the shared stencil supplies the gradient.

A rejected line search keeps the current design and reports NO_FEASIBLE_STEP. An accepted step
that cannot change the stored coordinates reports NO_REPRESENTABLE_PROGRESS. A budget denial
reports MAX_EVALUATIONS at the last accepted design. Each retained NewtonIteration stores the
starting Hessian and gradient, accepted point, and the Hessian shift.

Positive definite means positive curvature in every nonzero direction.
Cholesky factorization tests this by forming a triangular factor and its transpose.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
class NewtonIteration(GradientIteration):
    """Gradient iteration carrying a Hessian matrix and its identity shift.

    The record describes one transition and the Hessian at its starting point. The direction
    solves the free-coordinate system with ``hessian + hessian_shift * I``. The inherited
    ``descent_fallback`` records the shared check after bound projection; the shifted system is
    positive definite, so its direction fails that check only through rounding.

    Attributes
    ----------
    hessian : FloatArray
        Hessian of the evaluator scalar at ``starting_point``, shape (n_variables, n_variables),
        before the shift.
    hessian_shift : float
        Nonnegative multiple of the identity added to the free-coordinate Hessian block
        Zero when that block is positive definite.
    hessian_record : DerivativeResult | None
        Finite-difference record of ``hessian``, kept only with
        ``LocalOptions.retain_derivative_records=True``; None (default) otherwise, and for a
        ``hessian_function`` or ``hessian_from_gradient`` Hessian. Its ``values[0, 0]`` equals
        ``hessian`` and its ``gradient_values[0, 0]`` holds the gradient of the same stencil.
        When the Hessian sweep also supplies the gradient, ``gradient_record`` is this object.
    """

    hessian: FloatArray
    hessian_shift: float = 0.0
    hessian_record: DerivativeResult | None = None


HessianFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]


def _cholesky_with_added_identity(matrix: FloatArray) -> tuple[FloatArray, float]:
    """Factor ``matrix + shift * I`` with the smallest tried shift.

    The function returns the lower Cholesky factor L, with ``L @ L.T = matrix + shift * I``, and
    the shift. It implements Nocedal and Wright, Algorithm 3.3 (Cholesky with added multiple of
    the identity) with ``beta = 1e-3``. It starts at zero when the smallest diagonal entry is
    positive, otherwise at ``beta - min(diag(matrix))``. After a failed factorization it uses
    ``max(2 * shift, beta)``.

    A symmetric matrix is positive definite exactly when its Cholesky factorization succeeds.
    Adding ``tau * I`` raises every eigenvalue by tau, so some finite tau always succeeds.
    Starting at zero keeps a positive definite matrix unchanged. Starting at
    ``beta - min(diag)`` for a nonpositive diagonal entry skips shifts that cannot succeed,
    because a positive definite matrix has a positive diagonal. Doubling needs a number of
    attempts that grows only with the logarithm of the needed shift. The factorization reads
    the lower triangle, so supply a symmetric matrix.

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


def _same_derivative_steps(options: LocalOptions, size: int) -> bool:
    """Return True when the gradient and Hessian stencils use the same steps.

    The gradient of a Hessian stencil equals the gradient stencil only for equal relative steps
    and equal typical magnitudes. ``typical_x`` is one shared option, so the steps decide.
    ``gradient_step`` always holds a concrete number, so the comparison needs no default rule.
    When the steps differ, each iteration evaluates one separate gradient stencil. The derivative
    values do not depend on this choice; only the callback row count does.

    Parameters
    ----------
    options : LocalOptions
        Solver controls.
    size : int
        Number of design variables.

    Returns
    -------
    bool
        True when ``gradient_step`` and ``hessian_step`` give equal values per coordinate.
    """
    gradient_steps = expand_row(options.gradient_step, size, name="gradient_step")
    hessian_steps = expand_row(options.hessian_step, size, name="hessian_step")
    return bool(np.array_equal(gradient_steps, hessian_steps))


@account_evaluations
def modified_newton(
    problem: OptimizationProblem,
    *,
    options: LocalOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: HessianFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using shifted Newton directions on the free coordinates.

    The function uses one initial continuous design; bounds can be finite or outward infinite.
    After each
    gradient evaluation the solver tests stationarity first: CONVERGED when the projected
    gradient norm is at most ``options.gradient_tolerance * max(1, ||pg_0||_inf)``. Otherwise it
    computes the Hessian, adds the smallest tried multiple of the identity that makes the
    free-coordinate block positive definite, and solves for the direction on the free
    coordinates. Bound projection and the line search limit the accepted movement. When the stop
    rule fires, the next pass decides the status by the stationarity test: CONVERGED, otherwise
    STALLED. A rejected line search keeps the current design and gives NO_FEASIBLE_STEP. A
    budget denial gives MAX_EVALUATIONS at the last accepted design.

    Stationarity of the local quadratic model means its gradient is zero. A Hessian with
    positive curvature in every direction gives a model minimum. An indefinite or singular
    Hessian gives no model minimum; the identity shift restores positive curvature while it keeps
    the curvature information of the Hessian (modified Newton). The projected gradient, with
    blocked components zero, measures the first-order descent that the bounds still permit; its
    infinity norm is zero at a first-order stationary point.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, stop-rule, stationarity, finite-difference (``gradient_step``,
        ``hessian_step``, ``typical_x``), and iteration controls; :class:`LocalOptions`
        defaults are used when omitted.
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
        The callback must differentiate the complete evaluator scalar, including configured
        scalarization and constraint terms. It returns one finite real component
        per design variable; the result is flattened to shape ``(n_variables,)``.
        If omitted, the solver uses bound-aware finite differences.
    hessian_function : HessianFunction | None
        Optional ``(scalar, copied_point) -> Hessian`` callback for the same
        complete evaluator scalar. The callback returns a finite real symmetric matrix with shape
        ``(n_variables, n_variables)``. The solver accepts an asymmetry
        ``max|H - H.T|`` up to ``1e-8 * max|H|``, the rounding of mixed second derivatives
        evaluated in floating point, and uses the symmetric part ``0.5 * H + 0.5 * H.T``, the
        nearest symmetric matrix. A larger asymmetry shows a matrix that is not a Hessian. If
        omitted, the solver uses bound-aware finite differences.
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
        Newton-step and Hessian-shift history. ``counts.gradient`` includes the
        stationarity gradient of the pass after the stop rule fires; ``counts.hessian`` counts
        the computed Hessians. ``success`` is true only for CONVERGED at a feasible design.
        When the budget denies the initial evaluation, the result holds the initial design with
        a NaN objective and MAX_EVALUATIONS.

    Raises
    ------
    ValueError
        The Hessian callback returns a matrix with another shape, a value that is not finite, or
        an asymmetry above ``1e-8 * max|H|``, or no finite identity shift makes the
        free-coordinate block positive definite, or ``options.hessian_from_gradient`` is set
        without ``gradient_function`` or together with ``hessian_function``.
    """

    options = LocalOptions() if options is None else options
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
