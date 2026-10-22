"""Solve smooth constrained problems through bounded sequential linear programming (SLP) steps.

Accept one continuous initial design, finite bounds, configured constraints, and optional
derivative/solver callbacks. Return accepted designs, evaluator objectives, actual residuals,
counts, and sequential-model history. Solve a move-limited linear program (LP) and check its
candidate against the original constraints. If the solve or feasibility check fails, shrink the move
allowance and retry. The default LP solver is SciPy HiGHS; a caller-supplied linear_solver can
replace it. An optional golden-section search shortens the feasible proposal. Use the searched
endpoint only when its original constraints are feasible; otherwise retain the full feasible
proposal.

Linearize the objective and constraints at the current point in displacement coordinates. Move
limits control the region where these first-order models are used. Relative allowances use
max(abs(current_coordinate), 1); absolute allowances use direct coordinate units. Finite differences
stay within design bounds; analytic callbacks can replace them. Inequalities use c(x) <= 0, and
equalities use zero residuals. Objective stagnation triggers final feasibility and, by default, a
linearized-cone stationarity check. The cone contains directions satisfying active linearized
inequalities and equalities. Stationarity excludes significant first-order objective decrease along
those directions. The result remains a local calculation dependent on model smoothness and
derivative accuracy.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designopt.point import sequential_linear_programming, SlpOptions
>>> result = sequential_linear_programming(problem, options=SlpOptions(max_iterations=20))
>>> bool(result.objective_value < 1.0)
True
>>> bool(result.final_constraints.feasible(1e-4)[0])
True
>>> first_step_residuals = result.history[0].constraints

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    DerivativePolicy,
    is_negligible_step,
)
from designopt.point.line_search import GoldenSectionOptions, golden_section_search
from designopt.point.methods._gradient import (
    GradientFunction,
    LineSearch,
    _gradient,
    _single_initial_point,
    _validated_line_search,
)
from designopt.point.methods.constrained import (
    ConstraintConvergence,
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _required_constraints,
)
from designopt.point.methods.linear_program import LPBackendOptions, solve_linear_program
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
)
from designopt.point.program_models import LinearProgram
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SlpOptions(ImmutableArrayRecord):
    """Configure sequential linear programming (SLP) models, retries, and final verification.

    Default to 100 iterations, objective tolerance=1e-6, and move_limit=0.5. Use
    move_limit_update=0.9, minimum_move_limit=0.05, and at most ten subproblem attempts per
    iteration. Enable line_search by default and leave normalize_direction false. Use
    LPBackendOptions for the HiGHS linear programming (LP) solver. StationarityOptions enables final
    linearized feasible-descent verification by default. Move limits keep first-order approximations
    local; reducing them cannot guarantee a feasible nonlinear step.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Relative steps for numerical gradients, Jacobians, and Hessians inside bounds.
        Use supplied analytic providers during final verification too.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Enable verification by default.
    history_stride : int
        Retain the first and latest completed iterations, and every history_stride iterations.
        A positive integer.
    history_limit : int | None
        Positive optional limit on retained records. Keep the latest selected records.
        Retention does not change counts or completed iterations.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance.
    move_limit : float
        Initial per-variable move allowance. Relative mode scales it by
        max(abs(current_coordinate), 1); absolute mode uses it directly.
        Both modes clip the resulting local bounds to the problem box.
    move_limit_update : float
        Factor applied after failed feasibility attempts and after each completed iteration.
        In the interval (0, 1].
    minimum_move_limit : float
        Positive floor on the move parameter during retries and later iterations.
    max_feasibility_retries : int
        Maximum subproblem attempts, including the first attempt,
        before returning NO_FEASIBLE_STEP for the iteration. A positive integer.
    line_search : bool
        Whether a golden-section line search is performed along each accepted
        step direction.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    line_search_options : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    linear_program_options : LPBackendOptions
        Controls for the HiGHS LP adapter used on each linearized subproblem;
        method, iteration limit and validated solver settings are forwarded.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. Return true to request termination.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    history_stride: int = 1
    history_limit: int | None = None
    max_iterations: int = 100
    tolerance: float = 1e-6
    move_limit: float = 0.5
    move_limit_update: float = 0.9
    minimum_move_limit: float = 0.05
    max_feasibility_retries: int = 10
    line_search: bool = True
    normalize_direction: bool = False
    line_search_options: GoldenSectionOptions = field(default_factory=GoldenSectionOptions)
    linear_program_options: LPBackendOptions = field(default_factory=LPBackendOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate local move limits, retry budgets, and the supplied solver policies.

        Require positive move allowances, a valid shrink factor, and the documented policy types.
        Move limits keep the linear model local.
        Retries reduce its range after a failed nonlinear check.

        Raises
        ------
        TypeError
            If counts, policy objects, Boolean switches, or stop_callback have invalid types.
        ValueError
            If counts, tolerances, or move controls violate their declared limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_feasibility_retries, "max_feasibility_retries", minimum=1)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.move_limit <= 0.0 or not np.isfinite(self.move_limit):
            raise ValueError("move_limit must be finite and positive.")
        if not 0.0 < self.move_limit_update <= 1.0:
            raise ValueError("move_limit_update must lie in (0, 1].")
        if self.minimum_move_limit <= 0.0 or not np.isfinite(self.minimum_move_limit):
            raise ValueError("minimum_move_limit must be finite and positive.")
        if self.minimum_move_limit > self.move_limit:
            raise ValueError("minimum_move_limit must not exceed move_limit.")
        if not isinstance(self.line_search, bool) or not isinstance(self.normalize_direction, bool):
            raise TypeError("line_search and normalize_direction must be booleans.")
        if not isinstance(self.line_search_options, GoldenSectionOptions):
            raise TypeError("line_search_options must be GoldenSectionOptions.")
        if not isinstance(self.linear_program_options, LPBackendOptions):
            raise TypeError("linear_program_options must be LPBackendOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


LinearSubproblemSolver = Callable[[LinearProgram], OptimizationResult]


MoveLimitFunction = Callable[[FloatArray, "FloatArray | float", FloatArray, FloatArray], Bounds]


@account_evaluations
def sequential_linear_programming(
    problem: OptimizationProblem,
    *,
    options: SlpOptions | None = None,
    relative_move_limit: bool = True,
    move_limit_function: MoveLimitFunction | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    linear_solver: LinearSubproblemSolver | None = None,
    line_search_function: LineSearch | None = None,
    convergence_function: ConstraintConvergence | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a constrained objective through feasible sequential linear programming (SLP) proposals.

    Use one continuous initial point and finite bounds. Construct a move-limited linear program from
    current objective and residual derivatives. Retry with smaller moves until the original
    constraints accept a proposal. If optional line-search motion is infeasible, retain the full
    feasible proposal. Return accepted endpoints, residuals, counts, and sequential-model history.
    Objective-change convergence is qualified by final feasibility and default first-order
    verification.

    Linearization uses the current value and first derivatives to approximate nearby objective and
    residual changes. Move bounds limit the range where that approximation is used. Stationarity
    verification checks for remaining feasible first-order descent.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : SlpOptions | None
        Move bounds, feasibility retries, line search, subproblem budgets,
        convergence, and outer iterations. If omitted, use :class:`SlpOptions` defaults.
    relative_move_limit : bool
        Scale the move allowance by ``max(abs(x), 1)`` instead of using an
        absolute allowance at every coordinate. Ignored when
        ``move_limit_function`` is supplied.
    move_limit_function : MoveLimitFunction | None
        Custom callback ``(point, move_limit, lower, upper) -> Bounds``. The solver passes
        ``point``, ``lower``, and ``upper`` as float vectors and ``move_limit`` as the current
        allowance.
        If omitted, select :func:`relative_move_limits` or :func:`absolute_move_limits`
        with relative_move_limit.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for the
        supplied scalar objective. Return one finite real component per variable;
        the result is flattened to shape ``(n_variables,)``.
        If omitted, use bound-aware finite differences under derivative_policy.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback.
        Return finite real Jacobian matrices with one residual per row and
        one variable per column. An absent family has shape ``(0, n_variables)``.
        If omitted, use bound-aware finite differences under derivative_policy.
    linear_solver : LinearSubproblemSolver | None
        Optional ``(linear_program) -> OptimizationResult`` callback for each
        bounded linearized subproblem. The program uses displacement coordinates.
        A successful result's point is the displacement, not the absolute design.
        If omitted, use the package linear-program solver.
    line_search_function : LineSearch | None
        Optional ``(merit_scalar, point, direction, maximum_step)`` callback.
        Return LineSearchResult. Treat design vectors as read-only.
        Return a finite step_size within ``[0, maximum_step]``.
        The selected multiplier is used even if the search reports nonconvergence.
    convergence_function : ConstraintConvergence | None
        Optional ``(previous, next, constraints, iteration, tolerance) -> bool``
        callback. previous and next are consecutive scalar objective values;
        constraints contains the next design's actual residuals in one row.
        Iteration starts at one. A true decision triggers final verification.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and sequential linearization history.
    """

    options = SlpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = _objective_evaluator(problem)
    current = _single_initial_point(problem)
    initial_objective_value = evaluator.scalar(current)
    current_objective_value = initial_objective_value
    current_constraints = constraints(current)
    move_limit = options.move_limit
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        evaluator.gradient_evaluations += 1
        objective_gradient = _gradient(
            evaluator.scalar,
            current,
            options.derivative_policy.gradient_relative_step,
            gradient_function,
            problem.bounds,
            value_at_point=current_objective_value,
        )
        inequality_jacobian, equality_jacobian = _jacobians(
            problem, current, jacobian_function, options.derivative_policy
        )
        feasible_step: FloatArray | None = None
        next_constraints: ConstraintValues | None = None
        trial_move = move_limit
        for _ in range(options.max_feasibility_retries):
            if move_limit_function is not None:
                move_bounds = move_limit_function(
                    current, trial_move, problem.bounds.lower, problem.bounds.upper
                )
            else:
                move_bounds = (
                    relative_move_limits(
                        current, trial_move, problem.bounds.lower, problem.bounds.upper
                    )
                    if relative_move_limit
                    else absolute_move_limits(
                        current, trial_move, problem.bounds.lower, problem.bounds.upper
                    )
                )
            delta_bounds = Bounds(move_bounds.lower - current, move_bounds.upper - current)
            lp = LinearProgram(
                linear=objective_gradient,
                constant=current_objective_value,
                bounds=delta_bounds,
                inequality_matrix=inequality_jacobian,
                inequality_rhs=-current_constraints.inequality.reshape(-1),
                equality_matrix=equality_jacobian,
                equality_rhs=-current_constraints.equality.reshape(-1),
            )
            evaluator.subproblem_evaluations += 1
            lp_result = (
                solve_linear_program(lp, options=options.linear_program_options)
                if linear_solver is None
                else linear_solver(lp)
            )
            if lp_result.success:
                candidate = problem.bounds.clip(current + lp_result.point)[0]
                candidate_constraints = constraints(candidate)
                if bool(candidate_constraints.feasible()[0]):
                    feasible_step = candidate - current
                    next_constraints = candidate_constraints
                    break
            trial_move = max(options.minimum_move_limit, trial_move * options.move_limit_update)
        if feasible_step is None or next_constraints is None:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "No feasible linearized step was found within the retry budget."
            break
        candidate = current + feasible_step
        if options.line_search:
            negligible, norm, _ = is_negligible_step(
                feasible_step, np.concatenate((current, candidate))
            )
            if not negligible:
                direction = feasible_step / norm if options.normalize_direction else feasible_step
                maximum = norm if options.normalize_direction else 1.0
                search = (
                    golden_section_search(
                        evaluator.scalar,
                        current,
                        direction,
                        maximum,
                        options=options.line_search_options,
                    )
                    if line_search_function is None
                    else line_search_function(evaluator.scalar, current, direction, maximum)
                )
                search = _validated_line_search(search, maximum)
                line_candidate = problem.bounds.clip(current + search.step_size * direction)[0]
                line_constraints = constraints(line_candidate)
                if bool(line_constraints.feasible()[0]):
                    candidate = line_candidate
                    next_constraints = line_constraints
        next_objective_value = evaluator.scalar(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                constraints=next_constraints,
            )
        )
        converged = _constrained_has_converged(
            current_objective_value,
            next_objective_value,
            next_constraints,
            iteration,
            options.tolerance,
            convergence_function,
            require_feasible=False,
        )
        current, current_objective_value, current_constraints = (
            candidate,
            next_objective_value,
            next_constraints,
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        move_limit = max(options.minimum_move_limit, move_limit * options.move_limit_update)
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "Objective change is within tolerance."
            break
    return _constrained_result(
        problem,
        current,
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        evaluator,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
    )


def absolute_move_limits(
    point: ArrayLike, move_limit: FloatArray | float, lower: ArrayLike, upper: ArrayLike
) -> Bounds:
    """Return direct coordinate move bounds intersected with the global design box.

    Subtract move_limit from point for lower bounds and add it for upper bounds.
    Accept a broadcast scalar or per-coordinate allowance in design units.
    Return Bounds after intersection with lower and upper.
    These limits do not multiply the allowance by the global bound width.

    Parameters
    ----------
    point : array_like
        Current design, shape (n_variables,), the center of the move bounds.
    move_limit : FloatArray | float
        Nonnegative direct coordinate allowance in design units, scalar or one value per
        variable. A negative allowance crosses the bounds and raises ValueError.
    lower : array_like
        Per-variable lower bounds.
    upper : array_like
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper bounds after applying the requested move limits.
    """

    current_point = as_float_array(point, name="point").reshape(-1)
    move_limit = as_float_array(move_limit, name="move_limit")
    global_lower = as_float_array(lower, name="lower").reshape(-1)
    global_upper = as_float_array(upper, name="upper").reshape(-1)
    return Bounds(
        np.maximum(current_point - move_limit, global_lower),
        np.minimum(current_point + move_limit, global_upper),
    )


def relative_move_limits(
    point: ArrayLike, move_limit: FloatArray | float, lower: ArrayLike, upper: ArrayLike
) -> Bounds:
    """Return relative coordinate move bounds intersected with the global design box.

    Multiply move_limit by max(abs(point), 1) before applying absolute_move_limits.
    The unit floor permits motion from zero or small coordinates.
    Return the intersected Bounds; allowances depend on current coordinate
    magnitudes rather than global bound widths.

    Parameters
    ----------
    point : array_like
        Current design, shape (n_variables,), the center of the move bounds.
    move_limit : FloatArray | float
        Nonnegative relative coordinate allowance, scalar or one value per variable. The
        allowance in design units is ``move_limit * max(abs(point), 1)``.
    lower : array_like
        Per-variable lower bounds.
    upper : array_like
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper bounds after applying the requested move limits.
    """

    current_point = as_float_array(point, name="point").reshape(-1)
    move_limit = as_float_array(move_limit, name="move_limit")
    absolute_allowance = move_limit * np.maximum(np.abs(current_point), 1.0)
    return absolute_move_limits(current_point, absolute_allowance, lower, upper)
