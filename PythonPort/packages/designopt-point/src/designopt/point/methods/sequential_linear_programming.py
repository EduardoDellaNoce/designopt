"""Sequential linear programming with move limits and feasibility retries.

Linearize objective and constraints at the current design and solve an LP
in the displacement variable. Move limits bound that displacement. If solving
or checking the candidate fails, shrink the move allowance and retry. An
optional line search further shortens an accepted feasible step, and its
candidate is checked against the nonlinear constraints again.

The default subproblem solver is the SciPy HiGHS adapter, not the native tableau
simplex; an injected linear_solver can replace it. Finite differences are the
default derivatives. Constraint inequalities use c(x) <= 0. The history stores
accepted endpoints with their scalar objectives and actual nonlinear residuals.
Shared finalization checks feasibility and first-order stationarity before
reporting convergence after objective stagnation.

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

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.numdiff import DerivativePolicy
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    is_negligible_step,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.line_search import GoldenSectionOptions, golden_section_search
from designopt.point.methods._constrained import (
    ConstraintConvergence,
    ConstraintLineSearch,
    GradientFunction,
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_gradient,
    _required_constraints,
    _single_initial,
)
from designopt.point.methods._gradient import _validated_line_search
from designopt.point.methods.linear_program import LPBackendOptions, solve_linear_program
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    OptimizationProblem,
    _as_real_array,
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
    """Sequential linear programming controls.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Bound-aware numerical gradient, Jacobian and Hessian relative steps.
        Supplied analytic providers remain in use during final verification.
    stationarity : StationarityOptions
        Final verification, active-set and descent-LP settings; verification
        remains enabled by default.
    history_stride : int
        Retain first, latest, and each stride-th completed iteration.
    history_limit : int | None
        Optional positive cap retaining the latest selected records; counts
        and completed iterations remain independent of trace retention.
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    move_limit : float
        Initial per-variable move allowance. Relative mode scales it by
        max(abs(current_coordinate), 1); absolute mode uses it directly.
        Both modes clip the resulting local bounds to the problem box.
    move_limit_update : float
        Factor applied to shrink the move limit after a rejected step.
    minimum_move_limit : float
        Smallest move limit allowed before the search is considered stalled.
    max_feasibility_retries : int
        Number of times the move limit is shrunk to recover feasibility of
        the linearized subproblem before giving up on an iteration.
    line_search : bool
        Whether a golden-section line search is performed along each accepted
        step direction.
    normalize_direction : bool
        Whether the search direction is rescaled to unit norm before the line search.
    line_search_options : GoldenSectionOptions
        Controls for the golden-section line search along the descent direction.
    linear_program_options : LPBackendOptions
        Controls for the HiGHS LP adapter used on each linearized subproblem;
        method, iteration limit and validated backend settings are forwarded.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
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
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.max_feasibility_retries, "max_feasibility_retries", 1)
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


MoveLimitFunction = Callable[[object, "FloatArray | float", object, object], Bounds]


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
    line_search_function: ConstraintLineSearch | None = None,
    convergence_function: ConstraintConvergence | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a nonlinear constrained problem through feasible linearized steps.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : SlpOptions | None
        Move-limit, feasibility-retry, line-search, linear-subproblem,
        convergence, and iteration controls; :class:`SlpOptions` defaults are
        used when omitted.
    relative_move_limit : bool
        Scale the move allowance by ``max(abs(x), 1)`` instead of using an
        absolute allowance at every coordinate. Ignored when
        ``move_limit_function`` is supplied.
    move_limit_function : MoveLimitFunction | None
        Optional callback ``(point, move_limit, lower, upper) -> Bounds``
        implementing a custom move-limit strategy. When
        omitted, ``relative_move_limit`` selects between the built-in
        :func:`relative_move_limits` and :func:`absolute_move_limits`.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    jacobian_function : JacobianFunction | None
        Optional analytic constraint-Jacobian callback.
    linear_solver : LinearSubproblemSolver | None
        Callback solving each bounded linearized objective/constraint subproblem;
        the package linear-program solver is used when omitted.
    line_search_function : ConstraintLineSearch | None
        Callback used to select a step along each search direction.
    convergence_function : ConstraintConvergence | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and sequential linearization history.

    """

    options = SlpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = ObjectiveEvaluator(problem)
    current = _single_initial(problem)
    initial_objective_value = evaluator.scalar(current)
    current_objective_value = initial_objective_value
    current_constraints = constraints.evaluate(current)
    move_limit = options.move_limit
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        evaluator.gradient_evaluations += 1
        objective_gradient = _objective_gradient(
            evaluator.scalar, current, gradient_function, problem.bounds, options.derivative_policy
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
                candidate_constraints = constraints.evaluate(candidate)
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
                line_constraints = constraints.evaluate(line_candidate)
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
            constraint_tolerance=constraints.tolerance,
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
    point: object, move_limit: FloatArray | float, lower: object, upper: object
) -> Bounds:
    """Return absolute move limits clipped to global bounds.

    Parameters
    ----------
    point : object
        Design point to evaluate.
    move_limit : FloatArray | float
        Absolute or relative per-variable move allowance.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper bounds after applying the requested move limits.

    """

    current_point = _as_real_array(point, name="point").reshape(-1)
    move_limit = _as_real_array(move_limit, name="move_limit")
    global_lower = _as_real_array(lower, name="lower").reshape(-1)
    global_upper = _as_real_array(upper, name="upper").reshape(-1)
    return Bounds(
        np.maximum(current_point - move_limit, global_lower),
        np.minimum(current_point + move_limit, global_upper),
    )


def relative_move_limits(
    point: object, move_limit: FloatArray | float, lower: object, upper: object
) -> Bounds:
    """Return relative move limits clipped and correctly ordered.

    Parameters
    ----------
    point : object
        Design point to evaluate.
    move_limit : FloatArray | float
        Absolute or relative per-variable move allowance.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper bounds after applying the requested move limits.

    """

    current_point = _as_real_array(point, name="point").reshape(-1)
    move_limit = _as_real_array(move_limit, name="move_limit")
    absolute_allowance = move_limit * np.maximum(np.abs(current_point), 1.0)
    return absolute_move_limits(current_point, absolute_allowance, lower, upper)
