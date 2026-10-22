"""Evaluate derivatives and qualify results for constrained local solvers.

Use one bounded design point, its objective, and its inequality and equality residuals. Return
validated derivatives, stopping decisions, and final result records. Configured analytic callbacks
replace the corresponding numerical derivatives.

The constraint residuals come from every source of the problem: linear rows and nonlinear
callbacks, through ``OptimizationProblem.evaluate_constraints``. The objective gradient uses the
shared ``(scalar, point)`` callback contract and the line search uses the shared ``LineSearch``
contract of the unconstrained methods.

Final verification solves a linear program (LP) over locally feasible directions. The feasible cone
contains directions satisfying active linearized inequalities and equalities. A sufficiently
negative directional objective reveals descent and rejects a stagnation-based convergence claim.
This first-order check depends on derivative accuracy and local constraint linearization.

``StationarityOptions`` is the public record that configures this final check. The SLP, SQP, MMA,
and penalty methods also share the underscore-named helpers of this module.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import linprog

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.point.differentiation import (
    DerivativePolicy,
    finite_difference_jacobian,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._gradient import GradientFunction, _gradient, _single_initial_point
from designopt.point.methods.linear_program import LPBackendOptions
from designopt.point.problem import ConstraintValues, OptimizationProblem, _as_real_scalar
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationCounts,
    OptimizationStatus,
)

JacobianFunction = Callable[[OptimizationProblem, FloatArray], tuple[FloatArray, FloatArray]]


ConstraintConvergence = Callable[[float, float, ConstraintValues, int, float], bool]


ConstraintEvaluator = Callable[[object], ConstraintValues]
"""Function ``(points) -> ConstraintValues`` that evaluates every constraint source of a problem.
"""


@dataclass(frozen=True, slots=True, eq=False)
class StationarityOptions(ImmutableArrayRecord):
    """Configure final first-order verification for constrained local methods.

    By default, verify=True checks a claimed converged result for feasible descent. Use radius=1 to
    bound each trial direction coordinate in the verification linear program (LP). The
    active-inequality and acceptance tolerances have separate scales. Use an LPBackendOptions object
    to configure the SciPy HiGHS linear programming solver. The test uses linearized constraints, so
    its reliability depends on derivative accuracy and constraint regularity. Here, regularity
    requires the local constraint derivatives to represent feasible directions accurately.

    Parameters
    ----------
    verify : bool
        Verify convergence against the linearized feasible cone by default.
    tolerance, active_set_tolerance : float | None
        Nonnegative acceptance and active-inequality thresholds. Omission uses
        ``max(sqrt(constraint_tolerance), 1e-6)`` and ``max(constraint_tolerance, 1e-8)``,
        respectively.
    radius : float
        Positive maximum per-coordinate displacement in the verification LP.
    linear_program_options : LPBackendOptions
        HiGHS method and solver settings, preserving the HiGHS iteration
        limit when no verification cap is supplied.
    """

    verify: bool = True
    tolerance: float | None = None
    active_set_tolerance: float | None = None
    radius: float = 1.0
    linear_program_options: LPBackendOptions = field(
        default_factory=lambda: LPBackendOptions(max_iterations=None)
    )

    def __post_init__(self) -> None:
        """Validate final first-order descent controls before a verification solve.

        Require a boolean verify flag, finite nonnegative supplied tolerances, positive radius, and
        LPBackendOptions. Normalize numeric fields and freeze array-record state after validation.
        """
        if not isinstance(self.verify, bool):
            raise TypeError("verify must be boolean")
        for name in ("tolerance", "active_set_tolerance", "radius"):
            value = getattr(self, name)
            if value is None:
                continue
            value = _as_real_scalar(value, name=name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        if not isinstance(self.linear_program_options, LPBackendOptions):
            raise TypeError("linear_program_options must be LPBackendOptions")
        ImmutableArrayRecord.__post_init__(self)


def _constraint_jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    policy: DerivativePolicy | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Estimate inequality and equality Jacobians at one bounded point in one stencil sweep.

    ``values`` holds the residuals at ``point``. The sweep reuses them as its base value.
    Each probe design evaluates the constraints once and stacks the inequality residuals above
    the equality residuals. The rows of the stacked Jacobian then split into the two families.
    Return matrices with one row per residual and one column per design variable.
    An absent family gives a zero-row matrix. Without residuals, no probe is evaluated.
    Bound-aware finite differences estimate first derivatives without querying
    outside the design box. The derivative policy sets the relative step.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design vector inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``.
    policy : DerivativePolicy | None
        Relative-step policy, or None for the defaults.

    Returns
    -------
    inequality : FloatArray
        Inequality Jacobian, shape (n_inequalities, n_variables).
    equality : FloatArray
        Equality Jacobian, shape (n_equalities, n_variables).
    """
    constraints = _required_constraints(problem)
    inequality_count = values.inequality.shape[1]
    if inequality_count + values.equality.shape[1] == 0:
        return np.empty((0, point.size)), np.empty((0, point.size))

    def stacked(residuals: ConstraintValues) -> FloatArray:
        """Return the inequality residuals followed by the equality residuals of one design."""
        return np.concatenate((residuals.inequality.reshape(-1), residuals.equality.reshape(-1)))

    jacobian = finite_difference_jacobian(
        lambda candidate_point: stacked(constraints(candidate_point)),
        point,
        bounds=problem.bounds,
        relative_step=(policy or DerivativePolicy()).jacobian_relative_step,
        value_at_point=stacked(values),
    )
    return jacobian[:inequality_count], jacobian[inequality_count:]


def _jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    jacobian_function: JacobianFunction | None,
    policy: DerivativePolicy | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return validated inequality and equality Jacobians for one design.

    Evaluate the residuals at point once. They set the expected row counts, and the numerical route
    reuses them as its stencil base value. Use a caller-supplied jacobian_function or bound-aware
    numerical constraint derivatives. Check matrix shapes against the current residual counts and
    require finite entries. Each row describes one residual's local change with the design
    coordinates.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design vector inside the bounds, shape (n_variables,).
    jacobian_function : JacobianFunction | None
        Analytic callback ``(problem, point) -> (inequality, equality)``, or None for finite
        differences.
    policy : DerivativePolicy | None
        Relative-step policy of the numerical route, or None for the defaults.

    Returns
    -------
    inequality : FloatArray
        Finite inequality Jacobian, shape (n_inequalities, n_variables).
    equality : FloatArray
        Finite equality Jacobian, shape (n_equalities, n_variables).

    Raises
    ------
    ValueError
        A matrix has another shape or holds NaN or infinity, or the problem has no constraints.
    """
    values = _required_constraints(problem)(point)
    matrices = (
        _constraint_jacobians(problem, point, values, policy)
        if jacobian_function is None
        else jacobian_function(problem, point.copy())
    )
    expected_inequality = (values.inequality.shape[1], point.size)
    expected_equality = (values.equality.shape[1], point.size)
    inequality = as_float_array(matrices[0], name="jacobian_function")
    equality = as_float_array(matrices[1], name="jacobian_function")
    if inequality.shape != expected_inequality or equality.shape != expected_equality:
        raise ValueError("jacobian_function returned matrices with incompatible shapes.")
    if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
        raise ValueError("jacobian_function returned non-finite values.")
    return inequality, equality


def _constrained_has_converged(
    previous_fun: float,
    next_objective_value: float,
    constraints: ConstraintValues,
    iteration: int,
    tolerance: float,
    convergence_function: ConstraintConvergence | None,
    *,
    require_feasible: bool,
) -> bool:
    """Compare successive objective values and optionally require constraint feasibility.

    If convergence_function is supplied, return its boolean decision without applying the default
    checks. Otherwise, require absolute objective change no larger than tolerance. If
    require_feasible is true, also use the constraint values' own feasibility tolerances. Objective
    stagnation alone does not rule out feasible first-order descent. Final result verification
    supplies that separate stationarity check.

    Parameters
    ----------
    previous_fun, next_objective_value : float
        Evaluator scalars before and after the iteration.
    constraints : ConstraintValues
        One-row residuals at the new design.
    iteration : int
        Completed iteration number, passed to a custom criterion.
    tolerance : float
        Nonnegative absolute objective-change tolerance.
    convergence_function : ConstraintConvergence | None
        Custom criterion ``(previous, next, constraints, iteration, tolerance) -> bool``, or
        None for the default rule.
    require_feasible : bool
        True also requires feasible residuals in the default rule.

    Returns
    -------
    bool
        True when the stopping rule fires. This is a stop signal, not a stationarity
        certificate.
    """
    if convergence_function is not None:
        return bool(
            convergence_function(
                previous_fun, next_objective_value, constraints, iteration, tolerance
            )
        )
    objective_converged = abs(next_objective_value - previous_fun) <= tolerance
    return objective_converged and (not require_feasible or bool(constraints.feasible()[0]))


def _required_constraints(problem: OptimizationProblem) -> ConstraintEvaluator:
    """Return the evaluator of every constraint source, or reject a problem without one.

    The constrained local methods need residuals from the linear rows and from the nonlinear
    callbacks together. ``OptimizationProblem.evaluate_constraints`` gives both, linear columns
    first, with the tolerance of each source.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with a linear or a nonlinear constraint source. A source can have zero columns.

    Returns
    -------
    ConstraintEvaluator
        ``problem.evaluate_constraints``.

    Raises
    ------
    ValueError
        The problem has neither a linear nor a nonlinear constraint source.
    """
    if not problem.has_constraints:
        raise ValueError("this optimizer requires constraints.")
    return problem.evaluate_constraints


def _objective_evaluator(problem: OptimizationProblem) -> ObjectiveEvaluator:
    """Return an evaluator that scores only the scalarized objective of problem.

    Remove the nonlinear and linear constraint sources before construction.
    Objective probes for gradients, Hessians, and line searches then call no constraint callback.
    The constrained local methods evaluate residuals explicitly where they use them.

    The default EvaluationOptions give every constraint term zero weight.
    Thus the evaluator scalar equals the scalarized objective with or without constraint sources.
    Removing the sources keeps every value and saves only the discarded constraint rows.

    Parameters
    ----------
    problem : OptimizationProblem
        Constrained problem.

    Returns
    -------
    ObjectiveEvaluator
        Evaluator with default options over a copy of ``problem`` without constraint sources.
    """
    return ObjectiveEvaluator(replace(problem, constraints=None, linear_constraints=None))


def _constrained_result(
    problem: OptimizationProblem,
    current: FloatArray,
    current_objective_value: float,
    initial_objective_value: float,
    current_constraints: ConstraintValues,
    history: list[ConstrainedIteration],
    status: OptimizationStatus,
    message: str,
    evaluator: ObjectiveEvaluator,
    *,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    derivative_policy: DerivativePolicy | None = None,
    stationarity: StationarityOptions | None = None,
) -> ConstrainedOptimizationResult:
    """Build the final constrained result and qualify a claimed convergence status.

    If stationarity verification is enabled and the final residuals are feasible, test a
    claimed CONVERGED status with one more objective gradient and constraint Jacobian. When a
    significant linearized feasible descent direction remains, replace CONVERGED with
    NO_FEASIBLE_STEP: the objective stagnated before first-order stationarity.
    This function does not change the status of an infeasible final design. It sets
    ``success`` False for that design, and the ``account_evaluations`` decorator later replaces
    a CONVERGED status with INFEASIBLE when its own final feasibility check fails.
    The finalizer separates a small objective change from feasibility and
    first-order optimality evidence.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds, constraints, and initial design the result reports.
    current : FloatArray
        Final design, shape ``(n_variables,)``.
    current_objective_value, initial_objective_value : float
        Evaluator scalars at the final and the initial design.
    current_constraints : ConstraintValues
        One-row residuals at ``current``, with their source tolerances.
    history : list[ConstrainedIteration]
        Retained iteration records.
    status : OptimizationStatus
        Status claimed by the calling solver.
    message : str
        Message for the claimed status.
    evaluator : ObjectiveEvaluator
        Evaluator whose derivative and subproblem counters the result reports. The
        stationarity check adds one gradient evaluation to it.
    gradient_function, jacobian_function : GradientFunction | None, JacobianFunction | None
        Optional analytic derivative callbacks for the stationarity check.
    derivative_policy : DerivativePolicy | None
        Finite-difference steps used when a callback is omitted.
    stationarity : StationarityOptions | None
        Verification switch and tolerances; None uses the :class:`StationarityOptions`
        defaults, which verify.

    Returns
    -------
    ConstrainedOptimizationResult
        Copied final and initial designs, retained history, final residuals, counters, the
        qualified status, and ``success`` True only for CONVERGED at feasible residuals.
    """
    stationarity = stationarity or StationarityOptions()
    feasible = bool(current_constraints.feasible()[0])
    if status is OptimizationStatus.CONVERGED and feasible and stationarity.verify:
        tolerance = problem.constraint_tolerance
        evaluator.gradient_evaluations += 1
        if not _is_stationary(
            problem,
            current,
            current_constraints,
            tolerance,
            evaluator.scalar,
            gradient_function=gradient_function,
            jacobian_function=jacobian_function,
            policy=derivative_policy,
            options=stationarity,
        ):
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Objective stagnated before first-order stationarity was established."
    return ConstrainedOptimizationResult(
        problem=problem,
        point=current.copy(),
        objective_value=current_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            gradient=evaluator.gradient_evaluations,
            hessian=evaluator.hessian_evaluations,
            subproblems=evaluator.subproblem_evaluations,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        final_constraints=current_constraints,
    )


def _is_stationary(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    tolerance: float,
    objective: Callable[[FloatArray], float],
    *,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    policy: DerivativePolicy | None = None,
    options: StationarityOptions | None = None,
) -> bool:
    """Check whether a bounded linearized constraint cone permits significant objective descent.

    Evaluate the objective gradient and constraint Jacobians with the configured providers or
    numerical policy. Include inequalities whose residuals lie within active_set_tolerance and all
    equality rows. Minimize the directional objective in a linear program over the design box and
    coordinate radius. Return true only when the solver succeeds and its minimum is at least the
    negative acceptance tolerance. First-order stationarity means no significant feasible descent in
    this local linear model. It does not establish a global minimum.

    The linear program minimizes ``gradient @ d`` subject to ``J_active @ d <= 0``,
    ``J_equality @ d == 0``, and ``max(lower - point, -radius) <= d <= min(upper - point,
    radius)``. The defaults are ``active_set_tolerance = max(tolerance, 1e-8)`` and an
    acceptance tolerance of ``max(sqrt(tolerance), 1e-6)``.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with at least one constraint source.
    point : FloatArray
        Design vector inside the bounds, shape (n_variables,).
    values : ConstraintValues
        One-row residuals at ``point``.
    tolerance : float
        Nonnegative constraint tolerance that sets the default thresholds.
    objective : Callable[[FloatArray], float]
        Scalar objective of one design vector.
    gradient_function : GradientFunction | None
        Analytic objective gradient, or None for bound-aware finite differences.
    jacobian_function : JacobianFunction | None
        Analytic constraint Jacobians, or None for finite differences.
    policy : DerivativePolicy | None
        Relative steps of the numerical derivatives, or None for the defaults.
    options : StationarityOptions | None
        Radius, thresholds, and linear-program settings, or None for the defaults.

    Returns
    -------
    bool
        True when the solver succeeds and the minimum directional derivative is at least
        ``-acceptance``: no significant first-order feasible descent remains. False when
        descent remains or the linear program fails.
    """
    options = options or StationarityOptions()
    gradient = _gradient(
        objective,
        point,
        (policy or DerivativePolicy()).gradient_relative_step,
        gradient_function,
        problem.bounds,
    )
    inequality, equality = _jacobians(problem, point, jacobian_function, policy)
    active_tolerance = (
        max(tolerance, 1e-8)
        if options.active_set_tolerance is None
        else options.active_set_tolerance
    )
    active = values.inequality.reshape(-1) >= -active_tolerance
    lower = np.maximum(problem.bounds.lower - point, -options.radius)
    upper = np.minimum(problem.bounds.upper - point, options.radius)
    result = linprog(
        gradient,
        A_ub=inequality[active] if np.any(active) else None,
        b_ub=np.zeros(np.count_nonzero(active)) if np.any(active) else None,
        A_eq=equality if equality.size else None,
        b_eq=np.zeros(equality.shape[0]) if equality.size else None,
        bounds=list(zip(lower, upper, strict=True)),
        method=options.linear_program_options.method,
        options=options.linear_program_options.as_scipy_options(),
    )
    acceptance = max(np.sqrt(tolerance), 1e-6) if options.tolerance is None else options.tolerance
    return bool(result.success and result.fun >= -acceptance)
