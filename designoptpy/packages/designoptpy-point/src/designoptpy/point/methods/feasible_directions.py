# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Feasible directions for smooth minimization with inequalities.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

At a feasible point x, a direction d that lowers f and moves inside every active
constraint permits a short feasible descent step. The linear program (LP) searches
for a common improvement margin b. It removes fixed coordinates and treats each
finite bound on a free coordinate as an inequality g(x) <= 0. Both variants solve

    maximize    b
    subject to  grad(f) @ d + b <= 0,  -1 <= d <= 1.

The zero direction with b = 0 is feasible, so the LP can restrict b to nonnegative
values. The variants add different constraint rows.

* Topkis and Veinott (1967, doi:10.1137/0305018) add
  ``g(x) + grad(g) @ d + b <= 0`` for every inequality. Thus inactive constraints
  allow motion in proportion to their slack. Their minimization variable z is -b.
* Zoutendijk (1960, *Methods of Feasible Directions*) uses
  ``grad(g) @ d + theta * b <= 0`` for rows with ``g(x) >= -epsilon``.
  Positive push-off factors theta control how far the direction points inward.
  A small margin triggers a smaller epsilon and a new LP at the same point.
  The plain method can jam when a dropped constraint repeatedly cuts the step
  short. Topkis-Veinott is the default because it keeps those constraints.

The LP can have many optimal directions. A simplex vertex can move along the
level set of the objective and cause oscillation. The shortest direction that
attains the optimal objective slope points along the negative gradient. The solver
uses it when it also satisfies all LP rows and the unit box to roundoff.

The unit box normalizes d. A separate Armijo line search reduces the step length
until the original inequalities hold and the objective decreases sufficiently.
Successive directions can alternate across a narrow valley and make slow progress.
Finite differences stay within the bounds but can probe outside other constraints.

In exact arithmetic, a zero optimal margin (at zero epsilon for Zoutendijk) rules
out simultaneous strict descent. This is the Fritz John condition. It can hold
even when the objective has a feasible descent direction, for example when an
active constraint has zero gradient. The solver also checks first-order stationarity
as described in :mod:`designoptpy.point.methods.constrained`. Both tests depend on
scaling and derivative accuracy. Neither proves a minimum.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, NonlinearConstraints, OptimizationProblem
>>> from designoptpy.point.methods.feasible_directions import feasible_directions
>>> problem = OptimizationProblem(
...     lambda x: -x[:, 0], np.zeros(1), Bounds(np.zeros(1), np.array([np.inf])),
...     NonlinearConstraints(inequality=lambda x: x[:, 0] - 1),
... )
>>> result = feasible_directions(problem)
>>> result.success and bool(np.isclose(result.point[0], 1))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _single_initial_point,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _jacobians,
    _objective_observation,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    EvaluationBudgetExceededError,
    LinearProgrammingResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class FeasibleDirectionsOptions(ImmutableArrayRecord):
    """Options for :func:`feasible_directions`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    variant : {"topkis-veinott", "zoutendijk"}, default="topkis-veinott"
        Direction LP of the module docstring.
    push_off_factors : float | FloatArray | None, default=None
        Zoutendijk only. Finite positive factor for all rows, or one per inequality
        in problem order. A vector can append factors for finite lower bounds and
        then finite upper bounds, in free coordinate order. Missing factors are one.
    initial_epsilon : float | None, default=None
        Zoutendijk only. Finite nonnegative activity tolerance. None starts at 0.01.
        Zero uses only active rows.
    tolerance : float, default=1e-8
        Finite nonnegative absolute tolerance for a zero optimal margin.
    simplex_options : SimplexOptions, default=SimplexOptions(history_limit=0)
        Direction LP controls. The default omits pivot records.
    stationarity : StationarityOptions, default=StationarityOptions()
        Mandatory final verification controls.
    initial_step_size : float, default=1.0
        Finite positive trial length before the limit from the bounds.
    max_line_search_iterations : int, default=60
        Positive trial limit per direction. Each rejection halves the step length.
    max_iterations : int, default=500
        Nonnegative iteration limit. Zero checks only the start.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows together.
        None uses only the problem budget. The tighter limit applies.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference controls when analytic callbacks are absent.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Objective scalarization. Only the scalarizer can differ from its default
        because the LP handles the constraints directly.
    history_stride : int, default=1
        Positive spacing of retained iterations. The first and newest also stay.
    history_limit : int | None, default=None
        Nonnegative cap on newest retained records. None keeps all selected records.
    retain_evaluations : bool, default=True
        Keep the accepted objective decomposition.
    retain_derivatives : bool, default=True
        Keep the linearization at the start of each iteration.
    retain_derivative_records : bool, default=False
        Keep finite-difference probe designs and values.
    stop_callback : StopCallback | None, default=None
        Receives every completed record, even when history is disabled.
        True stops before a convergence claim.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    variant: Literal["topkis-veinott", "zoutendijk"] = "topkis-veinott"
    push_off_factors: float | FloatArray | None = None
    initial_epsilon: float | None = None
    tolerance: float = 1e-8
    simplex_options: SimplexOptions = field(default_factory=lambda: SimplexOptions(history_limit=0))
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    initial_step_size: float = 1.0
    max_line_search_iterations: int = 60
    max_iterations: int = 500
    max_evaluations: int | None = None
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate all controls before calling the model."""
        _normalize_real_fields(self)
        if not isinstance(self.variant, str):
            raise TypeError("variant must be a string.")
        object.__setattr__(
            self,
            "variant",
            parse_choice(self.variant, ("topkis-veinott", "zoutendijk"), name="variant"),
        )
        if self.variant != "zoutendijk" and (
            self.push_off_factors is not None or self.initial_epsilon is not None
        ):
            raise ValueError("push_off_factors and initial_epsilon require variant='zoutendijk'.")
        if self.push_off_factors is not None:
            factors = as_float_array(self.push_off_factors, name="push_off_factors")
            if (
                factors.ndim > 1
                or not factors.size
                or not np.all(np.isfinite(factors) & (factors > 0))
            ):
                raise ValueError("push_off_factors must be a positive finite scalar or vector.")
            object.__setattr__(self, "push_off_factors", factors)
        if self.initial_epsilon is not None and (
            not np.isfinite(self.initial_epsilon) or self.initial_epsilon < 0
        ):
            raise ValueError("initial_epsilon must be finite and nonnegative.")
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative.")
        if not np.isfinite(self.initial_step_size) or self.initial_step_size <= 0:
            raise ValueError("initial_step_size must be finite and positive.")
        validate_integer(self.max_line_search_iterations, "max_line_search_iterations", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("retain_evaluations", "retain_derivatives", "retain_derivative_records"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name, kind in (
            ("simplex_options", SimplexOptions),
            ("stationarity", StationarityOptions),
            ("derivative_policy", DerivativePolicy),
            ("evaluation", EvaluationOptions),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be {kind.__name__}.")
        if self.evaluation != EvaluationOptions(scalarizer=self.evaluation.scalarizer):
            raise ValueError("Only evaluation.scalarizer can change for feasible directions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FeasibleDirectionsIteration(ConstrainedIteration):
    """One direction search and its accepted endpoint or unchanged design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    direction : FloatArray
        Direction before the step, one entry per variable. Fixed entries are zero.
    linear_program : LinearProgrammingResult
        Last direction LP before the tie break. Its variables are the free
        direction components and the improvement margin. Its objective is the
        negative margin.
    epsilon : float | None
        Activity tolerance used by the last LP, or None for Topkis-Veinott.
    step_size : float
        Accepted step length. Zero means no step.
    line_search_iterations : int
        Number of trial designs checked for feasibility.
    linearization : ConstraintLinearization | None
        Derivatives before the step. None when omitted or all coordinates are fixed.
    gradient_record, constraint_jacobian_record : DerivativeResult | None
        Retained numerical derivative sweeps, or None when absent.
    """

    direction: FloatArray
    linear_program: LinearProgrammingResult
    epsilon: float | None
    step_size: float
    line_search_iterations: int
    linearization: ConstraintLinearization | None
    gradient_record: DerivativeResult | None
    constraint_jacobian_record: DerivativeResult | None


def feasible_directions(
    problem: OptimizationProblem,
    *,
    options: FeasibleDirectionsOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> ConstrainedOptimizationResult:
    """Minimize a smooth objective from a feasible design under inequalities and bounds.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design with all inequality residuals at most zero.
        Bounds can be infinite or fixed. No feasibility recovery runs.
    options : FeasibleDirectionsOptions | None
        None uses the Topkis-Veinott defaults.
    gradient_function : GradientFunction | None
        Analytic ``(scalar, copied_point) -> gradient`` with one finite entry per
        variable. None uses bound-aware finite differences.
    jacobian_function : JacobianFunction | None
        Analytic ``(problem, copied_point) -> (inequality, equality)`` with finite
        matrices of shape (n_inequalities, n_variables) and (0, n_variables).
        Linear rows precede nonlinear rows. None uses bound-aware finite differences.

    Returns
    -------
    ConstrainedOptimizationResult
        Last accepted design and retained :class:`FeasibleDirectionsIteration` records.
        CONVERGED requires a zero optimal margin within tolerance and a passed
        stationarity check. An unsolved direction LP gives NUMERICAL_ERROR.

    Raises
    ------
    TypeError, ValueError
        Invalid options, callback outputs, multiple starting designs, integer
        variables, equalities or an infeasible start.
    """
    options = FeasibleDirectionsOptions() if options is None else options
    if not isinstance(options, FeasibleDirectionsOptions):
        raise TypeError("options must be FeasibleDirectionsOptions.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _feasible_directions(
        capped,
        options=options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(result, problem=problem) if capped is not problem else result


def _shortest_descent(
    rows: FloatArray, rhs: FloatArray, margin: float, vertex: FloatArray
) -> FloatArray:
    """Prefer the shortest direction that achieves the margin if it solves the LP.

    The objective row requires a slope at most -margin. Cauchy-Schwarz gives the
    smallest possible Euclidean norm at equality with the negative gradient.
    Scaling the gradient first avoids squaring large or tiny entries.
    """
    gradient = rows[0, :-1]
    scale = float(np.max(np.abs(gradient)))
    if scale == 0:
        return vertex
    scaled = gradient / scale
    precision = 32 * np.finfo(float).eps
    with np.errstate(over="ignore", invalid="ignore"):
        candidate = -scaled * ((margin / scale) / (scaled @ scaled))
        if not np.all(np.abs(candidate) <= 1):
            return vertex
        # Preserve an exact box face when only rounding distinguishes the two.
        if np.all(np.abs(vertex - candidate) <= precision):
            return vertex
        residual = rows[:, :-1] @ candidate + rows[:, -1] * margin - rhs
        roundoff = precision * np.maximum(rhs, max(1.0, margin))
    if np.all(np.isfinite(residual)) and np.all(residual <= roundoff):
        return candidate
    return vertex


@account_evaluations
def _feasible_directions(
    problem: OptimizationProblem,
    *,
    options: FeasibleDirectionsOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> ConstrainedOptimizationResult:
    """Run the feasible direction search with counted callbacks."""
    point = _single_initial_point(problem)
    evaluator = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), options.evaluation
    )
    try:
        constraints = problem.evaluate_constraints(point)
        if constraints.equality.shape[1]:
            raise ValueError("feasible_directions supports inequalities only, not equalities.")
        if not constraints.feasible(0.0)[0]:
            raise ValueError("feasible_directions requires a feasible start with g(x) <= 0.")
        initial_value, evaluation = _objective_observation(
            evaluator, point, options.retain_evaluations
        )
    except EvaluationBudgetExceededError as error:
        return _constrained_result(
            problem,
            point,
            np.nan,
            np.nan,
            None,
            [],
            OptimizationStatus.MAX_EVALUATIONS,
            _budget_message(error),
            evaluator,
            n_iterations=0,
        )
    value = initial_value
    lower, upper = problem.bounds.lower, problem.bounds.upper
    free = lower < upper
    finite_lower = free & np.isfinite(lower)
    finite_upper = free & np.isfinite(upper)
    n = int(free.sum())
    m = constraints.inequality.shape[1]
    identity = np.eye(n)
    bound_rows = np.vstack((-identity[finite_lower[free]], identity[finite_upper[free]]))
    theta = np.ones(m + len(bound_rows))
    if options.push_off_factors is not None:
        factors = np.asarray(options.push_off_factors)
        if factors.ndim == 0 or factors.size == theta.size:
            theta[:] = factors
        elif factors.size == m:
            theta[:m] = factors
        else:
            raise ValueError(
                "push_off_factors needs one factor per inequality, optionally including bounds."
            )
    epsilon = options.initial_epsilon
    if options.variant == "zoutendijk" and epsilon is None:
        epsilon = 0.01

    policy = options.derivative_policy
    initial_gradient: FloatArray | None = None
    known_derivatives = None
    history: list[ConstrainedIteration] = []
    completed = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    if not np.isfinite(value):
        status = OptimizationStatus.NUMERICAL_ERROR
        message = "The initial objective is not finite."
    try:
        for iteration in range(1, options.max_iterations + 1):
            if status is OptimizationStatus.NUMERICAL_ERROR:
                break
            # 1. Differentiate in the original coordinates. The LP uses only free columns.
            gradient_record = jacobian_record = linearization = None
            if n:
                gradient, gradient_record = _gradient(
                    evaluator.scalar,
                    point,
                    policy.gradient_step,
                    gradient_function,
                    problem.bounds,
                    value_at_point=value,
                    typical_x=policy.typical_x,
                    objective_rows=evaluator.values,
                    stencil=policy.first_derivative_stencil,
                    relative_points=policy.gradient_relative_points,
                    use_relative_step_size=policy.use_relative_step_size,
                    evaluation_batch_size=policy.evaluation_batch_size,
                    retain_record=options.retain_derivative_records,
                )
                evaluator.gradient_evaluations += 1
                if initial_gradient is None:
                    initial_gradient = gradient.copy()
                if m:
                    jacobian, equality, jacobian_record = _jacobians(
                        problem,
                        point,
                        constraints,
                        jacobian_function,
                        policy,
                        policy.first_derivative_stencil,
                        relative_points=policy.jacobian_relative_points,
                        retain_record=options.retain_derivative_records,
                    )
                else:
                    jacobian = equality = np.empty((0, point.size))
                known_derivatives = point, gradient, jacobian, equality
                if options.retain_derivatives:
                    linearization = ConstraintLinearization(
                        point=point,
                        objective_gradient=gradient,
                        inequality_jacobian=jacobian,
                        equality_jacobian=equality,
                    )
                slopes = np.vstack((gradient[free], jacobian[:, free], bound_rows))
            else:
                # The remaining LP is simply maximize b subject to b <= 0.
                slopes = np.empty((1 + m, 0))

            # 2. Add only finite bound rows. Slack is -g(x) for each row.
            with np.errstate(over="ignore"):
                slack = np.concatenate(
                    (
                        -constraints.inequality[0],
                        point[finite_lower] - lower[finite_lower],
                        upper[finite_upper] - point[finite_upper],
                    )
                )
            if not np.all(np.isfinite(slack)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The distance to a finite bound overflowed."
                break
            while True:
                if epsilon is None:
                    rows = np.column_stack((slopes, np.ones(1 + slack.size)))
                    rhs = np.r_[0.0, slack]
                else:
                    active = slack <= epsilon
                    rows = np.column_stack(
                        (
                            slopes[np.r_[True, active]],
                            np.r_[1.0, theta[active]],
                        )
                    )
                    rhs = np.zeros(len(rows))
                evaluator.subproblem_evaluations += 1
                lp = simplex(
                    np.r_[np.zeros(n), -1.0],
                    0.0,
                    rows,
                    rhs,
                    None,
                    None,
                    np.r_[-np.ones(n), 0.0],
                    np.r_[np.ones(n), np.inf],
                    options=options.simplex_options,
                )
                margin = -lp.objective_value
                if (
                    lp.status is not OptimizationStatus.OPTIMAL
                    or not np.isfinite(margin)
                    or not np.all(np.isfinite(lp.point))
                ):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = f"The direction LP has no finite certified optimum. {lp.message}"
                    break
                if epsilon is None or epsilon == 0 or margin > max(epsilon, options.tolerance):
                    break
                # A nearly active row can block descent. Drop at least the loosest
                # such row on each repeat. A zero margin requires the exact active set.
                epsilon = 0.5 * float(np.max(slack[slack <= epsilon], initial=0.0))
            if status is OptimizationStatus.NUMERICAL_ERROR:
                break

            # 3. Limit the step length along d before checking nonlinear feasibility.
            direction = np.zeros(point.size)
            direction[free] = lp.point[:-1]
            step_size = 0.0
            trials = 0
            if abs(margin) <= options.tolerance:
                status = OptimizationStatus.CONVERGED
                message = "The optimal direction margin is zero within tolerance."
            else:
                direction[free] = _shortest_descent(rows, rhs, margin, lp.point[:-1])
                with np.errstate(over="ignore", invalid="ignore"):
                    slope = float(slopes[0] @ direction[free])
                if not np.isfinite(slope) or slope >= 0 or margin < 0:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The direction LP did not yield a finite descent slope."
                    break
                bound_rates = bound_rows @ direction[free]
                outward = bound_rates > 0
                with np.errstate(over="ignore"):
                    limits = slack[m:][outward] / bound_rates[outward]
                    alpha = float(np.min(limits, initial=options.initial_step_size))
                for _ in range(options.max_line_search_iterations):
                    with np.errstate(over="ignore"):
                        trial = point + alpha * direction
                    if not np.all(np.isfinite(trial)):
                        alpha *= 0.5
                        continue
                    trial = np.clip(trial, lower, upper)
                    if np.array_equal(trial, point):
                        break
                    trials += 1
                    residuals = problem.evaluate_constraints(trial)
                    if residuals.feasible(0.0)[0]:
                        objective, observation = _objective_observation(
                            evaluator, trial, options.retain_evaluations
                        )
                        target = value + 1e-4 * alpha * slope
                        if objective < value and objective <= target:
                            point, value, constraints, evaluation = (
                                trial,
                                objective,
                                residuals,
                                observation,
                            )
                            step_size = alpha
                            break
                    alpha *= 0.5
                if step_size == 0:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "The line search found no feasible step with sufficient decrease."

            record = FeasibleDirectionsIteration(
                iteration=iteration,
                point=point,
                objective_value=value,
                evaluation=evaluation,
                constraints=constraints,
                direction=direction,
                linear_program=lp,
                epsilon=epsilon,
                step_size=step_size,
                line_search_iterations=trials,
                linearization=linearization,
                gradient_record=gradient_record,
                constraint_jacobian_record=jacobian_record,
            )
            history.append(record)
            completed = iteration
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if step_size == 0:
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return _constrained_result(
        problem,
        point,
        value,
        initial_value,
        constraints,
        history,
        status,
        message,
        evaluator,
        n_iterations=completed,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
        known_derivatives=known_derivatives,
    )
