# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sequential linear programming (SLP) with a steered l1 exact penalty.

Each iteration linearizes the objective and the constraints at the current design and solves a
linear program (LP) of the linearized merit function inside a move box. The ratio of the actual
to the predicted merit decrease decides whether the trial is accepted and how the move limit
changes.

Algorithm
---------
The merit function is the objective plus the penalty weight nu times the l1 constraint
violation, with inequalities ``c(x) <= 0`` and equalities ``h(x) = 0``::

    phi(x) = f(x) + nu * (sum(max(0, c(x))) + sum(abs(h(x))))

This is the l1 exact penalty function.

1. Estimate the objective gradient g and the constraint Jacobians Jc and Jh inside the bounds.
2. Build the move box and minimize the linearized merit
   ``g @ d + nu * (sum(max(0, c + Jc @ d)) + sum(abs(h + Jh @ d)))`` in it. Elastic variables
   ``t, u, v >= 0`` turn the absolute values into the linear rows ``c + Jc @ d <= t`` and
   ``h + Jh @ d = u - v``. This elastic LP is always feasible, so an inconsistent linearization
   cannot stop the run.
3. If the current design is infeasible (an l1 violation above the constraint tolerance), steer
   the penalty weight: multiply nu by ten, at most ten times per subproblem, until the step
   removes the linearized violation when a feasible linearization exists in the move box, or
   removes at least 0.1 of the largest possible reduction otherwise. The predicted merit
   decrease must also be at least ``0.05 * nu`` times that violation reduction. A second LP,
   without the objective, gives the largest possible reduction; it is solved only when a step
   keeps a linearized violation above the constraint tolerance.
4. If the predicted decrease is zero within rounding, or the step is negligible, the design is
   stationary for the linear model: take a zero step and let the stopping rule decide.
5. Otherwise evaluate the trial. The ratio rho of actual to predicted merit decrease measures
   how well the linear model predicts the problem. Accept the trial when ``rho >= 0.1``. Enlarge
   the move limit when ``rho >= 0.75``, and shrink it when ``rho < 0.25``.
6. After a rejected trial, solve the subproblem again in the smaller move box. When the move
   limit falls below its minimum, compare the slope of the last subproblem (the predicted
   decrease divided by the largest step coordinate) with the first slope of the run. A
   relatively small slope means that the design is stationary at the resolution of the move
   limit, and the method takes a zero step. Otherwise the run stops with NO_FEASIBLE_STEP.
7. If an LP does not report an optimum, stop with NUMERICAL_ERROR at the last accepted design.
   The elastic LP is always feasible and bounded in its finite move box, so its failure, for
   example its pivot limit, is a failure of the step computation, not an SLP budget stop.
8. Apply the stopping rule; convergence also requires feasibility of the original constraints.
   A zero step that does not converge would repeat at the same design, so the run stops: with
   INFEASIBLE when the stopping rule passed at an infeasible design, and with NO_FEASIBLE_STEP
   otherwise.

Each elastic variable also has an upper bound that keeps every optimum (see
:data:`LinearSubproblemSolver`). The bound gives the column a finite movement limit, so the dense
simplex can certify an optimum.

Theory and limits
-----------------
Linear models omit curvature. On a curved constraint, a trial step d violates the constraint by
about the curvature times ``norm(d)**2``. A move-limit policy that requires every trial to be
feasible can stall there. The merit function instead trades objective decrease against
violation. Intermediate designs can therefore be infeasible, and the method can restore
feasibility from an infeasible start. Feasibility is a reported outcome of the run, not a
condition for accepting a step.

For a weight nu larger than every constraint multiplier, a local minimizer of the constrained
problem is a local minimizer of phi; this makes the penalty exact. The steering rule raises nu
until the steps make linearized feasibility progress, so the weight does not need to be known in
advance (Byrd, Nocedal, and Waltz, 2008). A large weight favors feasibility and can slow the
objective progress, and nu never decreases in a run.

Shrinking move limits resolve curvature near a solution, at the cost of more trials. Each trial
costs one model evaluation; the steering LPs cost none. The elastic LP must have a finite step
domain, so every move box must be finite. Dense simplex tableaus suit small or moderate
subproblems: the elastic variables add one column per inequality and two per equality, and their
upper bounds add one tableau row each.

When the stopping rule passes at a feasible design, the final stationarity check of
:mod:`designoptpy.point.methods.constrained` verifies the claim. The result remains a local
calculation that depends on model smoothness and derivative accuracy (Fletcher and Sainz de la
Maza, 1989).

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designoptpy.point import sequential_linear_programming, SlpOptions
>>> result = sequential_linear_programming(problem, options=SlpOptions(max_iterations=20))
>>> bool(result.objective_value < 1.0)
True
>>> bool(result.final_constraints.feasible(1e-4)[0])
True
>>> first_step_residuals = result.history[0].constraints
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import (
    DerivativePolicy,
    is_negligible_step,
)
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _single_initial_point,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _objective_observation,
    _required_constraints,
)
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import (
    Bounds,
    OptimizationProblem,
    _normalize_real_fields,
)
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    ConvergenceFunction,
    EvaluationBudgetExceededError,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class SlpOptions(ImmutableArrayRecord):
    """Options of :func:`sequential_linear_programming`.

    The move limit bounds the step of each subproblem, the region where the linear model is
    trusted. The penalty weight converts constraint violation into objective units in the merit
    function.

    Attributes
    ----------
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Steps, step mode, stencils, and row cap of the finite differences. The final stationarity
        check always uses the nominal three-point stencil.
    reuse_final_derivatives : bool, default=True
        True lets the final stationarity check reuse the derivatives of the last iteration when the
        run ends at exactly that design, for example after a zero step. The check then costs no
        derivative rows, so under an evaluation budget it can complete where a new estimate would
        not. The reuse applies only with ``first_derivative_stencil="three-point"`` and without
        ``gradient_relative_points`` and ``jacobian_relative_points``, the stencils of the check.
        It assumes a deterministic model; set False for a model that can change between calls.
    stationarity : StationarityOptions | None, default=StationarityOptions()
        Options of the final stationarity check; None skips the check.
    retain_derivative_records : bool, default=False
        True stores in each record the finite-difference records of the objective gradient
        (``gradient_record``) and of the stacked constraint Jacobian
        (``constraint_jacobian_record``). Tradeoff: each record holds about ``2 n`` rows of n
        coordinates per iteration; the iterates, counts, and statuses do not change.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 0; 0 keeps none. None keeps all.
        ``n_iterations`` and the counts include every iteration, and ``stop_callback`` receives
        every record.
    retain_evaluations : bool, default=True
        True stores in each record's ``evaluation`` the :class:`ObjectiveEvaluation` of its point,
        from the objective call that gave ``objective_value``, at no extra row cost. False stores
        None.
    retain_derivatives : bool, default=True
        True stores in each record's ``linearization`` the objective gradient and the constraint
        Jacobians of the iteration: about ``n + n * (m + p)`` numbers for n variables, m inequality
        residuals, and p equality residuals. False stores None, and the default elastic LPs keep
        their pivot records without tableaus (``retain_tableau=False``); a supplied
        ``linear_solver`` does not change.
    max_iterations : int, default=100
        Largest number of linearizations, at least 0; rejected trials do not count. Zero evaluates
        and classifies the initial design.
    tolerance : float, default=1e-6
        Absolute objective-change tolerance of the default stopping rule, finite and at least 0.
    objective_relative_tolerance : float, default=0.0
        Relative partner of ``tolerance``, finite and at least 0; see
        :func:`~designoptpy.point.objective_change_within_tolerance`. A custom
        ``convergence_function`` receives only ``tolerance``.
    move_limit : float, default=0.5
        Initial and largest move limit parameter, finite, positive, and dimensionless. Relative
        move limits allow ``move_limit * max(abs(x_i), 1)`` per coordinate, and absolute move
        limits ``move_limit * (upper_i - lower_i)``. Both clip the move box to the design box.
    move_limit_update : float, default=0.5
        Factor in (0, 1). A poor trial (``rho < 0.25``) multiplies the move limit by it, and a very
        good trial (``rho >= 0.75``) divides it by it, up to ``move_limit``.
    minimum_move_limit : float, default=1e-6
        Smallest move limit parameter, finite and positive. A rejected trial below it ends the
        trials of the iteration with the slope test of ``optimality_tolerance``.
    initial_penalty_weight : float, default=1.0
        Initial merit weight nu, finite and positive, in objective units per residual unit.
    optimality_tolerance : float, default=1e-6
        Relative slope tolerance at a collapsed move limit, finite and positive. The design is
        stationary when the slope is at most ``optimality_tolerance * max(1, first slope)``.
    simplex_options : SimplexOptions, default=SimplexOptions(tolerance=1e-6)
        Pivot budget, tolerance, and pivot rule of each elastic LP of the default solver.
    stop_callback : StopCallback | None, default=None
        Called after each iteration. A True return stops the run with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    reuse_final_derivatives: bool = True
    stationarity: StationarityOptions | None = field(default_factory=StationarityOptions)
    retain_derivative_records: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    max_iterations: int = 100
    tolerance: float = 1e-6
    objective_relative_tolerance: float = 0.0
    move_limit: float = 0.5
    move_limit_update: float = 0.5
    minimum_move_limit: float = 1e-6
    initial_penalty_weight: float = 1.0
    optimality_tolerance: float = 1e-6
    simplex_options: SimplexOptions = field(default_factory=lambda: SimplexOptions(tolerance=1e-6))
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        for name in ("reuse_final_derivatives", "retain_derivative_records"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if self.stationarity is not None and not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions or None")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("retain_evaluations", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.objective_relative_tolerance < 0.0 or not np.isfinite(
            self.objective_relative_tolerance
        ):
            raise ValueError("objective_relative_tolerance must be finite and nonnegative.")
        for name in (
            "move_limit",
            "minimum_move_limit",
            "initial_penalty_weight",
            "optimality_tolerance",
        ):
            value = getattr(self, name)
            if value <= 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive.")
        if not 0.0 < self.move_limit_update < 1.0:
            raise ValueError("move_limit_update must lie in (0, 1).")
        if not isinstance(self.simplex_options, SimplexOptions):
            raise TypeError("simplex_options must be SimplexOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SlpIteration(ConstrainedIteration):
    """One SLP iteration.

    ``point``, ``objective_value``, and ``constraints`` describe the design after the iteration: the
    accepted trial, or the unchanged design after a zero step. The merit fields use the penalty
    weight after steering.

    Attributes
    ----------
    move_limit : float
        Move limit parameter after the ratio-test updates of this iteration.
    penalty_weight : float
        Merit weight nu after steering.
    merit_value : float
        Merit ``f + nu * violation`` at ``point``.
    predicted_merit_reduction : float
        Decrease of the linearized merit of the last subproblem, in objective units.
    actual_merit_reduction : float
        Measured merit decrease of the accepted trial; 0 after a zero step.
    rejected_trials : int
        Evaluated trials that the ratio test rejected in this iteration.
    step : FloatArray
        Applied design change, shape (n_variables,); zero after a zero step.
    subproblem_result : OptimizationResult
        Result of the last elastic LP. Its point holds the step followed by the elastic variables
        t, u, and v.
    gradient_record : DerivativeResult | None
        Finite-difference record of the objective gradient at the start of the iteration, with
        ``retain_derivative_records``; None otherwise and for ``gradient_function``. Its
        ``values[0, 0]`` is the gradient.
    constraint_jacobian_record : DerivativeResult | None
        Finite-difference record of the stacked constraint Jacobian at the start of the iteration,
        with ``retain_derivative_records``; None otherwise, for ``jacobian_function``, and without
        residuals. Its ``values[0]`` holds the inequality rows followed by the equality rows, and
        ``function_values`` the inequality residuals followed by the equality residuals of each
        evaluated design.
    linearization : ConstraintLinearization | None
        Objective gradient and constraint Jacobians of this iteration, at the design before the
        iteration. None when ``SlpOptions.retain_derivatives`` is False.
    """

    move_limit: float
    penalty_weight: float
    merit_value: float
    predicted_merit_reduction: float
    actual_merit_reduction: float
    rejected_trials: int
    step: FloatArray
    subproblem_result: OptimizationResult
    gradient_record: DerivativeResult | None = None
    constraint_jacobian_record: DerivativeResult | None = None
    linearization: ConstraintLinearization | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SlpResult(ConstrainedOptimizationResult):
    """Result of :func:`sequential_linear_programming`.

    Attributes
    ----------
    subproblem_failure : OptimizationResult | None
        Result of the elastic LP that failed and stopped the run with NUMERICAL_ERROR, with its own
        status and message; None when no subproblem failed.
    """

    subproblem_failure: OptimizationResult | None = None


LinearSubproblemSolver = Callable[[LinearProgram], OptimizationResult]
"""Elastic LP solver ``(linear_program) -> OptimizationResult``.

The program has the variables ``[d, t, u, v]``: the step d, then one elastic variable per
inequality and two per equality. A successful result holds them in this order in ``point``.
The move box bounds d. Each elastic variable has the lower bound zero and the upper bound twice
the largest magnitude of its linearized residual in the move box. The upper bound is ``inf``
when that bound, or the bound times the LP cost of the variable, overflows the float64 range.
"""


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
    convergence_function: ConvergenceFunction | None = None,
) -> SlpResult:
    """Minimize a constrained objective with steered l1 exact-penalty SLP.

    The module docstring lists the algorithm steps and the theory.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design, finite or outward infinite bounds, and at least one
        constraint source. Infinite bounds need a finite move box: the default relative move limits
        give one, and absolute move limits need finite widths.
    options : SlpOptions | None
        None uses ``SlpOptions()``.
    relative_move_limit : bool
        True uses :func:`relative_move_limits`; False uses :func:`absolute_move_limits`, which
        needs finite bounds. Ignored when ``move_limit_function`` is supplied.
    move_limit_function : MoveLimitFunction | None
        Custom move box ``(point, move_limit, lower, upper) -> Bounds``. It receives copies of the
        current design and of the bounds, and the current move limit parameter. It must return a
        finite box inside the design bounds.
    gradient_function : GradientFunction | None
        Analytic ``(scalar, point) -> gradient`` callback, one finite real component per variable.
        None uses finite differences.
    jacobian_function : JacobianFunction | None
        Analytic ``(problem, point) -> (inequality, equality)`` callback, one residual per row; an
        absent family has shape (0, n_variables). None uses finite differences.
    linear_solver : LinearSubproblemSolver | None
        Solver of every elastic LP, the steering LPs included; None uses :func:`simplex` with
        ``options.simplex_options``. :data:`LinearSubproblemSolver` gives the program layout. An
        unsuccessful result stops the run with NUMERICAL_ERROR.
    convergence_function : ConvergenceFunction | None
        Stop rule ``(state) -> bool`` that replaces the objective-change rule. The
        :class:`~designoptpy.point.ConvergenceState` holds the iteration (from 1), the design after
        the iteration in ``point`` and before it in ``starting_point`` (equal after a zero step),
        their evaluator scalars, ``options.tolerance``, and the residuals at ``point``.

    Returns
    -------
    SlpResult
        Final design with its objective and residuals, the :class:`SlpIteration` records, and the
        counts. ``counts.subproblems`` counts every solved LP, the steering LPs included. The
        status is CONVERGED when the stopping rule and feasibility hold and the stationarity check
        passes, and STALLED when only the check fails. NO_FEASIBLE_STEP means no merit descent at
        the smallest move limit, or a zero step whose stopping rule fails. INFEASIBLE means a zero
        step whose stopping rule passed at an infeasible design. NUMERICAL_ERROR means that an LP
        failed; ``subproblem_failure`` holds it. The other statuses are STOPPED, MAX_ITERATIONS,
        and MAX_EVALUATIONS; budget stops follow :mod:`designoptpy.point.methods.constrained`.

    Raises
    ------
    ValueError
        A move box is not finite, ordered, and inside the design bounds (for example absolute move
        limits with an infinite bound), or a linear solver returns a point of another length or
        with nonfinite values.
    TypeError
        ``move_limit_function`` does not return Bounds.
    """

    options = SlpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = _objective_evaluator(problem)
    current = _single_initial_point(problem)
    # Evaluate the start: the objective batch, then the constraint batch.
    initial_objective_value = float("nan")
    try:
        initial_objective_value, current_evaluation = _objective_observation(
            evaluator, current, options.retain_evaluations
        )
        current_constraints = constraints(current)
    except EvaluationBudgetExceededError as error:
        # The start has no complete evaluation, so no step is taken. A denied objective batch
        # leaves the objective NaN. A denied constraint batch keeps the observed objective,
        # because the budget already charged that row; the residuals stay unavailable.
        unevaluated = _constrained_result(
            problem,
            current,
            initial_objective_value,
            initial_objective_value,
            None,
            [],
            OptimizationStatus.MAX_EVALUATIONS,
            _budget_message(error),
            evaluator,
            n_iterations=0,
        )
        return SlpResult(
            **{
                item.name: getattr(unevaluated, item.name)
                for item in fields(unevaluated)
                if item.init
            }
        )
    current_objective_value = initial_objective_value
    move_limit = options.move_limit
    penalty_weight = options.initial_penalty_weight
    reference_slope: float | None = None
    initial_gradient: FloatArray | None = None
    last_linearization: tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None = None
    history: list[ConstrainedIteration] = []
    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    subproblem_failure: OptimizationResult | None = None
    # Without retained derivatives, the default elastic LPs keep no tableau in their records.
    simplex_options = (
        options.simplex_options
        if options.retain_derivatives
        else replace(options.simplex_options, retain_tableau=False)
    )

    def solve_elastic(program: LinearProgram) -> OptimizationResult:
        """Count one LP subproblem and solve it with ``linear_solver`` or the default simplex."""
        evaluator.subproblem_evaluations += 1
        if linear_solver is not None:
            return linear_solver(program)
        return simplex(
            program.linear,
            program.constant,
            program.inequality_matrix,
            program.inequality_rhs,
            program.equality_matrix,
            program.equality_rhs,
            program.bounds.lower,
            program.bounds.upper,
            options=simplex_options,
        )

    try:
        for iteration in range(1, options.max_iterations + 1):
            # 1. Linearize the objective and the constraints at the current design.
            policy = options.derivative_policy
            objective_gradient, gradient_record = _gradient(
                evaluator.scalar,
                current,
                policy.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_objective_value,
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
                initial_gradient = objective_gradient.copy()
            # The residuals of the current design are the base value of the Jacobian stencil.
            inequality_jacobian, equality_jacobian, constraint_jacobian_record = _jacobians(
                problem,
                current,
                current_constraints,
                jacobian_function,
                policy,
                policy.first_derivative_stencil,
                relative_points=policy.jacobian_relative_points,
                retain_record=options.retain_derivative_records,
            )
            # Copies: a callback can return the same output buffer on every call.
            last_linearization = (
                current.copy(),
                objective_gradient.copy(),
                inequality_jacobian.copy(),
                equality_jacobian.copy(),
            )
            # The record keeps read-only copies of the derivatives of this linearization.
            linearization = (
                ConstraintLinearization(
                    point=current,
                    objective_gradient=objective_gradient,
                    inequality_jacobian=inequality_jacobian,
                    equality_jacobian=equality_jacobian,
                )
                if options.retain_derivatives
                else None
            )
            model = _LinearModel(
                objective=current_objective_value,
                gradient=objective_gradient,
                inequality=current_constraints.inequality.reshape(-1),
                inequality_jacobian=inequality_jacobian,
                equality=current_constraints.equality.reshape(-1),
                equality_jacobian=equality_jacobian,
            )
            current_violation = _violation(model.inequality, model.equality)
            # Steer only at an infeasible design: an l1 violation above the constraint tolerance,
            # the same measure that the steering rule compares with that tolerance.
            steer = current_violation > problem.constraint_tolerance

            # 2-6. Solve move-limited merit subproblems until a trial is accepted or the step is
            # zero.
            rejected_trials = 0
            accepted = zero_step = no_descent = False
            actual_reduction = 0.0
            while True:
                move_bounds = _move_bounds(
                    current, move_limit, problem.bounds, relative_move_limit, move_limit_function
                )
                step_bounds = Bounds(move_bounds.lower - current, move_bounds.upper - current)
                # 2-3. Minimize the linearized merit function and steer the penalty weight.
                merit_step = _solve_merit_subproblem(
                    model,
                    step_bounds,
                    penalty_weight,
                    steer=steer,
                    constraint_tolerance=problem.constraint_tolerance,
                    solve=solve_elastic,
                )
                if merit_step.step is None:
                    break
                penalty_weight = merit_step.penalty_weight
                current_merit = current_objective_value + penalty_weight * current_violation
                step = merit_step.step

                # 4. A step without predicted merit decrease leaves the design unchanged.
                zero_step = (
                    is_negligible_step(step, np.vstack((current, current + step)))[0]
                    or merit_step.reduction
                    <= 10.0 * float(np.finfo(np.float64).eps) * merit_step.scale
                )
                slope = 0.0 if zero_step else merit_step.reduction / float(np.max(np.abs(step)))
                if reference_slope is None:
                    reference_slope = slope
                if zero_step:
                    break

                # 5. Evaluate the trial and compare actual with predicted merit decrease.
                trial = problem.bounds.clip(current + step)[0]
                trial_objective_value, trial_evaluation = _objective_observation(
                    evaluator, trial, options.retain_evaluations
                )
                trial_constraints = constraints(trial)
                trial_merit = trial_objective_value + penalty_weight * _violation(
                    trial_constraints.inequality.reshape(-1), trial_constraints.equality.reshape(-1)
                )
                actual_reduction = current_merit - trial_merit
                ratio = actual_reduction / merit_step.reduction
                accepted = ratio >= 0.1
                if ratio >= 0.75:
                    move_limit = min(move_limit / options.move_limit_update, options.move_limit)
                elif ratio < 0.25:
                    move_limit *= options.move_limit_update
                if accepted:
                    break

                # 6. A rejected trial retries in a smaller move box, down to minimum_move_limit.
                rejected_trials += 1
                actual_reduction = 0.0
                if move_limit < options.minimum_move_limit:
                    # A small slope of the linearized merit at the smallest move box means that the
                    # design is stationary at that resolution.
                    zero_step = slope <= options.optimality_tolerance * max(1.0, reference_slope)
                    no_descent = not zero_step
                    break

            # 7. A failed subproblem keeps the last accepted design and stops. The elastic LP is
            # always feasible and bounded, so its failure is a failure of the step computation,
            # not an SLP budget stop. The failed LP result keeps its own status.
            if merit_step.step is None:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = (
                    f"SLP subproblem failed at iteration {iteration}: "
                    f"{merit_step.result.status.value}: {merit_step.result.message}"
                )
                subproblem_failure = merit_step.result
                break
            if no_descent:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = (
                    "SLP found no merit descent: a trial was rejected below minimum_move_limit, "
                    "and the slope of the linearized merit exceeds the optimality tolerance."
                )
                break
            if accepted:
                next_point = trial
                next_objective_value = trial_objective_value
                next_evaluation = trial_evaluation
                next_constraints = trial_constraints
            else:
                # A zero step keeps the design and its known evaluations.
                step = np.zeros_like(current)
                next_point = current.copy()
                next_objective_value = current_objective_value
                next_evaluation = current_evaluation
                next_constraints = current_constraints

            # 8. Apply the stopping rule; convergence also requires original feasibility.
            criterion_passed = _constrained_has_converged(
                current,
                next_point,
                current_objective_value,
                next_objective_value,
                next_constraints,
                iteration,
                options.tolerance,
                convergence_function,
                require_feasible=False,
                relative_tolerance=options.objective_relative_tolerance,
            )
            converged = criterion_passed and bool(next_constraints.feasible()[0])
            record = SlpIteration(
                iteration=iteration,
                point=next_point.copy(),
                objective_value=next_objective_value,
                evaluation=next_evaluation,
                constraints=next_constraints,
                move_limit=move_limit,
                penalty_weight=penalty_weight,
                merit_value=current_objective_value
                + penalty_weight * current_violation
                - actual_reduction,
                predicted_merit_reduction=merit_step.reduction,
                actual_merit_reduction=actual_reduction,
                rejected_trials=rejected_trials,
                step=step.copy(),
                subproblem_result=merit_step.result,
                gradient_record=gradient_record,
                constraint_jacobian_record=constraint_jacobian_record,
                linearization=linearization,
            )
            history.append(record)
            completed_iterations = iteration
            current, current_objective_value, current_constraints = (
                next_point,
                next_objective_value,
                next_constraints,
            )
            current_evaluation = next_evaluation
            _retain_history(history, options.history_stride, options.history_limit)
            # The callback sees every completed record, also when the history keeps none.
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if converged:
                status = OptimizationStatus.CONVERGED
                message = "Objective change and feasibility tolerances are satisfied."
                break
            if zero_step:
                # The same linearization would give the same zero step again, so stop.
                if criterion_passed:
                    status = OptimizationStatus.INFEASIBLE
                    message = (
                        "The stopping rule passed at an infeasible design, and the zero step "
                        "would repeat."
                    )
                else:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = (
                        "The linearized merit predicts no decrease, and the zero step would repeat."
                    )
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop keeps the last accepted design, its residuals, and its history.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    result = _constrained_result(
        problem,
        current,
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        evaluator,
        n_iterations=completed_iterations,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
        known_derivatives=last_linearization if options.reuse_final_derivatives else None,
    )
    return SlpResult(
        **{item.name: getattr(result, item.name) for item in fields(result) if item.init},
        subproblem_failure=subproblem_failure,
    )


@dataclass(frozen=True, slots=True)
class _LinearModel:
    """Linearization of the objective and the constraints at the current design.

    Attributes
    ----------
    objective : float
        Objective value f.
    gradient : FloatArray
        Objective gradient g, shape (n_variables,).
    inequality, equality : FloatArray
        Residuals c and h, shapes (n_inequalities,) and (n_equalities,).
    inequality_jacobian, equality_jacobian : FloatArray
        Jacobians Jc and Jh, one residual per row.
    """

    objective: float
    gradient: FloatArray
    inequality: FloatArray
    inequality_jacobian: FloatArray
    equality: FloatArray
    equality_jacobian: FloatArray


@dataclass(frozen=True, slots=True)
class _MeritStep:
    """Step of one merit subproblem and its prediction.

    Attributes
    ----------
    step : FloatArray | None
        Step d, shape (n_variables,), or None after a failed LP.
    penalty_weight : float
        Steered weight, at least the input weight.
    reduction : float
        Predicted merit decrease ``nu * v0 - (g @ d + nu * v(d))``, with the l1 violation v.
    scale : float
        Magnitude of the summed prediction terms, for the rounding test of a zero decrease.
    result : OptimizationResult
        Result of the last LP, or of the failed LP.
    """

    step: FloatArray | None
    penalty_weight: float
    reduction: float
    scale: float
    result: OptimizationResult


def _violation(inequality: FloatArray, equality: FloatArray) -> float:
    """Return the l1 violation ``sum(max(0, c)) + sum(abs(h))``; empty families give 0."""
    return float(np.sum(np.maximum(inequality, 0.0)) + np.sum(np.abs(equality)))


def _linearized_violation(model: _LinearModel, step: FloatArray) -> float:
    """Return the l1 violation of the linearized residuals ``c + Jc @ d`` and ``h + Jh @ d``."""
    return _violation(
        model.inequality + model.inequality_jacobian @ step,
        model.equality + model.equality_jacobian @ step,
    )


def _elastic_program(model: _LinearModel, step_bounds: Bounds, weight: float) -> LinearProgram:
    """Return the elastic LP of the linearized merit function in a move box.

    The program minimizes ``g @ d + w * (sum(t) + sum(u) + sum(v))`` subject to
    ``c + Jc @ d <= t``, ``h + Jh @ d = u - v``, ``t, u, v >= 0``, the elastic upper bounds, and
    the move box. With ``w = inf`` it minimizes the violation ``sum(t) + sum(u) + sum(v)`` alone.

    Parameters
    ----------
    model : _LinearModel
        Linearization at the current design.
    step_bounds : Bounds
        Finite move box in step coordinates.
    weight : float
        Positive penalty weight, or ``inf`` for the violation-only program.

    Returns
    -------
    LinearProgram
        Program in the variables ``[d, t, u, v]`` with constant 0.

    Notes
    -----
    The elastic variables of the row ``r(d) = c_i + J_i @ d`` have the upper bound
    ``2 * (|c_i| + |J_i| @ max(|lower|, |upper|))``. The sum bounds ``|r(d)|`` over the move box,
    and the factor two leaves room for its rounding. The elastic costs are positive, so an optimum
    sets ``t_i = max(0, r(d))``, ``u_i = max(0, r(d))``, and ``v_i = max(0, -r(d))``, which are
    inside the bounds: the bounds keep every optimum.

    The bounds give each simplex column a finite movement limit. The dual certificate of the simplex
    bounds the gain of a column by its residual cost times that limit. Without a limit, a residual
    cost slightly below zero from rounding, which an objective slope just above the weight gives on
    an elastic column, makes the dual bound minus infinity, and the simplex reports
    NUMERICAL_ERROR for an optimal tableau. The simplex scales a bounded column by its bound, so a
    bound, or a bound times its cost (w, or 1 for ``w = inf``), that overflows stays infinite: the
    simplex then solves that variable as an unbounded column instead of stopping with ValueError.
    """
    dimension = step_bounds.dimension
    inequality_count = model.inequality.size
    equality_count = model.equality.size
    elastic_count = inequality_count + 2 * equality_count
    linear = (
        np.concatenate((np.zeros(dimension), np.ones(elastic_count)))
        if np.isinf(weight)
        else np.concatenate((model.gradient, np.full(elastic_count, weight)))
    )
    # The largest residual magnitude of each row in the move box bounds its elastic variables.
    # The simplex scales a bounded column by its bound, so its scaled cost is cost * bound. A
    # bound or a scaled cost that overflows becomes +inf: that variable stays unbounded above.
    reach = np.maximum(np.abs(step_bounds.lower), np.abs(step_bounds.upper))
    with np.errstate(over="ignore"):
        inequality_reach = np.abs(model.inequality) + np.abs(model.inequality_jacobian) @ reach
        equality_reach = np.abs(model.equality) + np.abs(model.equality_jacobian) @ reach
        elastic_upper = 2.0 * np.concatenate((inequality_reach, equality_reach, equality_reach))
        elastic_upper[~np.isfinite(linear[dimension:] * elastic_upper)] = np.inf
    inequality_matrix = np.hstack(
        (
            model.inequality_jacobian,
            -np.eye(inequality_count),
            np.zeros((inequality_count, 2 * equality_count)),
        )
    )
    equality_matrix = np.hstack(
        (
            model.equality_jacobian,
            np.zeros((equality_count, inequality_count)),
            -np.eye(equality_count),
            np.eye(equality_count),
        )
    )
    return LinearProgram(
        linear=linear,
        constant=0.0,
        bounds=Bounds(
            np.concatenate((step_bounds.lower, np.zeros(elastic_count))),
            np.concatenate((step_bounds.upper, elastic_upper)),
        ),
        inequality_matrix=inequality_matrix,
        inequality_rhs=-model.inequality,
        equality_matrix=equality_matrix,
        equality_rhs=-model.equality,
    )


def _elastic_step(
    model: _LinearModel,
    step_bounds: Bounds,
    weight: float,
    solve: Callable[[LinearProgram], OptimizationResult],
) -> tuple[FloatArray | None, OptimizationResult]:
    """Solve one elastic LP and return its step, or None when the LP reports no optimum.

    Parameters
    ----------
    model : _LinearModel
        Linearization at the current design.
    step_bounds : Bounds
        Finite move box in step coordinates.
    weight : float
        Positive penalty weight, or ``inf`` for the violation-only program.
    solve : Callable[[LinearProgram], OptimizationResult]
        Counting LP solver.

    Returns
    -------
    tuple[FloatArray | None, OptimizationResult]
        The step d and the LP result; None and the result when ``success`` is False.

    Raises
    ------
    ValueError
        A successful result holds a point of another length or with nonfinite values.
    """
    program = _elastic_program(model, step_bounds, weight)
    result = solve(program)
    if not result.success:
        return None, result
    point = as_float_array(result.point, name="linear_solver point").reshape(-1)
    if point.size != program.linear.size or not np.all(np.isfinite(point)):
        raise ValueError("linear_solver must return one finite value per elastic LP variable.")
    return point[: step_bounds.dimension].copy(), result


def _solve_merit_subproblem(
    model: _LinearModel,
    step_bounds: Bounds,
    penalty_weight: float,
    *,
    steer: bool,
    constraint_tolerance: float,
    solve: Callable[[LinearProgram], OptimizationResult],
) -> _MeritStep:
    """Minimize the linearized l1 merit in a move box and steer the penalty weight.

    Step 3 of the module docstring states the steering rule of Byrd, Nocedal, and Waltz (2008).

    Parameters
    ----------
    model : _LinearModel
        Linearization at the current design.
    step_bounds : Bounds
        Finite move box in step coordinates.
    penalty_weight : float
        Current weight, finite and positive.
    steer : bool
        True when the l1 violation of the current design exceeds ``constraint_tolerance``.
    constraint_tolerance : float
        Tolerance at or below which a linearized violation counts as removed, at least 0.
    solve : Callable[[LinearProgram], OptimizationResult]
        Counting LP solver.

    Returns
    -------
    _MeritStep
        Step, steered weight, predicted merit decrease and its rounding scale, and the last LP
        result. ``step`` is None when an LP reports no optimum.

    Notes
    -----
    The violation-only LP is solved lazily: only in the first steering pass whose step keeps a
    linearized violation v above the tolerance. A step with ``v <= tolerance`` passes the
    feasibility test for every largest possible reduction. With the current violation v0 and the
    violation ``v_best`` of the violation-only step: if ``v_best <= tolerance`` the test asks for
    ``v <= tolerance``; otherwise ``v <= tolerance < v_best``, so the reduction ``v0 - v`` exceeds
    ``v0 - v_best`` and therefore 0.1 of it, and it is positive because ``v0 > tolerance``. The
    steps, weights, and iterates are therefore the same as with an eager solve. Only the LP count is
    smaller, and a failure of an LP whose result would not be used cannot stop the run.
    """
    current_violation = _violation(model.inequality, model.equality)
    step, result = _elastic_step(model, step_bounds, penalty_weight, solve)
    if step is None:
        return _MeritStep(None, penalty_weight, 0.0, 0.0, result)
    if steer:
        # The violation-only program gives the largest linearized violation reduction. It is
        # solved only when a step keeps a violation above the tolerance (see the docstring).
        best_violation: float | None = None
        for _ in range(10):
            violation = _linearized_violation(model, step)
            if violation <= constraint_tolerance:
                # The step removes the linearized violation: enough for every largest reduction.
                enough_feasibility = True
            else:
                if best_violation is None:
                    best_step, best_result = _elastic_step(model, step_bounds, np.inf, solve)
                    if best_step is None:
                        return _MeritStep(None, penalty_weight, 0.0, 0.0, best_result)
                    best_violation = _linearized_violation(model, best_step)
                # When a feasible linearization exists in the move box, the step must reach it.
                # Otherwise it must remove at least 0.1 of the largest possible reduction.
                enough_feasibility = best_violation > constraint_tolerance and (
                    current_violation - violation >= 0.1 * (current_violation - best_violation)
                )
            reduction = penalty_weight * current_violation - (
                float(model.gradient @ step) + penalty_weight * violation
            )
            enough_decrease = reduction >= 0.05 * penalty_weight * (current_violation - violation)
            if enough_feasibility and enough_decrease:
                break
            penalty_weight = 10.0 * penalty_weight
            step, result = _elastic_step(model, step_bounds, penalty_weight, solve)
            if step is None:
                return _MeritStep(None, penalty_weight, 0.0, 0.0, result)
    violation = _linearized_violation(model, step)
    reduction = penalty_weight * current_violation - (
        float(model.gradient @ step) + penalty_weight * violation
    )
    scale = (
        abs(model.objective)
        + float(np.abs(model.gradient) @ np.abs(step))
        + penalty_weight * (current_violation + violation)
    )
    return _MeritStep(step, penalty_weight, reduction, scale, result)


def _move_bounds(
    point: FloatArray,
    move_limit: float,
    bounds: Bounds,
    relative: bool,
    move_limit_function: MoveLimitFunction | None,
) -> Bounds:
    """Return the validated move box of the current move limit, in design coordinates.

    The box comes from ``move_limit_function`` when it is supplied, otherwise from
    :func:`relative_move_limits` or :func:`absolute_move_limits`.

    Raises
    ------
    TypeError
        The callback does not return Bounds.
    ValueError
        The box is not finite, has another dimension, or leaves the design bounds.
    """
    if move_limit_function is not None:
        box = move_limit_function(
            point.copy(), move_limit, bounds.lower.copy(), bounds.upper.copy()
        )
    elif relative:
        box = relative_move_limits(point, move_limit, bounds.lower, bounds.upper)
    else:
        box = absolute_move_limits(point, move_limit, bounds.lower, bounds.upper)
    if not isinstance(box, Bounds):
        raise TypeError("move_limit_function must return Bounds.")
    if (
        box.dimension != bounds.dimension
        or not np.all(np.isfinite(box.lower))
        or not np.all(np.isfinite(box.upper))
        or np.any(box.lower < bounds.lower)
        or np.any(box.upper > bounds.upper)
    ):
        raise ValueError("the move box must be finite, ordered, and inside the design bounds.")
    return box


def absolute_move_limits(
    point: ArrayLike, move_limit: FloatArray | float, lower: ArrayLike, upper: ArrayLike
) -> Bounds:
    """Return move bounds of a fixed fraction of the design-box width, clipped to the design box.

    Each coordinate may move ``move_limit * (upper - lower)`` to each side of ``point``. The
    distance does not depend on the current design, and each coordinate moves in proportion to its
    own design interval.

    Parameters
    ----------
    point : array_like
        Current design, the center of the move box, shape (n_variables,).
    move_limit : FloatArray | float
        Dimensionless fraction of the width, at least 0, scalar or one value per variable. A
        negative value crosses the bounds and raises ValueError.
    lower, upper : array_like
        Design bounds, shape (n_variables,). An infinite width gives an infinite move bound, which
        the SLP move-box check rejects.

    Returns
    -------
    Bounds
        Move box, clipped to the design bounds.

    Examples
    --------
    >>> box = absolute_move_limits([5.0], 0.1, [2.0], [8.0])
    >>> box.lower.tolist(), box.upper.tolist()
    ([4.4], [5.6])
    """

    current_point = as_float_array(point, name="point").reshape(-1)
    fraction = as_float_array(move_limit, name="move_limit")
    global_lower = as_float_array(lower, name="lower").reshape(-1)
    global_upper = as_float_array(upper, name="upper").reshape(-1)
    distance = fraction * (global_upper - global_lower)
    return Bounds(
        np.maximum(current_point - distance, global_lower),
        np.minimum(current_point + distance, global_upper),
    )


def relative_move_limits(
    point: ArrayLike, move_limit: FloatArray | float, lower: ArrayLike, upper: ArrayLike
) -> Bounds:
    """Return move bounds relative to the coordinate magnitude, clipped to the design box.

    Each coordinate may move ``move_limit * max(abs(point), 1)`` to each side of ``point``. The
    minimum scale of one gives zero and small coordinates a nonzero move distance. The distance
    follows the current coordinate magnitude, not the design-box width, so it is finite also for
    infinite bounds.

    Parameters
    ----------
    point : array_like
        Current design, the center of the move box, shape (n_variables,).
    move_limit : FloatArray | float
        Dimensionless relative move limit, at least 0, scalar or one value per variable. A negative
        value crosses the bounds and raises ValueError.
    lower, upper : array_like
        Design bounds, shape (n_variables,).

    Returns
    -------
    Bounds
        Move box, clipped to the design bounds.
    """

    current_point = as_float_array(point, name="point").reshape(-1)
    fraction = as_float_array(move_limit, name="move_limit")
    global_lower = as_float_array(lower, name="lower").reshape(-1)
    global_upper = as_float_array(upper, name="upper").reshape(-1)
    distance = fraction * np.maximum(np.abs(current_point), 1.0)
    return Bounds(
        np.maximum(current_point - distance, global_lower),
        np.minimum(current_point + distance, global_upper),
    )
